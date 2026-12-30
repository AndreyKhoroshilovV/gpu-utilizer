"""Native asyncio gRPC front end. Both transports share one execution service."""

from __future__ import annotations

import logging
import time
from contextlib import aclosing, asynccontextmanager
from pathlib import Path
from typing import TYPE_CHECKING, AsyncGenerator, AsyncIterator

import grpc
from grpc.aio import ServicerContext as Context
from redis.exceptions import RedisError

from .. import __version__
from ..core.queue_manager import IdempotencyConflict, QueueCapacityError, QueueManager
from ..models.task import Priority
from . import inspection, wire
from .access_keys import AccessKeyLimit, KeyRequest
from .cluster import COMMANDS, decode_payload
from .permissions import (
    ADMIN,
    CANCEL,
    PUBLIC,
    READ,
    SUBMIT,
    UPLOAD,
    AuthUnavailable,
    InvalidCredential,
    Principal,
)
from .tenancy import Access, Forbidden, NotFound
from .v1 import jobs_pb2 as pb
from .v1 import jobs_pb2_grpc as rpc

if TYPE_CHECKING:
    from ..workers.worker_pool import WorkerPool
    from .server import GPUUtilizerServer

logger = logging.getLogger(__name__)
Code = grpc.StatusCode


def _project(ctx: Context) -> str | None:
    headers = [
        value
        for name, value in (ctx.invocation_metadata() or ())
        if name == "x-gpu-project-id"
    ]
    if not headers:
        return None
    if len(headers) != 1 or not isinstance(headers[0], str):
        raise ValueError("Expected a single project ID")
    return headers[0]


# The service implements the full generated Jobs contract.
class Jobs(rpc.JobsServicer):
    """Implement the Jobs protocol on the asyncio gRPC server."""

    # grpc.aio implements the generated synchronous interface with coroutines.

    def __init__(self, service: GPUUtilizerServer):
        self.service = service

    @asynccontextmanager
    async def request(
        self, ctx: Context, scope: str
    ) -> AsyncGenerator[tuple[QueueManager, Access], None]:
        """Check access and translate service failures into gRPC status codes."""
        service = self.service
        principal = None
        if scope != PUBLIC:
            values = [
                value
                for name, value in (ctx.invocation_metadata() or ())
                if name == "authorization"
            ]
            try:
                if len(values) > 1 or (values and not isinstance(values[0], str)):
                    raise InvalidCredential
                principal = await service.auth.bearer(str(values[0]) if values else "")
            except InvalidCredential:
                await ctx.abort(Code.UNAUTHENTICATED, "Invalid or missing credentials")
            except (AuthUnavailable, RedisError):
                await ctx.abort(Code.UNAVAILABLE, "Authentication unavailable")
            else:
                if not principal.allows(scope):
                    await ctx.abort(
                        Code.PERMISSION_DENIED, f"Missing permission: {scope}"
                    )
        if (
            not service.is_running
            or not service.scheduler
            or not service.scheduler.is_running
            or service.scheduler.lost_ownership.is_set()
            or not service.queue_manager
        ):
            await ctx.abort(Code.UNAVAILABLE, "Service unavailable")
        assert service.queue_manager
        try:
            yield service.queue_manager, service.tenancy.access(principal)
        except Forbidden as exc:
            await ctx.abort(Code.PERMISSION_DENIED, str(exc))
        except NotFound as exc:
            await ctx.abort(Code.NOT_FOUND, str(exc))
        except AccessKeyLimit:
            await ctx.abort(Code.RESOURCE_EXHAUSTED, "Too many active keys")
        except QueueCapacityError as exc:
            await ctx.abort(Code.RESOURCE_EXHAUSTED, exc.detail)
        except RedisError:
            await ctx.abort(Code.UNAVAILABLE, "Queue unavailable")
        except FileNotFoundError:
            await ctx.abort(Code.NOT_FOUND, "Artifact not found")
        except OverflowError as exc:
            await ctx.abort(Code.RESOURCE_EXHAUSTED, str(exc))
        except IdempotencyConflict as exc:
            await ctx.abort(Code.ALREADY_EXISTS, str(exc))
        except (ValueError, TypeError) as exc:
            await ctx.abort(Code.INVALID_ARGUMENT, str(exc))
        except RuntimeError as exc:
            if "full" in str(exc).lower():
                await ctx.abort(Code.RESOURCE_EXHAUSTED, "Queue capacity reached")
            logger.exception("RPC failed")
            await ctx.abort(Code.INTERNAL, "Queue operation failed")

    async def Health(self, request: pb.Empty, context: Context) -> pb.HealthReply:
        async with self.request(context, PUBLIC) as (q, _):
            if not await q.health_check():
                await context.abort(Code.UNAVAILABLE, "Queue unavailable")
            return pb.HealthReply(
                version=__version__, uptime=time.monotonic() - self.service.start_time
            )

    async def Status(self, request: pb.Empty, context: Context) -> pb.Document:
        async with self.request(context, self.service.tenancy.diagnostics):
            assert self.service.scheduler
            status = await self.service.scheduler.get_system_status()
            return pb.Document(json=status.model_dump_json().encode())

    async def Agents(self, request: pb.Empty, context: Context) -> pb.Document:
        async with self.request(context, self.service.tenancy.diagnostics):
            assert self.service.scheduler
            agents = await self.service.scheduler.agent_snapshots()
            return pb.Document(json=wire.encode({"agents": agents}))

    async def Scaling(self, request: pb.Empty, context: Context) -> pb.Document:
        async with self.request(context, self.service.tenancy.diagnostics):
            assert self.service.scheduler
            data = await inspection.scaling(
                self.service.worker_pool, self.service.scheduler
            )
            return pb.Document(json=wire.encode(data))

    async def Memory(self, request: pb.Empty, context: Context) -> pb.Document:
        async with self.request(context, self.service.tenancy.diagnostics):
            assert self.service.scheduler
            status = await self.service.scheduler.get_system_status()
            return pb.Document(json=wire.encode(inspection.memory(status)))

    async def TaskMemory(self, request: pb.TaskId, context: Context) -> pb.Document:
        async with self.request(context, self.service.tenancy.diagnostics) as (q, _):
            if not request.task_id:
                raise ValueError("Missing task_id")
            return pb.Document(
                json=wire.encode(await inspection.task_memory(q, request.task_id))
            )

    async def Runtime(self, request: pb.Empty, context: Context) -> pb.Document:
        async with self.request(context, self.service.tenancy.diagnostics):
            data = inspection.runtime(self.service.settings, self.service.worker_pool)
            return pb.Document(json=wire.encode(data))

    @asynccontextmanager
    async def _key_admin(self, ctx: Context) -> AsyncGenerator[Principal, None]:
        async with self.request(ctx, ADMIN) as (_, access):
            if self.service.settings.allow_unauthenticated:
                await ctx.abort(
                    Code.PERMISSION_DENIED, "Key management requires authentication"
                )
            assert access.principal is not None
            yield access.principal

    async def IssueKey(self, request: pb.KeyGrant, context: Context) -> pb.Document:
        async with self._key_admin(context) as user:
            spec = KeyRequest(
                name=request.name,
                scopes=list(request.scopes) or [SUBMIT],
                ttl_seconds=request.ttl_seconds
                if request.HasField("ttl_seconds")
                else 86400,
            )
            result = await self.service.auth.keys.issue(spec, user.subject)
            return pb.Document(json=wire.encode(result))

    async def ListKeys(self, request: pb.Empty, context: Context) -> pb.Document:
        async with self._key_admin(context):
            rows = await self.service.auth.keys.list_keys()
            return pb.Document(json=wire.encode({"keys": rows}))

    async def RevokeKey(self, request: pb.KeyId, context: Context) -> pb.Changed:
        async with self._key_admin(context):
            return pb.Changed(changed=await self.service.auth.keys.revoke(request.id))

    async def _local_pool(self, context: Context) -> WorkerPool:
        pool = self.service.worker_pool
        if pool is None:
            await context.abort(
                Code.FAILED_PRECONDITION,
                "Configure workers on the execution agent in API-only mode",
            )
        assert pool is not None
        return pool

    async def SetMode(
        self, request: pb.ScalingMode, context: Context
    ) -> pb.ScalingMode:
        async with self.request(context, ADMIN):
            if not request.HasField("auto_scaling"):
                raise ValueError("Missing auto_scaling")
            pool = await self._local_pool(context)
            pool.set_auto_scaling(request.auto_scaling)
            return pb.ScalingMode(auto_scaling=pool.auto_scaling)

    async def SetWorkers(
        self, request: pb.WorkerCount, context: Context
    ) -> pb.WorkerCount:
        async with self.request(context, ADMIN):
            if not request.HasField("count"):
                raise ValueError("Missing worker count")
            pool = await self._local_pool(context)
            await pool.scale_to(request.count)
            return pb.WorkerCount(count=len(pool.workers))

    async def Cluster(
        self, request: pb.ClusterRequest, context: Context
    ) -> pb.Document:
        async with self.request(context, ADMIN):
            assert self.service.scheduler
            if len(request.payload_json) > self.service.settings.max_request_bytes:
                raise OverflowError("Request exceeds MAX_REQUEST_BYTES")
            payload = decode_payload(request.payload_json)
            model = COMMANDS.get(request.operation)
            if model is not None:
                payload = model.model_validate(payload).payload()
            data = await self.service.scheduler.control(request.operation, payload)
            if model is not None:
                try:
                    model.response.model_validate(data)
                except ValueError as exc:
                    raise RuntimeError("Invalid cluster response") from exc
            return pb.Document(json=wire.encode(data))

    async def Submit(self, request: pb.Submission, context: Context) -> pb.JobId:
        async with self.request(context, SUBMIT) as (q, access):
            if request.ByteSize() > q.max_request_bytes:
                raise OverflowError("Request exceeds MAX_REQUEST_BYTES")
            [job] = await access.prepare([wire.unpack_job(request)])
            return pb.JobId(job_id=await q.submit_task(*job))

    async def SubmitBatch(
        self, request: pb.SubmissionBatch, context: Context
    ) -> pb.Accepted:
        async with self.request(context, SUBMIT) as (q, access):
            if request.ByteSize() > q.max_request_bytes:
                raise OverflowError("Request exceeds MAX_REQUEST_BYTES")
            if not 1 <= len(request.jobs) <= 256:
                raise ValueError("Expected 1 to 256 jobs")
            jobs = await access.prepare([wire.unpack_job(j) for j in request.jobs])
            ids, error = await q.submit_batch(jobs)
            return pb.Accepted(job_ids=ids, error=error)

    async def GetResults(self, request: pb.JobIds, context: Context) -> pb.Results:
        async with self.request(context, READ) as (q, access):
            ids = list(request.job_ids)
            await access.check(q, ids)
            rows = await q.get_results(ids)
            page = pb.Results()
            size = 0
            for result in rows:
                if result is None:
                    continue
                row = wire.pack_result(result)
                page.results.append(row)
                # Bound the encoded page while building it. Check the exact
                # protobuf overhead only when the upper bound crosses the cap.
                size += row.ByteSize() + 8
                if size > wire.MESSAGE_BYTES:
                    size = page.ByteSize()
                    if size > wire.MESSAGE_BYTES:
                        await context.abort(
                            Code.RESOURCE_EXHAUSTED, wire.RESULT_PAGE_LIMIT
                        )
            return page

    async def WatchResults(
        self, request: pb.JobIds, context: Context
    ) -> AsyncIterator[pb.Results]:
        async with self.request(context, READ) as (q, access):
            ids = list(request.job_ids)
            await access.check(q, ids)
            async with aclosing(q.watch_results(ids)) as updates:
                async for ready in updates:
                    page = pb.Results()
                    size = 0
                    for value in ready:
                        row = wire.pack_result(value)
                        row_size = row.ByteSize() + 8
                        if size and size + row_size > wire.MESSAGE_BYTES:
                            yield page
                            page = pb.Results()
                            size = 0
                        page.results.append(row)
                        size += row_size
                    if size:
                        yield page

    async def CancelGroup(self, request: pb.GroupId, context: Context) -> pb.Removed:
        async with self.request(context, CANCEL) as (q, access):
            return pb.Removed(count=await access.cancel_group(q, request.group_id))

    async def WatchJob(
        self, request: pb.JobId, context: Context
    ) -> AsyncIterator[pb.Document]:
        async with self.request(context, READ) as (q, access):
            await access.check(q, [request.job_id])
            found = False
            async with aclosing(q.watch_job(request.job_id)) as events:
                async for event in events:
                    found = True
                    yield pb.Document(json=wire.encode(event))
            if not found:
                await context.abort(Code.NOT_FOUND, "Job not found")

    async def Drain(self, request: pb.Device, context: Context) -> pb.Changed:
        async with self.request(context, ADMIN):
            await self._local_pool(context)
            assert self.service.scheduler
            timeout = request.timeout if request.HasField("timeout") else 30
            if not 0 <= timeout <= 86400:
                raise ValueError("Invalid drain timeout")
            return pb.Changed(
                changed=await self.service.scheduler.drain_gpu(request.gpu_id, timeout)
            )

    async def ResumeDevice(self, request: pb.Device, context: Context) -> pb.Changed:
        async with self.request(context, ADMIN):
            await self._local_pool(context)
            assert self.service.scheduler
            self.service.scheduler.resume_gpu(request.gpu_id)
            return pb.Changed(changed=True)

    async def Telemetry(self, request: pb.Window, context: Context) -> pb.Document:
        async with self.request(context, self.service.tenancy.diagnostics):
            return pb.Document(
                json=wire.encode(await self.service.telemetry(request.hours))
            )

    async def Info(self, request: pb.JobId, context: Context) -> pb.Document:
        async with self.request(context, READ) as (q, access):
            await access.check(q, [request.job_id])
            data = await q.get_job_info(request.job_id)
            if data is None:
                await context.abort(Code.NOT_FOUND, "Job not found")
            return pb.Document(json=wire.encode(data))

    async def History(self, request: pb.JobId, context: Context) -> pb.Document:
        async with self.request(context, READ) as (q, access):
            await access.check(q, [request.job_id])
            return pb.Document(json=wire.encode(await q.get_history(request.job_id)))

    async def Group(self, request: pb.GroupId, context: Context) -> pb.Document:
        async with self.request(context, READ) as (q, access):
            return pb.Document(
                json=wire.encode(await access.group(q, request.group_id))
            )

    @staticmethod
    def _limit(page: pb.Page) -> int:
        if not 1 <= page.limit <= 500:
            raise ValueError("Expected limit between 1 and 500")
        return page.limit

    async def Recent(self, request: pb.Page, context: Context) -> pb.Document:
        async with self.request(context, READ) as (q, access):
            return pb.Document(
                json=wire.encode(await access.recent(q, self._limit(request)))
            )

    async def Dead(self, request: pb.Page, context: Context) -> pb.Document:
        async with self.request(context, ADMIN) as (q, _):
            return pb.Document(
                json=wire.encode(await q.get_dead_jobs(self._limit(request)))
            )

    async def Retry(self, request: pb.JobId, context: Context) -> pb.JobId:
        async with self.request(context, ADMIN) as (q, access):
            await access.check(q, [request.job_id])
            jid = await q.retry_dead(request.job_id)
            if jid is None:
                await context.abort(Code.NOT_FOUND, "Job unavailable for replay")
            return pb.JobId(job_id=jid)

    async def Cancel(self, request: pb.JobId, context: Context) -> pb.Changed:
        async with self.request(context, CANCEL) as (q, access):
            await access.check(q, [request.job_id])
            assert self.service.scheduler
            return pb.Changed(
                changed=await self.service.scheduler.cancel_job(request.job_id)
            )

    async def CancelSchedule(self, request: pb.JobId, context: Context) -> pb.Changed:
        async with self.request(context, CANCEL) as (q, access):
            await access.check(q, [request.job_id], schedules=True)
            return pb.Changed(changed=await q.cancel_schedule(request.job_id))

    async def Upload(
        self, request_iterator: AsyncIterator[pb.Chunk], context: Context
    ) -> pb.Artifact:
        async with self.request(context, UPLOAD) as (_, access):
            store = access.artifacts(_project(context))
            url = await store.put_stream(
                (part.data async for part in request_iterator),
                self.service.settings.max_artifact_mb * 1024 * 1024,
            )
            return pb.Artifact(url=url)

    async def Download(
        self, request: pb.Artifact, context: Context
    ) -> AsyncIterator[pb.Chunk]:
        async with self.request(context, READ) as (_, access):
            store = access.artifacts(_project(context))
            chunks = store.stream(request.url, wire.CHUNK_BYTES)
            async with aclosing(chunks):
                async for data in chunks:
                    yield pb.Chunk(data=data)

    async def Pause(self, request: pb.Queue, context: Context) -> pb.Changed:
        async with self.request(context, ADMIN) as (q, _):
            await q.pause_queue(Priority(request.priority))
            return pb.Changed(changed=True)

    async def Resume(self, request: pb.Queue, context: Context) -> pb.Changed:
        async with self.request(context, ADMIN) as (q, _):
            await q.resume_queue(Priority(request.priority))
            return pb.Changed(changed=True)

    async def Flush(self, request: pb.Queue, context: Context) -> pb.Removed:
        async with self.request(context, ADMIN) as (q, _):
            return pb.Removed(count=await q.clear_queue(Priority(request.priority)))


async def start_rpc(service: GPUUtilizerServer) -> tuple[grpc.aio.Server, int]:
    """Bind and start the asynchronous Jobs service."""
    cfg = service.settings
    options = (*wire.OPTIONS, ("grpc.so_reuseport", int(cfg.workers > 1)))
    server = grpc.aio.server(options=options)
    rpc.add_JobsServicer_to_server(Jobs(service), server)
    host = cfg.grpc_host
    if ":" in host and not host.startswith("["):
        host = f"[{host}]"
    target = f"{host}:{cfg.grpc_port}"
    try:
        if cfg.grpc_cert_file and cfg.grpc_key_file:
            credentials = grpc.ssl_server_credentials(
                [
                    (
                        Path(cfg.grpc_key_file).read_bytes(),
                        Path(cfg.grpc_cert_file).read_bytes(),
                    )
                ]
            )
            port = server.add_secure_port(target, credentials)
        else:
            port = server.add_insecure_port(target)
        if not port:
            raise RuntimeError(f"Cannot bind gRPC to {target}")
        await server.start()
    except BaseException:
        await server.stop(0)
        raise
    logger.info("gRPC listening on %s:%s", host, port)
    return server, port
