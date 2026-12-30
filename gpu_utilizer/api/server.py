"""FastAPI entry point for embedded and distributed GPU Utilizer deployments."""

from __future__ import annotations

import asyncio
import json
import logging
import time
from contextlib import aclosing, asynccontextmanager
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, AsyncGenerator, AsyncIterator, Callable

from fastapi import Body, Depends, FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import (
    FileResponse,
    JSONResponse,
    PlainTextResponse,
    Response,
    StreamingResponse,
)
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from redis.exceptions import RedisError

from .. import __version__
from ..artifacts import ArtifactStore
from ..config.settings import Settings
from ..core.queue_manager import IdempotencyConflict, QueueCapacityError, QueueManager
from ..core.scheduler import GPUScheduler
from ..models.task import JobResult, JobSubmissionRequest, Priority, SystemStatus
from ..utils.cleanup import finish_cleanup
from ..workers.worker_pool import WorkerPool
from . import inspection
from .auth import AccessControl
from .auth_http import ProtectedRoute, register_auth
from .cluster import COMMANDS, Command, SetBudgets, SetPolicy
from .metrics import prometheus
from .operations import Operations
from .permissions import ADMIN, CANCEL, PUBLIC, READ, SUBMIT, UPLOAD, requires
from .tenancy import Access, TenantPolicy

if TYPE_CHECKING:
    import grpc

logger = logging.getLogger(__name__)
WEB = Path(__file__).resolve().parents[1] / "web"
PageSize = Annotated[int, Query(ge=1, le=500)]


async def _access(request: Request) -> Access:
    return request.state.access


Caller = Annotated[Access, Depends(_access)]


class JobSubmissionResponse(BaseModel):
    """Accepted job identifier and initial submission state."""

    job_id: str
    status: str = "submitted"


class HealthResponse(BaseModel):
    """Liveness response with elapsed service time."""

    status: str = "healthy"
    version: str = __version__
    uptime: float


class GPUUtilizerServer:
    """One local execution agent per process unless configured as API only."""

    def __init__(
        self,
        redis_url: str | None = None,
        gpu_ids: list[int] | None = None,
        max_workers: int | None = None,
        auto_scaling: bool | None = None,
        min_workers: int | None = None,
        scale_up_threshold: int | None = None,
        scale_down_threshold: int | None = None,
        *,
        settings: Settings | None = None,
    ):
        overrides = {
            "redis_url": redis_url,
            "gpu_ids": gpu_ids,
            "max_workers": max_workers,
            "auto_scaling": auto_scaling,
            "min_workers": min_workers,
            "scale_up_threshold": scale_up_threshold,
            "scale_down_threshold": scale_down_threshold,
        }
        base = settings or Settings()
        # Preserve the source policy of the launcher's isolated settings.
        self.settings = type(base).model_validate(
            {
                **base.model_dump(),
                **{k: v for k, v in overrides.items() if v is not None},
            }
        )
        self.redis_url = self.settings.redis_url
        self.gpu_ids = self.settings.gpu_ids
        self.max_workers = self.settings.max_workers
        self.queue_manager: QueueManager | None = None
        self.scheduler: GPUScheduler | None = None
        self.worker_pool: WorkerPool | None = None
        self.artifacts = ArtifactStore(self.settings.artifact_root)
        self.tenancy = TenantPolicy(self.settings, self.artifacts)
        self.is_running = False
        self._lifecycle = asyncio.Lock()
        self.start_time = 0.0
        self.grpc_server: grpc.aio.Server | None = None
        self.grpc_port: int | None = None
        self.operations = Operations(self)
        self.auth = AccessControl(self)

    async def telemetry(self, hours: int) -> dict:
        """Return historical GPU samples and model events."""
        return await self.operations.history(hours)

    async def startup(self, *, local_device: str | None = None) -> None:
        """Connect the queue and start the configured execution services."""
        async with self._lifecycle:
            await self._startup(local_device)

    async def _startup(self, local_device: str | None) -> None:
        if self.is_running:
            return
        cfg = self.settings
        if cfg.allow_unauthenticated:
            logger.warning(
                "ALLOW_UNAUTHENTICATED enabled. Anyone with network access can control this service."
            )
        elif not cfg.auth_configured:
            logger.warning(
                "No credentials configured. Set ADMIN_API_KEY, API_KEY or SSO. Protected requests will be rejected."
            )
        if not cfg.api_only and cfg.workers > 1:
            raise RuntimeError(
                "Run one embedded scheduler or enable API_ONLY and start separate agents"
            )
        self.queue_manager = QueueManager(**cfg.queue_options())
        try:
            await self.queue_manager.connect()
            runtime = cfg.worker_options()
            if local_device is not None:
                runtime["local_device"] = local_device
            self.scheduler = GPUScheduler(
                queue_manager=self.queue_manager,
                gpu_ids=cfg.gpu_ids,
                **cfg.scheduler_options(),
                max_workers=cfg.max_workers,
                auto_scaling=cfg.auto_scaling,
                min_workers=cfg.min_workers,
                scale_up_threshold=cfg.scale_up_threshold,
                scale_down_threshold=cfg.scale_down_threshold,
                scheduling_policy=cfg.scheduling_policy,
                enable_preemption=cfg.enable_preemption,
                zombie_timeout=cfg.zombie_timeout,
                vram_reserve_mb=cfg.vram_reserve_mb,
                vram_stall_timeout=cfg.vram_stall_timeout,
                agent_id=cfg.agent_id,
                api_only=cfg.api_only,
                handler_modules=cfg.handler_modules,
                runtime_config=runtime,
            )
            await self.scheduler.start()
            self.worker_pool = self.scheduler.worker_pool
            self.start_time = time.monotonic()
            if cfg.grpc_enabled:
                from .rpc_server import start_rpc

                self.grpc_server, self.grpc_port = await start_rpc(self)
            self.operations.start()
            self.is_running = True
        except BaseException:
            await finish_cleanup(asyncio.create_task(self._shutdown()))
            raise

    async def shutdown(self) -> None:
        """Stop accepting work and release background tasks and network connections."""
        async with self._lifecycle:
            await finish_cleanup(asyncio.create_task(self._shutdown()))

    async def _shutdown(self) -> None:
        self.is_running = False
        try:
            await self.operations.stop()
        finally:
            await self._stop_services()

    async def _stop_services(self) -> None:
        """Release the worker leases and Redis connection even on shutdown errors."""
        try:
            try:
                if self.grpc_server:
                    await self.grpc_server.stop(min(5.0, self.settings.shutdown_grace))
            finally:
                self.grpc_server = self.grpc_port = None
                if self.scheduler:
                    await self.scheduler.stop(grace=self.settings.shutdown_grace)
        finally:
            self.worker_pool = self.scheduler = None
            if self.queue_manager:
                await self.queue_manager.disconnect()
                self.queue_manager = None


def create_app(
    settings: Settings | None = None,
    *,
    server_instance: GPUUtilizerServer | None = None,
) -> FastAPI:
    """Create an independent service. Pass settings directly for tests or embedding."""
    service = server_instance or GPUUtilizerServer(settings=settings)
    cfg = service.settings

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncGenerator[None, None]:
        await service.startup()
        try:
            yield
        finally:
            await service.shutdown()

    api = FastAPI(
        title="GPU Utilizer", version=__version__, lifespan=lifespan, openapi_url=None
    )
    api.state.server = service
    api.mount("/static", StaticFiles(directory=WEB / "static"), name="static")

    api.router.route_class = ProtectedRoute
    register_auth(api, service.auth)

    if cfg.cors_origins:
        api.add_middleware(
            CORSMiddleware,
            allow_origins=cfg.cors_origins,
            allow_methods=["GET", "POST", "DELETE"],
            allow_headers=["Authorization", "Content-Type", "X-GPU-Project-ID"],
        )

    @api.exception_handler(RedisError)
    async def queue_error(_: Request, exc: RedisError) -> JSONResponse:
        logger.warning("Redis error: %s", type(exc).__name__)
        return JSONResponse({"detail": "Queue unavailable"}, status_code=503)

    def queue() -> QueueManager:
        if (
            service.queue_manager is None
            or not service.is_running
            or not scheduler().is_running
            or scheduler().lost_ownership.is_set()
        ):
            raise HTTPException(503, "Queue unavailable")
        return service.queue_manager

    def scheduler() -> GPUScheduler:
        if service.scheduler is None:
            raise HTTPException(503, "Scheduler unavailable")
        return service.scheduler

    def local_pool() -> WorkerPool:
        if service.worker_pool is None:
            raise HTTPException(
                409, "Configure workers on the execution agent in API-only mode"
            )
        return service.worker_pool

    _register_status(api, service, queue, scheduler)
    _register_jobs(api, service, queue, scheduler)
    _register_admin(api, service, queue, scheduler, local_pool)
    return api


def _register_status(
    api: FastAPI,
    service: GPUUtilizerServer,
    queue: Callable[[], QueueManager],
    scheduler: Callable[[], GPUScheduler],
) -> None:
    cfg = service.settings

    @api.get("/", include_in_schema=False)
    @requires(READ)
    async def dashboard() -> FileResponse:
        return FileResponse(WEB / "templates" / "index.html")

    @api.get("/health")
    @requires(PUBLIC)
    async def health() -> HealthResponse:
        if (
            not service.is_running
            or scheduler().lost_ownership.is_set()
            or not await queue().health_check()
        ):
            raise HTTPException(503, "Service unavailable")
        return HealthResponse(uptime=time.monotonic() - service.start_time)

    @api.get("/status")
    @requires(service.tenancy.diagnostics)
    async def status() -> SystemStatus:
        return await scheduler().get_system_status()

    @api.get("/agents")
    @requires(service.tenancy.diagnostics)
    async def agents() -> dict:
        return {"agents": await scheduler().agent_snapshots()}

    if cfg.enable_metrics:

        @api.get("/metrics", response_class=PlainTextResponse)
        @requires(service.tenancy.diagnostics)
        async def metrics() -> PlainTextResponse:
            return PlainTextResponse(
                prometheus(await status()), media_type="text/plain; version=0.0.4"
            )

    @api.get("/scaling")
    @requires(service.tenancy.diagnostics)
    async def scaling() -> dict:
        return await inspection.scaling(service.worker_pool, scheduler())


def _register_jobs(
    api: FastAPI,
    service: GPUUtilizerServer,
    queue: Callable[[], QueueManager],
    scheduler: Callable[[], GPUScheduler],
) -> None:
    @api.post("/jobs")
    @requires(SUBMIT)
    async def submit_job(
        request: JobSubmissionRequest, access: Caller
    ) -> JobSubmissionResponse:
        try:
            [job] = await access.prepare(
                [(request.resolved_task(), request.input_data)]
            )
            job_id = await queue().submit_task(*job)
        except IdempotencyConflict as exc:
            raise HTTPException(409, str(exc)) from exc
        except OverflowError as exc:
            raise HTTPException(413, str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        except QueueCapacityError as exc:
            raise HTTPException(429, exc.detail) from exc
        except RuntimeError as exc:
            if "full" in str(exc).lower():
                raise HTTPException(429, "Queue capacity reached") from exc
            raise HTTPException(503, "Queue unavailable") from exc
        return JobSubmissionResponse(job_id=job_id)

    @api.post("/jobs/batch")
    @requires(SUBMIT)
    async def submit_batch(
        requests: Annotated[
            list[JobSubmissionRequest], Body(min_length=1, max_length=256)
        ],
        access: Caller,
    ) -> dict:
        """Ordered submissions. Retain the accepted prefix when the queue is full."""
        try:
            jobs = await access.prepare(
                [(r.resolved_task(), r.input_data) for r in requests]
            )
            ids, error = await queue().submit_batch(jobs)
        except (ValueError, TypeError, OverflowError) as exc:
            raise HTTPException(422, str(exc)) from exc
        return {"job_ids": ids, **({"error": error} if error else {})}

    @api.post("/results")
    @requires(READ)
    async def results(
        job_ids: Annotated[list[str], Body(min_length=1, max_length=256)],
        access: Caller,
        wait: Annotated[float, Query(ge=0, le=60)] = 0,
    ) -> list[JobResult]:
        await access.check(queue(), job_ids)
        if not wait:
            return [r for r in await queue().get_results(job_ids) if r is not None]
        ready: list[JobResult] = []
        try:
            async with (
                asyncio.timeout(wait),
                aclosing(queue().watch_results(job_ids)) as stream,
            ):
                async for page in stream:
                    ready.extend(page)
                    if any(r.status != "completed" for r in page):
                        break
        except TimeoutError:
            pass
        return ready

    @api.get("/telemetry")
    @requires(service.tenancy.diagnostics)
    async def telemetry(hours: Annotated[int, Query(ge=1, le=24)] = 1) -> dict:
        return await service.telemetry(hours)

    @api.get("/jobs/{job_id}/events")
    @requires(READ)
    async def events(job_id: str, access: Caller) -> Response:
        q = queue()
        await access.check(q, [job_id])
        if not await q.get_job_info(job_id):
            raise HTTPException(404, "Job not found")

        async def generate() -> AsyncIterator[str]:
            async with aclosing(q.watch_job(job_id)) as stream:
                async for event in stream:
                    yield f"data: {json.dumps(event)}\n\n"

        return StreamingResponse(
            generate(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @api.get("/jobs")
    @requires(READ)
    async def recent(access: Caller, limit: PageSize = 50) -> dict:
        return {"jobs": await access.recent(queue(), limit)}

    @api.get("/jobs/{job_id}")
    @requires(READ)
    async def info(job_id: str, access: Caller) -> dict:
        await access.check(queue(), [job_id])
        data = await queue().get_job_info(job_id)
        if data is None:
            raise HTTPException(404, "Job not found")
        return data

    @api.get("/jobs/{job_id}/result")
    @requires(READ)
    async def result(job_id: str, access: Caller) -> JobResult:
        await access.check(queue(), [job_id])
        value = await queue().get_result(job_id)
        if value is None:
            raise HTTPException(404, "No result available")
        return value

    @api.get("/jobs/{job_id}/history")
    @requires(READ)
    async def history(job_id: str, access: Caller) -> dict:
        await access.check(queue(), [job_id])
        return {"history": await queue().get_history(job_id)}

    @api.delete("/jobs/{job_id}")
    @requires(CANCEL)
    async def cancel(job_id: str, access: Caller) -> dict:
        await access.check(queue(), [job_id])
        return {"cancelled": await scheduler().cancel_job(job_id)}

    @api.delete("/schedules/{job_id}")
    @requires(CANCEL)
    async def cancel_schedule(job_id: str, access: Caller) -> dict:
        await access.check(queue(), [job_id], schedules=True)
        return {"cancelled": await queue().cancel_schedule(job_id)}

    @api.get("/dead")
    @requires(ADMIN)
    async def dead(limit: PageSize = 50) -> dict:
        return {"jobs": await queue().get_dead_jobs(limit=limit)}

    @api.post("/jobs/{job_id}/retry")
    @requires(ADMIN)
    async def retry(job_id: str, access: Caller) -> JobSubmissionResponse:
        await access.check(queue(), [job_id])
        try:
            new_id = await queue().retry_dead(job_id)
        except QueueCapacityError as exc:
            raise HTTPException(429, exc.detail) from exc
        except RuntimeError as exc:
            if "full" in str(exc).lower():
                raise HTTPException(429, "Queue capacity reached") from exc
            raise HTTPException(503, "Queue unavailable") from exc
        if new_id is None:
            raise HTTPException(404, "Job unavailable for replay")
        return JobSubmissionResponse(job_id=new_id)

    @api.get("/groups/{group_id:path}")
    @requires(READ)
    async def group(group_id: str, access: Caller) -> dict:
        return {"jobs": await access.group(queue(), group_id)}

    @api.delete("/groups/{group_id:path}")
    @requires(CANCEL)
    async def cancel_group(group_id: str, access: Caller) -> dict:
        return {"cancelled": await access.cancel_group(queue(), group_id)}


def _cluster_route(
    api: FastAPI, scheduler: Callable[[], GPUScheduler], command: type[Command]
) -> None:
    """Bind the concrete body and response types before FastAPI reads the signature."""

    required = command in (SetPolicy, SetBudgets) or any(
        field.is_required() for field in command.model_fields.values()
    )
    body = Body() if required else Body(default_factory=command)

    @requires(ADMIN)
    async def run(payload: Command = body) -> dict:
        try:
            return await scheduler().control(command.operation, payload.payload())
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    run.__annotations__["payload"] = command
    api.post(
        "/cluster/" + command.operation,
        name="cluster_" + command.operation.replace("-", "_"),
        tags=["Cluster"],
        description="Requires gpu:admin. " + (command.__doc__ or ""),
        response_model=command.response,
        response_model_exclude_unset=True,
        responses={
            400: {"description": "Invalid command or parameters"},
            401: {"description": "Missing or invalid credentials"},
            403: {"description": "Requires gpu:admin"},
            413: {"description": "Request exceeds MAX_REQUEST_BYTES"},
            "4XX": {"description": "Client error"},
        },
    )(run)


def _register_admin(
    api: FastAPI,
    service: GPUUtilizerServer,
    queue: Callable[[], QueueManager],
    scheduler: Callable[[], GPUScheduler],
    local_pool: Callable[[], WorkerPool],
) -> None:
    cfg = service.settings

    @api.post("/artifacts")
    @requires(UPLOAD)
    async def upload(request: Request, access: Caller) -> dict:
        limit = cfg.max_artifact_mb * 1024 * 1024
        store = access.artifacts(request.headers.get("x-gpu-project-id"))
        try:
            return {"url": await store.put_stream(request.stream(), limit)}
        except OverflowError as exc:
            raise HTTPException(413, str(exc)) from exc

    @api.get("/artifacts/{digest}", response_class=Response)
    @requires(READ)
    async def download(digest: str, request: Request, access: Caller) -> Response:
        url = f"artifact://{digest}"
        store = access.artifacts(request.headers.get("x-gpu-project-id"))
        try:
            size = await asyncio.to_thread(store.size, url)
        except (FileNotFoundError, ValueError) as exc:
            raise HTTPException(404, "Artifact not found") from exc
        return StreamingResponse(
            store.stream(url, 256 * 1024),
            media_type="application/octet-stream",
            headers={
                "Content-Length": str(size),
                "Content-Disposition": "attachment",
                "X-Content-Type-Options": "nosniff",
            },
        )

    for command in COMMANDS.values():
        _cluster_route(api, scheduler, command)

    # Keep the generic endpoint for scheduler extensions and unknown operations.
    @api.post("/cluster/{operation}", include_in_schema=False)
    @requires(ADMIN)
    async def cluster(
        operation: str, payload: Annotated[dict, Body(default_factory=dict)]
    ) -> dict:
        try:
            return await scheduler().control(operation, payload)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    @api.post("/admin/gpus/{gpu_id}/drain")
    @requires(ADMIN)
    async def drain(
        gpu_id: int, timeout: Annotated[float, Query(ge=0, le=86400)] = 30
    ) -> dict:
        if gpu_id not in local_pool().gpu_ids:
            raise HTTPException(404, "Unknown GPU")
        return {"drained": await scheduler().drain_gpu(gpu_id, timeout)}

    @api.post("/admin/gpus/{gpu_id}/resume")
    @requires(ADMIN)
    async def resume_device(gpu_id: int) -> dict:
        if gpu_id not in local_pool().gpu_ids:
            raise HTTPException(404, "Unknown GPU")
        scheduler().resume_gpu(gpu_id)
        return {"resumed": True}

    @api.post("/admin/queues/{priority}/pause")
    @requires(ADMIN)
    async def pause(priority: Priority) -> dict:
        await queue().pause_queue(priority)
        return {"paused": True}

    @api.post("/admin/queues/{priority}/resume")
    @requires(ADMIN)
    async def resume(priority: Priority) -> dict:
        await queue().resume_queue(priority)
        return {"resumed": True}

    @api.delete("/admin/queues/{priority}")
    @requires(ADMIN)
    async def flush(priority: Priority) -> dict:
        return {"removed": await queue().clear_queue(priority)}

    @api.get("/admin/memory")
    @requires(service.tenancy.diagnostics)
    async def memory() -> dict:
        return inspection.memory(await scheduler().get_system_status())

    @api.get("/admin/memory/task/{task_id}")
    @requires(service.tenancy.diagnostics)
    async def memory_by_task(task_id: str) -> dict:
        return await inspection.task_memory(queue(), task_id)

    @api.get("/admin/settings")
    @requires(service.tenancy.diagnostics)
    async def runtime(request: Request) -> dict:
        return {
            **inspection.runtime(cfg, service.worker_pool),
            "local_agent_id": scheduler().agent_id if service.worker_pool else None,
            "can_admin": request.state.can_admin,
        }

    @api.post("/admin/settings/mode")
    @requires(ADMIN)
    async def set_mode(auto_scaling: bool) -> dict:
        pool = local_pool()
        pool.set_auto_scaling(auto_scaling)
        return {"auto_scaling": pool.auto_scaling}

    @api.post("/admin/settings/workers")
    @requires(ADMIN)
    async def set_workers(count: Annotated[int, Query(ge=0)]) -> dict:
        pool = local_pool()
        if count > pool.max_workers:
            raise HTTPException(422, "Count exceeds MAX_WORKERS")
        await pool.scale_to(count)
        return {"workers": len(pool.workers)}


@cache
def _default_app() -> FastAPI:
    """Read deployment settings only when the default ASGI app is requested."""
    return create_app()


def __getattr__(name: str) -> FastAPI | GPUUtilizerServer:
    """Expose the shared server and app without loading .env for embedded callers."""
    if name == "app":
        return _default_app()
    if name == "server":
        return _default_app().state.server
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
