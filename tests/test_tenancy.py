"""Use real ASGI requests, loopback gRPC and isolated Redis state."""

import json
import os
import time
from datetime import datetime, timezone
from unittest.mock import AsyncMock

import fakeredis
import grpc
import httpx
import pytest

from gpu_utilizer import GPUTask, GPUUtilizer, JobResult, handlers
from gpu_utilizer.api import wire
from gpu_utilizer.api.access_keys import AccessKeys, KeyRequest
from gpu_utilizer.api.permissions import CLIENT_SCOPES, Principal
from gpu_utilizer.api.server import GPUUtilizerServer, create_app
from gpu_utilizer.api.tenancy import Forbidden, NotFound, TenantPolicy
from gpu_utilizer.api.v1 import jobs_pb2 as pb
from gpu_utilizer.api.v1.jobs_pb2_grpc import JobsStub
from gpu_utilizer.artifacts import ArtifactStore
from gpu_utilizer.config import Settings
from gpu_utilizer.core import queue_manager
from gpu_utilizer.models.worker import WorkerStatus
from gpu_utilizer.workers import runtime
from gpu_utilizer.workers.context_manager import CUDAContextManager
from gpu_utilizer.workers.gpu_worker import GPUWorker
from gpu_utilizer.workers.task_process import TaskExecutionError

GRANT = {
    "tenant_id": "alpha",
    "team_id": "vision",
    "user_id": "alice",
    "project_ids": ["research"],
    "models": ["demo"],
    "handlers": ["echo"],
}
CLIENT = "test-client"
ADMIN = "test-admin"
TARGET = "https://hooks.example.invalid/completed"


def headers(key=CLIENT):
    return {"Authorization": f"Bearer {key}"}


def metadata(key=CLIENT):
    return (("authorization", f"Bearer {key}"),)


def job(**updates):
    return {"task": {"model": "demo", "handler": "echo", **updates}, "input_data": 42}


@pytest.fixture
async def service(tmp_path, monkeypatch):
    redis = fakeredis.FakeServer()
    monkeypatch.setattr(
        queue_manager.redis_async,
        "from_url",
        lambda *args, **kwargs: fakeredis.FakeAsyncRedis(server=redis),
    )
    ns = "test:tenant"
    grants = {
        "static:client": {
            **GRANT,
            "priorities": [1, 2],
            "preemption_policies": ["cooperative"],
            "slo_limits": {
                "target_p95_ms": {"min": 10},
                "minimum_throughput": {"max": 80},
                "maximum_error_rate": {"min": 0.01, "max": 0.05},
            },
        }
    }
    keys = {}
    async with fakeredis.FakeAsyncRedis(server=redis) as db:
        issuer = AccessKeys(db, ns)
        for name, changes in {
            "other": {"tenant_id": "beta"},
            "bob": {"user_id": "bob"},
            "team": {"team_id": "audio"},
            "project": {"project_ids": ["audit"]},
            "both": {"project_ids": ["research", "audit"]},
            "unbound": {},
        }.items():
            spec = KeyRequest(name=name, scopes=sorted(CLIENT_SCOPES))
            result = await issuer.issue(spec, "static:admin")
            keys[name] = result["key"]
            if changes:
                grants["key:" + result["id"]] = {**GRANT, **changes}
    app = create_app(
        Settings(
            _env_file=None,
            namespace=ns,
            api_only=True,
            allow_unauthenticated=False,
            api_key=CLIENT,
            admin_api_key=ADMIN,
            tenant_mode="multi_tenant",
            tenant_bindings=grants,
            artifact_root=str(tmp_path),
            enable_metrics=True,
            grpc_enabled=True,
            grpc_host="127.0.0.1",
            grpc_port=0,
            gpu_ids=[],
        )
    )
    server = app.state.server
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="https://test"
        ) as client,
        grpc.aio.insecure_channel(f"127.0.0.1:{server.grpc_port}") as channel,
    ):
        yield client, JobsStub(channel), server, keys


async def submit(http, key=CLIENT, **updates):
    response = await http.post("/jobs", json=job(**updates), headers=headers(key))
    response.raise_for_status()
    return response.json()["job_id"]


async def finish(q, jid):
    _, task, data = await q.claim_task(jid, "worker")
    assert await q.complete_task(
        jid,
        JobResult(
            job_id=jid, task_id=task.task_id, status="completed", result_data=data
        ),
    )
    return task


@pytest.fixture
def retention(tmp_path, monkeypatch):
    now = time.time()
    monkeypatch.setattr(time, "time", lambda: now)

    def advance():
        nonlocal now
        now += 60

    service = GPUUtilizerServer(
        settings=Settings(
            _env_file=None,
            artifact_root=str(tmp_path),
            artifact_ttl=10,
            tenant_mode="multi_tenant",
            tenant_bindings={"static:client": GRANT},
        )
    )
    q = queue_manager.QueueManager(result_ttl=10)
    q.bind_redis(fakeredis.FakeAsyncRedis())
    service.queue_manager = q
    access = service.tenancy.access(Principal("static:client", CLIENT_SCOPES, "key"))
    return q, service.operations, access, advance


@pytest.mark.parametrize("encoding", ["json", "msgpack"])
async def test_nested_files_survive_delay_checkpoint_and_retry(retention, encoding):
    q, ops, access, advance = retention
    q.serialization = encoding
    store = access.artifacts("research")
    other = ops.service.artifacts.for_owner("beta", "alice", "vision", "research")
    digest = other.put(b"data")
    assert store.put(b"data") == digest
    output, tag, resume = [store.put(blob) for blob in (b"output", b"tag", b"resume")]
    data = {"images": [{"uri": digest}]}
    task = GPUTask(
        model="demo",
        handler="echo",
        output_url=output,
        tags={"image": tag},
        scheduled_at=datetime.fromtimestamp(time.time() + 90, timezone.utc),
        resumable=True,
        resume_state={"stage": [resume]},
    )
    [request] = await access.prepare([(task, data)])
    jid = await q.submit_task(*request)
    advance()
    assert await ops.cleanup(10) == 1
    with pytest.raises(FileNotFoundError):
        other.get(digest)
    assert store.get(digest) == b"data"
    advance()
    assert (await q.get_next_task("worker"))[0] == jid
    checkpoint = store.put(b"checkpoint")
    assert await q.yield_task(jid, {"stage": [checkpoint]})
    advance()
    assert await ops.cleanup(10) == 1
    with pytest.raises(FileNotFoundError):
        store.get(resume)
    assert (await q.claim_task(jid, "worker"))[2] == data
    assert not await q.fail_task(jid, "failed", retry=False)
    advance()
    assert await ops.cleanup(10) == 0
    replay = await q.retry_dead(jid)
    advance()
    assert await ops.cleanup(10) == 0
    assert store.get(checkpoint) == b"checkpoint"
    assert store.get(output) == b"output" and store.get(tag) == b"tag"
    await finish(q, replay)
    advance()
    assert await ops.cleanup(10) == 4


@pytest.mark.parametrize("direct", [True, False])
async def test_forwarded_result_retention_is_partitioned(retention, direct):
    q, ops, access, advance = retention
    [request] = await access.prepare([(GPUTask(model="demo", handler="echo"), None)])
    task, _ = request
    parent = await q.submit_task(task)
    child = await q.submit_task(
        task.model_copy(update={"depends_on": [parent], "input_from": parent})
    )
    store = access.artifacts("research")
    other = ops.service.artifacts.for_owner("alpha", "bob", "vision", "research")
    ref = store.put(b"result")
    assert other.put(b"result") == ref
    assert await q.claim_task(parent, "worker")
    assert await q.complete_task(
        parent,
        JobResult(
            job_id=parent,
            task_id=task.task_id,
            status="completed",
            result_url=ref if direct else None,
            result_data=None if direct else {"nested": [ref]},
        ),
    )
    assert await ops.cleanup(1) == 0
    advance()
    assert not await q.get_job_info(parent)
    assert await ops.cleanup(1) == 1
    with pytest.raises(FileNotFoundError):
        other.get(ref)
    assert await q.pending_count() == 1
    assert not await q.db.exists(q.queue_prefix + ":forward_owners")
    assert await ops.cleanup(1) == 0
    assert store.get(ref) == b"result"
    assert await q.cancel_job(child)
    advance()
    assert await ops.cleanup(1) == 1


async def test_periodic_nested_input_outlives_completed_occurrence(retention):
    q, ops, access, advance = retention
    store = access.artifacts("research")
    data = {"file": [store.put(b"template")]}
    task = GPUTask(model="demo", handler="echo", repeat_every=120)
    [request] = await access.prepare([(task, data)])
    jid = await q.submit_task(*request)
    assert await q.claim_task(jid, "worker")
    assert await q.complete_task(
        jid, JobResult(job_id=jid, task_id=task.task_id, status="completed")
    )
    advance()
    assert not await q.db.hexists(q.job_key(jid), "input")
    assert await ops.cleanup(10) == 0
    assert await q.cancel_schedule(jid)
    advance()
    assert await ops.cleanup(10) == 1


@pytest.mark.parametrize("encoding", ["json", "msgpack"])
async def test_blob_index_keys_are_checked_and_retained_until_result_expires(
    retention, encoding
):
    q, ops, access, advance = retention
    q.serialization = encoding
    store = access.artifacts("research")
    other = ops.service.artifacts.for_owner("other", "alice", "vision", "research")
    ref = other.put(b"indexed")
    task = GPUTask(model="demo", handler="echo")
    data = {"inputs": [{ref: {"score": 1.0}}]}
    with pytest.raises(NotFound):
        await access.prepare([(task, data)])
    assert store.put(b"indexed") == ref
    [request] = await access.prepare([(task, data)])
    jid = await q.submit_task(*request)
    advance()
    assert await ops.cleanup(1) == 1
    await finish(q, jid)
    assert await ops.cleanup(1) == 0
    assert store.get(ref) == b"indexed"
    advance()
    assert await ops.cleanup(1) == 1


async def test_old_blob_checked_during_cleanup_survives_until_submission(retention):
    q, ops, access, advance = retention
    store = access.artifacts("research")
    ref = store.put(b"uploaded long ago")
    old = time.time() - 180
    os.utime(store._path(ref), (old, old))
    task = GPUTask(model="demo", handler="echo", input_url=ref)
    [request] = await access.prepare([(task, None)])
    # Redis cannot see the job between the authorization check and submission.
    assert await ops.cleanup(10) == 0
    jid = await q.submit_task(*request)
    advance()
    assert await ops.cleanup(10) == 0
    assert store.get(ref) == b"uploaded long ago"
    assert await q.cancel_job(jid)
    advance()
    assert await ops.cleanup(10) == 1


async def test_credentials_determine_ownership_and_batch_admission(service):
    web, rpc, server, keys = service
    denied = (
        {"tenant_id": "beta"},
        {"user_id": "bob"},
        {"team_id": "audio"},
        {"project_id": "audit"},
        {"handler": None},
        {"model": "private"},
        {"queue": "priority"},
        {"service_class": "premium"},
        {"scheduling": "cost"},
        {"callback_url": TARGET},
    )
    for fields in denied:
        reply = await web.post("/jobs", json=job(**fields), headers=headers())
        assert reply.status_code == 403
    for key in (keys["unbound"], ADMIN, keys["both"]):
        assert (
            await web.post("/jobs", json=job(), headers=headers(key))
        ).status_code == 403
    mixed = [job(), job(user_id="bob")]
    assert (
        await web.post("/jobs/batch", json=mixed, headers=headers())
    ).status_code == 403
    with pytest.raises(grpc.aio.AioRpcError) as failure:
        await rpc.SubmitBatch(
            pb.SubmissionBatch(jobs=[wire.submission(item) for item in mixed]),
            metadata=metadata(),
        )
    assert failure.value.code() == grpc.StatusCode.PERMISSION_DENIED
    assert await server.queue_manager.get_recent_jobs() == []
    jid = await submit(web)
    task = await finish(server.queue_manager, jid)
    assert (task.tenant_id, task.team_id, task.user_id, task.project_id) == (
        "alpha",
        "vision",
        "alice",
        "research",
    )


async def test_numeric_objective_and_priority_bounds_precede_admission(service):
    web, rpc, server, _ = service
    valid = job(
        priority=2,
        preemption_policy="cooperative",
        target_p95_ms=10,
        minimum_throughput=80,
        maximum_error_rate=0.01,
    )
    for rejected in (
        job(priority=0),
        job(preemption_policy="never"),
        job(target_p95_ms=9.9),
        job(minimum_throughput=80.1),
        job(maximum_error_rate=0),
        job(maximum_error_rate=0.051),
        job(max_queue_ms=1),
        job(target_p50_ms=1),
        job(target_p99_ms=1),
        job(maximum_cost_per_job=0),
    ):
        response = await web.post(
            "/jobs/batch", json=[valid, rejected], headers=headers()
        )
        assert response.status_code == 403
        with pytest.raises(grpc.aio.AioRpcError) as error:
            await rpc.Submit(wire.submission(rejected), metadata=metadata())
        assert error.value.code() == grpc.StatusCode.PERMISSION_DENIED
    assert not await server.queue_manager.get_recent_jobs()
    result = await rpc.Submit(wire.submission(valid), metadata=metadata())
    task = await finish(server.queue_manager, result.job_id)
    assert task.target_p95_ms == 10 and task.minimum_throughput == 80


async def test_mixed_failure_never_exports_child_details(service, monkeypatch, caplog):
    web, rpc, server, keys = service
    q = server.queue_manager
    mine = await submit(web, max_retries=0)
    other = await submit(web, keys["bob"], max_retries=0)
    claimed = await q.claim_tasks([mine, other], "test")
    assert len(claimed) == 2
    monkeypatch.setattr(GPUWorker, "_get_gpu_info", lambda self: [])
    worker = GPUWorker("test", [0], CUDAContextManager([0]), handler_modules=[])
    worker.status = WorkerStatus.IDLE
    worker.task_process.options["echo"] = {
        "max_batch_size": 2,
        "batch_isolation": "shared",
    }
    worker_error = TaskExecutionError("private-message", "private-trace")
    monkeypatch.setattr(
        worker.task_process, "run_batch", AsyncMock(side_effect=worker_error)
    )
    caplog.set_level("DEBUG", logger="gpu_utilizer.workers.gpu_worker")
    for result in await worker.execute_batch(claimed):
        assert result.error_message == "Shared batch execution failed"
        assert await q.complete_task(result.job_id, result)
    assert "private-trace" not in caplog.text
    for jid, key in ((mine, CLIENT), (other, keys["bob"])):
        for suffix in ("", "/history", "/result", "/events"):
            response = await web.get(f"/jobs/{jid}{suffix}", headers=headers(key))
            assert response.status_code == 200 and "private-" not in response.text
        stream = rpc.WatchJob(pb.JobId(job_id=jid), metadata=metadata(key))
        assert b"private-" not in (await stream.read()).json
        assert await stream.code() == grpc.StatusCode.OK


async def test_job_pages_streams_history_and_pipeline_are_private(service):
    web, rpc, server, keys = service
    jid = await submit(web, idempotency_key="same")
    assert jid == await submit(web, idempotency_key="same")
    await finish(server.queue_manager, jid)
    assert (await web.get(f"/jobs/{jid}/result", headers=headers())).json()[
        "result_data"
    ] == 42
    assert "completed" in (await web.get(f"/jobs/{jid}/events", headers=headers())).text
    for name in ("other", "team", "bob", "project"):
        key = keys[name]
        own = await submit(web, key, idempotency_key="same")
        assert own != jid
        read = headers(key)
        rows = (await web.get("/jobs", headers=read)).json()["jobs"]
        assert [row["job_id"] for row in rows] == [own]
        for suffix in ("", "/result", "/events", "/history"):
            reply = await web.get(f"/jobs/{jid}{suffix}", headers=read)
            assert reply.status_code == 404
        for path in ("/results", "/results?wait=1"):
            assert (
                await web.post(path, headers=read, json=[own, jid])
            ).status_code == 404
        pipeline = job(depends_on=[jid], input_from=jid)
        assert (await web.post("/jobs", headers=read, json=pipeline)).status_code == 422
        assert (await web.delete(f"/jobs/{jid}", headers=read)).status_code == 404
    meta = metadata(keys["other"])
    job_id = pb.JobId(job_id=jid)
    ids = pb.JobIds(job_ids=[jid])
    for method, arg in (
        (rpc.Info, job_id),
        (rpc.History, job_id),
        (rpc.Cancel, job_id),
        (rpc.GetResults, ids),
    ):
        with pytest.raises(grpc.aio.AioRpcError) as failure:
            await method(arg, metadata=meta)
        assert failure.value.code() == grpc.StatusCode.NOT_FOUND
    for method, arg in ((rpc.WatchResults, ids), (rpc.WatchJob, job_id)):
        with pytest.raises(grpc.aio.AioRpcError) as failure:
            await method(arg, metadata=meta, timeout=2).read()
        assert failure.value.code() == grpc.StatusCode.NOT_FOUND
    assert len((await rpc.GetResults(ids, metadata=metadata())).results) == 1
    async with GPUUtilizer(
        f"grpc://127.0.0.1:{server.grpc_port}", api_key=keys["other"]
    ) as client:
        with pytest.raises(grpc.aio.AioRpcError) as failure:
            await client.get_job_info(jid)
        assert failure.value.code() == grpc.StatusCode.NOT_FOUND


async def test_project_aware_groups_and_recurring_jobs(service):
    web, rpc, server, keys = service
    group = pb.GroupId(group_id="same")
    one = await submit(web, group_id=group.group_id)
    two = await submit(web, keys["project"], group_id=group.group_id)
    other = await submit(web, keys["other"], group_id=group.group_id)
    mine = await rpc.Group(group, metadata=metadata())
    assert [row["job_id"] for row in json.loads(mine.json)] == [one]
    both = headers(keys["both"])
    for url in ("/jobs", "/groups/same"):
        rows = (await web.get(url, headers=both)).json()["jobs"]
        assert {row["job_id"] for row in rows} == {one, two}
    assert (await rpc.CancelGroup(group, metadata=metadata())).count == 1
    assert (await web.delete("/groups/same", headers=both)).json()["cancelled"] == 1
    assert (await server.queue_manager.get_job_info(other))["status"] != "cancelled"
    recurring = await submit(web, repeat_every=3600)
    path = f"/schedules/{recurring}"
    assert (await web.delete(path, headers=headers(keys["bob"]))).status_code == 404
    with pytest.raises(grpc.aio.AioRpcError) as failure:
        await rpc.CancelSchedule(
            pb.JobId(job_id=recurring), metadata=metadata(keys["other"])
        )
    assert failure.value.code() == grpc.StatusCode.NOT_FOUND
    assert (await web.delete(path, headers=headers())).json()["cancelled"]


async def test_content_address_is_not_a_read_capability(service):
    web, rpc, server, keys = service
    raw = b"private input"
    owner = headers(keys["both"]) | {"x-gpu-project-id": "audit"}
    url = (await web.post("/artifacts", content=raw, headers=owner)).json()["url"]
    path = "/artifacts/" + url.removeprefix("artifact://")
    assert (await web.get(path, headers=owner)).content == raw
    assert (await web.get(path, headers=headers(keys["other"]))).status_code == 404
    assert (await web.get(path, headers=headers())).status_code == 404
    denied = headers() | {"x-gpu-project-id": "audit"}
    assert (
        await web.post("/artifacts", headers=denied, content=raw)
    ).status_code == 403
    for spec in (
        job(input_url=url),
        job(output_url=url),
        job(input_url="file:///private"),
        job(resume_state={"checkpoint": url}),
        {**job(), "input_data": [{"weights": url}]},
    ):
        assert (
            await web.post("/jobs", json=spec, headers=headers())
        ).status_code == 404
    with pytest.raises(grpc.aio.AioRpcError) as failure:
        await rpc.Download(pb.Artifact(url=url), metadata=metadata()).read()
    assert failure.value.code() == grpc.StatusCode.NOT_FOUND
    meta = metadata(keys["both"]) + (("x-gpu-project-id", "audit"),)
    reply = await rpc.Download(pb.Artifact(url=url), metadata=meta).read()
    assert reply.data == raw
    submitted = await rpc.Submit(
        wire.submission(job(project_id="audit", input_url=url)), metadata=meta
    )
    task = await finish(server.queue_manager, submitted.job_id)
    assert server.artifacts.for_task(task).get(url) == raw
    # Uploading identical bytes grants access in this project independently.
    own = await rpc.Upload(iter([pb.Chunk(data=raw)]), metadata=metadata())
    assert own.url == url
    assert (await web.get(path, headers=headers())).content == raw


async def test_browser_is_scoped_and_global_controls_require_admin(service):
    web, rpc, server, keys = service
    mine = await submit(web)
    await submit(web, keys["other"])
    login = await web.post("/auth/session", headers=headers() | {"X-GPU-CSRF": "1"})
    assert login.status_code == 200
    assert [row["job_id"] for row in (await web.get("/jobs")).json()["jobs"]] == [mine]
    for path in (
        "/status",
        "/agents",
        "/metrics",
        "/telemetry",
        "/scaling",
        "/admin/settings",
        "/admin/keys",
        "/admin/memory",
        "/admin/memory/task/test",
        "/dead",
    ):
        assert (await web.get(path)).status_code == 403
    assert (await web.post(f"/jobs/{mine}/retry", headers=headers())).status_code == 403
    assert (await web.get("/metrics", headers=headers(ADMIN))).status_code == 200
    assert (await web.post("/cluster/inspect", headers=headers())).status_code == 403
    server.scheduler.control = AsyncMock(return_value={"ok": True})
    reply = await web.post("/cluster/inspect", headers=headers(ADMIN))
    assert reply.json() == {"ok": True}
    server.scheduler.control.assert_awaited_once_with("inspect", {})
    request = pb.ClusterRequest(operation="inspect", payload_json=b'{"worker":"a"}')
    for method, arg in ((rpc.Status, pb.Empty()), (rpc.Cluster, request)):
        with pytest.raises(grpc.aio.AioRpcError) as failure:
            await method(arg, metadata=metadata())
        assert failure.value.code() == grpc.StatusCode.PERMISSION_DENIED
    result = await rpc.Cluster(request, metadata=metadata(ADMIN))
    assert json.loads(result.json) == {"ok": True}
    server.scheduler.control.assert_awaited_with("inspect", {"worker": "a"})
    server.scheduler.control.side_effect = ValueError("Invalid operation")
    assert (await web.post("/cluster/wrong", headers=headers(ADMIN))).status_code == 400
    for payload in (b"{}", b"[]", b"!"):
        with pytest.raises(grpc.aio.AioRpcError) as failure:
            await rpc.Cluster(
                pb.ClusterRequest(operation="wrong", payload_json=payload),
                metadata=metadata(ADMIN),
            )
        assert failure.value.code() == grpc.StatusCode.INVALID_ARGUMENT


def test_external_identity_names_and_webhooks_are_scoped(tmp_path):
    cfg = Settings(
        _env_file=None,
        tenant_mode="multi_tenant",
        webhook_urls=[TARGET],
        tenant_bindings={
            "oidc:uid": GRANT,
            "oauth:uid": {**GRANT, "webhook_urls": [TARGET]},
            "teleport:uid": {**GRANT, "tenant_id": "beta"},
        },
    )
    policy = TenantPolicy(cfg, ArtifactStore(tmp_path))
    with pytest.raises(Forbidden):
        policy.access(Principal("static:client", CLIENT_SCOPES, "oauth"))
    task = GPUTask(handler="echo", model="demo", callback_url=TARGET)
    oauth = policy.access(Principal("uid", CLIENT_SCOPES, "oauth"))
    assert oauth.binding
    row = oauth.binding.bind(task).model_dump()
    assert policy.permits_delivery(row, TARGET)
    assert not policy.permits_delivery({**row, "tenant_id": "beta"}, TARGET)
    for method in ("oidc", "teleport"):
        grant = policy.access(Principal("uid", CLIENT_SCOPES, method)).binding
        assert grant
        with pytest.raises(Forbidden):
            grant.bind(task)


def test_invalid_tenant_grants_fail_at_startup():
    with pytest.raises(ValueError):
        create_app(
            Settings(
                _env_file=None, tenant_mode="multi_tenant", allow_unauthenticated=True
            )
        )
    for spec in (
        {"unknown": ["typo"]},
        {"priorities": [5]},
        {"preemption_policies": ["unsafe"]},
        {"slo_limits": {"minimum_throughput": {"min": 8, "max": 1}}},
        {"slo_limits": {"target_p50_ms": {}}},
        {"slo_limits": {"misspelled": {"max": 1}}},
        {"project_ids": ["p", "p"]},
        {"user_id": "   "},
        {"webhook_urls": [TARGET]},
    ):
        with pytest.raises(ValueError):
            create_app(
                Settings(
                    _env_file=None,
                    tenant_mode="multi_tenant",
                    tenant_bindings={"static:client": {**GRANT, **spec}},
                )
            )


def test_shared_worker_batch_keeps_artifact_partitions(tmp_path, monkeypatch):
    monkeypatch.setattr(handlers, "_REGISTRY", {})
    monkeypatch.setattr(handlers, "_OPTIONS", {})
    monkeypatch.setattr(handlers, "_MIDDLEWARE", [])
    monkeypatch.setattr(runtime, "_torch_cuda", lambda: None)

    @handlers.gpu_task("reverse", batch_isolation="shared", batch_size=2)
    def reverse(_ctx, values):
        return [v[::-1] for v in values]

    worker = runtime.Runtime("test", [0], None, {"artifact_root": str(tmp_path)})
    try:
        tasks = [
            GPUTask(model="demo", handler="reverse", tenant_id="t", user_id=u)
            for u in ("alice", "bob")
        ]
        a, b = [worker.artifacts.for_task(t) for t in tasks]
        tasks[0].input_url = a.put(b"one")
        tasks[1].input_url = b.put(b"two")
        entries = [(str(i), task.model_dump(), None) for i, task in enumerate(tasks)]
        result, _ = worker.execute(("run", "reverse", entries))
        assert result[0] == "batch"
        (_, first), (_, second) = result[1]
        assert a.get(first) == b"eno" and b.get(second) == b"owt"
        with pytest.raises(FileNotFoundError):
            b.get(first)
        assert worker.artifacts.prune(time.time() + 1, {second}) == 3
        assert b.get(second) == b"owt"
    finally:
        worker.shutdown()
