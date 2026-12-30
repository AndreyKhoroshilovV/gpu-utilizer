"""Failure responses and recovery through the HTTP application without remote services."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import fakeredis
import httpx
import pytest
from redis.exceptions import RedisError

from gpu_utilizer.api import (
    access_keys,
    cluster,
    create_app,
    metrics,
    operations,
    server,
)
from gpu_utilizer.api.permissions import (
    ADMIN,
    READ,
    SUBMIT,
    AuthUnavailable,
    InvalidCredential,
    Principal,
    requires,
)
from gpu_utilizer.api.tenancy import Binding, NotFound, TenantPolicy
from gpu_utilizer.core.queue_manager import QueueCapacityError, QueueManager
from gpu_utilizer.launcher import _PrivateSettings as Settings
from gpu_utilizer.models.task import GPUStatusInfo, GPUTask, SystemStatus

BODY = {"task": {"model": "demo", "handler": "echo"}, "input_data": 42}
HEAD = {"Authorization": "Bearer local-admin"}


@pytest.fixture
async def web(tmp_path):
    cfg = Settings(
        api_only=True,
        admin_api_key="local-admin",
        artifact_root=str(tmp_path),
        cors_origins=["https://app.invalid"],
        auth_cookie_secure=True,
    )
    app = create_app(cfg)
    service = app.state.server
    q = QueueManager()
    q.bind_redis(fakeredis.FakeAsyncRedis())
    service.queue_manager = q
    service.scheduler = SimpleNamespace(is_running=True, lost_ownership=asyncio.Event())
    service.is_running = True
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="https://api.invalid"
    ) as client:
        try:
            yield client, service, q
        finally:
            await q.disconnect()


async def test_bootstrap_refuses_embedded_replicas_and_releases_after_failed_start(
    tmp_path, monkeypatch
):
    cfg = Settings(workers=2, artifact_root=str(tmp_path))
    service = server.GPUUtilizerServer(settings=cfg)
    with pytest.raises(RuntimeError, match="one embedded"):
        await service.startup()
    service.settings.workers = 1
    service.is_running = True
    await service.startup()
    assert service.queue_manager is None
    service.is_running = False
    q = Mock(connect=AsyncMock(), disconnect=AsyncMock())
    scheduler = Mock(
        start=AsyncMock(side_effect=RuntimeError("worker failed")), stop=AsyncMock()
    )
    constructor = Mock(return_value=scheduler)
    monkeypatch.setattr(server, "QueueManager", Mock(return_value=q))
    monkeypatch.setattr(server, "GPUScheduler", constructor)
    with pytest.raises(RuntimeError, match="worker failed"):
        await service.startup(local_device="cpu")
    assert constructor.call_args.kwargs["runtime_config"]["local_device"] == "cpu"
    q.disconnect.assert_awaited_once()
    scheduler.stop.assert_awaited_once()
    assert (
        not service.is_running
        and service.scheduler is None
        and service.queue_manager is None
    )


async def test_api_unavailable_and_cors_preflight(web):
    client, s, q = web
    response = await client.options(
        "/jobs",
        headers={
            "Origin": "https://app.invalid",
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "authorization,x-gpu-project-id",
        },
    )
    assert (
        response.status_code == 200
        and response.headers["access-control-allow-origin"] == "https://app.invalid"
    )
    s.scheduler.lost_ownership.set()
    assert (await client.get("/jobs", headers=HEAD)).status_code == 503
    s.scheduler = None
    assert (await client.get("/status", headers=HEAD)).status_code == 503
    assert (await client.get("/redoc", headers=HEAD)).status_code == 200


@pytest.mark.parametrize(
    ("exc", "code"),
    [
        (RuntimeError("full"), 429),
        (QueueCapacityError(GPUTask(model="demo").priority, budget=True), 429),
        (RuntimeError("private"), 503),
        (RedisError("private"), 503),
    ],
)
async def test_queue_errors_are_sanitized_for_submission_and_replay(
    web, monkeypatch, exc, code
):
    client, s, q = web
    for func, path in (("submit_task", "/jobs"), ("retry_dead", "/jobs/missing/retry")):
        monkeypatch.setattr(q, func, AsyncMock(side_effect=exc))
        response = await client.post(path, headers=HEAD, json=BODY)
        assert response.status_code == code and "private" not in response.text
        if isinstance(exc, QueueCapacityError):
            assert response.json()["detail"] == "Queued job budget reached"


async def test_request_validation_and_missing_job_lifecycle(web):
    client, s, q = web
    assert (await client.get("/jobs/not_found", headers=HEAD)).status_code == 404
    assert (await client.post("/jobs/not_found/retry", headers=HEAD)).status_code == 404
    assert (await client.post("/jobs/batch", headers=HEAD, json=[])).status_code == 422
    assert (
        await client.post(
            "/jobs",
            headers=HEAD,
            json={"task": {"model": "demo", "tenant_id": "unexpected"}},
        )
    ).status_code == 403
    q.max_request_bytes = 1
    assert (await client.post("/jobs", headers=HEAD, json=BODY)).status_code == 413
    assert (
        await client.post("/jobs/batch", headers=HEAD, json=[BODY])
    ).status_code == 422
    assert not await q.pending_count()


async def test_admin_capacity_limits_queue_flush_and_long_poll(web):
    client, s, q = web
    s.worker_pool = SimpleNamespace(gpu_ids=[2], max_workers=2)
    for endpoint in ("drain", "resume"):
        assert (
            await client.post("/admin/gpus/3/" + endpoint, headers=HEAD)
        ).status_code == 404
    assert (
        await client.post("/admin/settings/workers?count=3", headers=HEAD)
    ).status_code == 422
    assert (await client.get("/admin/memory/task/missing", headers=HEAD)).json()[
        "events"
    ] == []
    jid = (await client.post("/jobs", headers=HEAD, json=BODY)).json()["job_id"]
    poll = await asyncio.wait_for(
        client.post("/results?wait=0.1", headers=HEAD, json=[jid]), 2
    )
    assert poll.json() == []
    assert not q._result_waiters
    assert (await client.delete("/admin/queues/1", headers=HEAD)).json() == {
        "removed": 1
    }
    assert (await q.get_result(jid)).status == "cancelled"


async def test_long_poll_stops_when_redis_completes_during_cancellation(
    web, monkeypatch
):
    client, _, queue = web
    reads = 0

    async def racing_read(ids):
        nonlocal reads
        reads += 1
        if reads == 1:
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                # An inner wait_for can return a completed read as its caller times out.
                return [None] * len(ids)
        return [None] * len(ids)

    monkeypatch.setattr(queue, "get_results", racing_read)
    response = await asyncio.wait_for(
        client.post("/results?wait=0.01", headers=HEAD, json=["pending"]), 1.5
    )
    assert response.json() == []
    assert reads == 1
    assert not queue._result_waiters


async def test_sso_unconfigured_and_missing_or_duplicate_identity(web, monkeypatch):
    client, s, q = web
    for method in ["login", "callback"]:
        assert (await client.get("/auth/oidc/" + method)).status_code == 404
    s.settings.oidc_client_id = "local"
    assert (await client.get("/auth/oidc/callback?error=denied")).status_code == 401
    assertion = ("teleport-jwt-assertion", "test")
    assert (
        await client.get("/jobs", headers=[assertion, assertion])
    ).status_code == 401
    monkeypatch.setattr(s.auth.identity, "teleport", AsyncMock(return_value=None))
    assert (await client.get("/jobs", headers=[assertion])).status_code == 401
    monkeypatch.setattr(
        s.auth.identity, "teleport", AsyncMock(side_effect=AuthUnavailable)
    )
    assert (await client.get("/jobs", headers=[assertion])).status_code == 503


async def test_dashboard_cannot_create_session_from_another_cookie_or_readless_identity(
    web, monkeypatch
):
    client, s, q = web
    csrf = {"x-gpu-csrf": "1"}
    response = await client.post("/auth/session", headers={**HEAD, **csrf})
    assert response.status_code == 200 and "__Host-gpu_session" in response.cookies
    assert (await client.post("/auth/session", headers=csrf)).status_code == 401
    s.settings.oidc_client_id = "local"
    principal = Principal("oidc", frozenset({SUBMIT}), "oidc")
    monkeypatch.setattr(s.auth, "finish_oidc", AsyncMock(return_value=principal))
    response = await client.get("/auth/oidc/callback?code=ok&state=ok")
    assert response.status_code == 403 and "jobs:read" in response.text


async def test_invalid_or_expired_session_and_consumed_oidc_state(web, monkeypatch):
    _, s, q = web
    for principal in (
        Principal("a", frozenset({READ}), "teleport"),
        Principal("b", frozenset({READ}), "oidc", 1),
    ):
        with pytest.raises(InvalidCredential):
            await s.auth.login(principal)
    authorize = AsyncMock(return_value="https://auth.invalid")
    exchange = AsyncMock(return_value=None)
    monkeypatch.setattr(s.auth.identity, "authorize_url", authorize)
    monkeypatch.setattr(s.auth.identity, "exchange", exchange)
    _, browser = await s.auth.start_oidc()
    assert authorize.await_args is not None
    for _ in range(2):
        with pytest.raises(InvalidCredential):
            await s.auth.finish_oidc(browser, authorize.await_args.args[0], "code")
    exchange.assert_awaited_once()
    s.queue_manager = None
    with pytest.raises(AuthUnavailable):
        await s.auth.keys.list_keys()


async def test_history_window_and_disabled_cleanup(web):
    _, service, _ = web
    with pytest.raises(ValueError, match="24 hours"):
        await service.operations.history(25)
    assert await service.operations.cleanup(0) == 0


async def test_monitoring_recovers_from_cleanup_failure_then_stops(web, monkeypatch):
    _, service, _ = web
    ops = service.operations
    service.settings.artifact_ttl = 90
    sample = AsyncMock()
    cleanup = AsyncMock(side_effect=[OSError("busy"), 1])

    async def sleep(seconds):
        assert seconds == 30
        if sample.await_count == 2:
            ops._stopping = True

    monkeypatch.setattr(operations, "asyncio", SimpleNamespace(sleep=sleep))
    monkeypatch.setattr(ops, "sample", sample)
    monkeypatch.setattr(ops, "cleanup", cleanup)
    await ops._collect()
    assert cleanup.await_count == 2
    cleanup.assert_awaited_with(90)


async def test_monitoring_does_not_cleanup_after_stop(web, monkeypatch):
    _, service, _ = web
    ops = service.operations
    service.settings.artifact_ttl = 90

    async def stop():
        ops._stopping = True

    cleanup = AsyncMock()
    monkeypatch.setattr(ops, "sample", stop)
    monkeypatch.setattr(ops, "cleanup", cleanup)
    await ops._collect()
    cleanup.assert_not_awaited()


async def test_outbox_retries_after_redis_outage(web, monkeypatch):
    _, service, _ = web
    ops = service.operations
    deliver = AsyncMock(side_effect=[RedisError("temporary"), False])

    async def sleep(seconds):
        assert seconds == 0.5
        if deliver.await_count == 2:
            ops._stopping = True

    monkeypatch.setattr(operations, "asyncio", SimpleNamespace(sleep=sleep))
    monkeypatch.setattr(ops, "deliver_one", deliver)
    await ops._deliver()
    assert deliver.await_count == 2


def test_ambiguous_device_series_suppressed_until_server_ids_available():
    status = SystemStatus(
        total_workers=2,
        active_workers=0,
        idle_workers=2,
        failed_workers=0,
        total_queued_tasks=0,
        running_tasks=0,
        queue_stats={},
        gpu_count=2,
        gpu_utilization=0,
        gpu_memory_used=0,
        gpu_memory_total=16384,
        gpus=[GPUStatusInfo(gpu_id=0, agent_id=name) for name in ("a", "b")],
        uptime=1,
        throughput=0,
        error_rate=0,
    )
    assert "gpu_utilizer_memory_total_mb" not in metrics.prometheus(status)
    status.metrics["server_ids"] = {"a": "server1", "b": "server2"}
    assert metrics.prometheus(status).count("gpu_utilizer_memory_total_mb") == 2


async def test_key_collision_preserves_original_and_exhaustion_is_a_conflict(
    web, monkeypatch
):
    client, s, q = web
    monkeypatch.setattr(access_keys.secrets, "token_hex", lambda n: "a" * 32)
    spec = access_keys.KeyRequest(name="demo")
    issued = await s.auth.keys.issue(spec, "admin")
    with pytest.raises(RuntimeError, match="already exists"):
        await s.auth.keys.issue(spec, "admin")
    assert await s.auth.keys.authenticate(issued["key"])
    monkeypatch.setattr(access_keys, "MAX_KEYS", 1)
    response = await client.post("/admin/keys", headers=HEAD, json={"name": "extra"})
    assert response.status_code == 409


async def test_multi_tenant_checks_reject_malformed_ids_even_for_admin(
    web, monkeypatch
):
    _, s, q = web
    settings = s.settings.model_copy(update={"tenant_mode": "multi_tenant"})
    with pytest.raises(ValueError, match="requires authentication"):
        TenantPolicy(
            settings.model_copy(update={"allow_unauthenticated": True}), s.artifacts
        )
    policy = TenantPolicy(settings, s.artifacts)
    access = policy.access(Principal("admin", frozenset({ADMIN}), "key"))
    valid = "job_" + "c" * 32
    with pytest.raises(ValueError, match="256"):
        await access.check(q, [valid] * 257)
    with pytest.raises(NotFound):
        await access.check(q, ["x"])
    check = AsyncMock()
    monkeypatch.setattr(q, "ownership", check)
    await access.check(q, [valid])
    check.assert_not_awaited()
    grant = Binding(tenant_id="t", user_id="u", models=["a"])
    with pytest.raises(ValueError, match="dependency"):
        grant.bind(GPUTask(model="a", depends_on=["invalid"]))


def test_invalid_permissions_and_conflicting_admin_patch():
    with pytest.raises(ValueError, match="Unknown permission"):
        requires("jobs:typo")
    with pytest.raises(ValueError, match="Remove budgets"):
        cluster.SetBudgets.model_validate(
            {
                "enabled": False,
                "budgets": [{"scope": "cluster", "max_concurrent_jobs": 1}],
            }
        )
