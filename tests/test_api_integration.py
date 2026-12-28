"""Exercise the actual SDK, FastAPI routes and Redis Lua scripts without a GPU."""

from datetime import datetime, timedelta, timezone

import fakeredis
import httpx
import pytest
from click.testing import CliRunner
from fastapi.testclient import TestClient

from gpu_utilizer import (
    GPUTask,
    GPUUtilizer,
    JobFailed,
    JobResult,
    Priority,
    SubmissionError,
    gpu_task,
)
from gpu_utilizer.api.server import GPUUtilizerServer, create_app
from gpu_utilizer.cli import main
from gpu_utilizer.config import Settings
from gpu_utilizer.core import queue_manager


@pytest.fixture(name="settings")
def settings_fixture(tmp_path, monkeypatch):
    """Build an authenticated server with isolated temporary artifacts."""
    shared = fakeredis.FakeServer()
    monkeypatch.setattr(
        queue_manager.redis_async,
        "from_url",
        lambda *args, **kwargs: fakeredis.FakeAsyncRedis(server=shared),
    )
    return Settings(
        _env_file=None,
        grpc_enabled=False,
        api_only=True,
        workers=1,
        api_key=None,
        allow_unauthenticated=True,
        artifact_root=str(tmp_path),
        max_artifact_mb=1,
        enable_metrics=True,
        gpu_ids=[],
        max_queue_size=1000,
        retry_backoff=0,
    )


@pytest.fixture(name="web")
async def web_fixture(settings):
    """Run the API lifespan around the test client."""
    app = create_app(settings)
    server = app.state.server
    async with app.router.lifespan_context(app):
        async with GPUUtilizer("http://test") as client:
            client._client = httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url=client.base_url
            )
            yield client, server


@gpu_task(
    "api.submit",
    model="test-model",
    queue="images",
    priority="realtime",
    retries=1,
    memory_mb=43,
)
def decorated(_ctx, data):
    """Expose a decorated handler for SDK binding tests."""
    return data


@gpu_task("api.reverse")
def reverse(_ctx, data):
    """Reverse a binary input inside the execution process."""
    return data[::-1]


def test_settings_server_and_cli(monkeypatch):
    """Verify that CLI overrides reach the server settings."""
    monkeypatch.setenv("GPU_IDS", "[1,2]")
    monkeypatch.setenv("MAX_WORKERS", "5")
    monkeypatch.setenv("HANDLER_LIMITS", '{"api.submit":2}')
    monkeypatch.setenv("API_ONLY", "false")
    cfg = Settings(_env_file=None)
    server = GPUUtilizerServer(settings=cfg)
    assert server.gpu_ids == [1, 2] and server.max_workers == 5
    assert server.settings.queue_options()["handler_limits"] == {"api.submit": 2}
    assert CliRunner().invoke(main, ["submit", "--help"]).exit_code == 0
    assert CliRunner().invoke(main, ["serve", "--workers", "2"]).exit_code == 2


def test_sync_submission_and_auth(settings):
    """Check synchronous submissions and authentication failures."""
    settings.allow_unauthenticated = False
    settings.admin_api_key = "private-token"
    app = create_app(settings)
    with (
        TestClient(app) as http,
        GPUUtilizer("http://testserver", api_key=settings.admin_api_key) as client,
    ):
        assert http.get("/", follow_redirects=False).status_code == 303
        assert http.get("/health").status_code == 200
        assert http.get("/jobs").status_code == 401

        # Exercise SDK headers and timeouts on an actual httpx client. The
        # in-process Starlette transport does not implement network timeouts.
        def send(request: httpx.Request) -> httpx.Response:
            response = http.request(
                request.method,
                str(request.url),
                headers=dict(request.headers),
                content=request.content,
            )
            return httpx.Response(
                response.status_code,
                headers=dict(response.headers),
                content=response.content,
            )

        client._sync_client = httpx.Client(
            transport=httpx.MockTransport(send), **client._options
        )
        bound = decorated.using(client)
        initial = bound.delay({"x": 1})
        assert initial.info()["priority"] == 0
        assert initial.info()["handler"] == "api.submit"
        after = bound.delay(None, depends_on=initial)
        assert after.info()["status"] == "waiting"
        scheduled = bound.perform_in(120, "later")
        assert scheduled.info()["status"] == "scheduled"
        repeat = bound.periodic(60, "regular")
        assert repeat.cancel_schedule()
        assert not repeat.cancel_schedule()
        assert scheduled.cancel()
        assert scheduled.history()
        with pytest.raises(JobFailed) as exc:
            scheduled.get(timeout=1)
        assert exc.value.result.status == "cancelled"
        jobs = bound.map(range(4), group_id="images", idempotency_key="request")
        assert len(jobs) == 4 and len(jobs.info()) == 4
        assert [
            j.job_id
            for j in bound.map(range(4), group_id="images", idempotency_key="request")
        ] == [j.job_id for j in jobs]
        first = bound.map(range(2), idempotency_key="generated-group")
        repeated = bound.map(range(2), idempotency_key="generated-group")
        assert first.group_id == repeated.group_id and len(repeated.info()) == 2
        ref = client.upload_sync(b"saved")
        assert client.download_sync(ref) == b"saved"
        assert client._sync.post("/admin/settings/workers?count=1").status_code == 409


async def test_async_sdk_and_status(web):
    """Check async requests and retrieval of server status."""
    client, server = web
    queue = server.queue_manager
    assert server.worker_pool is None
    status = await client.get_status()
    assert status.gpu_count == 0 and not status.workers
    assert await client.health_check()
    assert await client.pause_priority(Priority.REALTIME)
    handle = await decorated.using(client).adelay(
        {"image": "test"}, idempotency_key="example"
    )
    assert await queue.get_next_task("w") is None
    assert await client.resume_priority(Priority.REALTIME)
    job_id, task, data = await queue.get_next_task("w")
    assert data == {"image": "test"}
    assert (
        task.queue == "images" and task.memory_estimate == 43 and task.max_retries == 1
    )
    assert handle.job_id == job_id
    assert (await client.get_job_info(job_id))["status"] == "running"
    await queue.complete_task(
        job_id,
        JobResult(
            job_id=job_id, task_id=task.task_id, status="completed", result_data=123
        ),
    )
    assert await handle.aget() == 123 and await client.get_history(job_id)
    assert (await client.get_recent_jobs())[0]["job_id"] == job_id
    assert await client.get_result("missing") is None
    output = await client._client.get("/metrics")
    assert "gpu_utilizer_queue_completed_count" in output.text
    assert (await client._client.get("/agents")).json() == {"agents": []}


async def test_batch_and_replay(web):
    """Verify batch result order and manual replay after failure."""
    client, server = web
    queue = server.queue_manager
    t = GPUTask(
        model="test",
        handler="echo",
        max_retries=0,
        deadline=datetime.now(timezone.utc) + timedelta(days=1),
    )
    ids = await client.submit_batch([t, t], [{"id": 0}, {"id": 1}])
    assert len(set(ids)) == 2
    assert (await queue.get_next_task("w"))[0] == ids[0]
    await queue.fail_task(ids[0], "timeout", error_code="TIMEOUT")
    assert (await client.get_result(ids[0])).error_code == "TIMEOUT"
    assert (await client.get_dead_jobs())[0]["job_id"] == ids[0]
    replay = await client.retry_dead(ids[0])
    assert replay not in ids
    assert await client.cancel_job(ids[1])
    assert (await client.get_job_info(ids[1]))["status"] == "cancelled"
    assert (await queue.get_next_task("w"))[2] == {"id": 0}
    assert await client.cancel_job(replay)
    assert not await client.cancel_job("missing")
    with pytest.raises(ValueError):
        await client.submit_batch([t], [])
    queue.max_queue_size = 1
    with pytest.raises(SubmissionError) as error:
        await client.submit_batch([t, t])
    assert len(error.value.accepted) == 1


async def test_artifacts(web):
    """Round-trip an artifact and handle an unknown digest."""
    client, _ = web
    binary = bytes(range(256))
    url = await client.upload(binary)
    assert url.startswith("artifact://")
    assert url == await client.upload(binary)
    assert await client.download(url) == binary
    with pytest.raises(ValueError):
        await client.download("http://example.local")
    with pytest.raises(httpx.HTTPStatusError) as error:
        await client.upload(bytes(1024 * 1024 + 1))
    assert error.value.response.status_code == 413
    with pytest.raises(httpx.HTTPStatusError) as error:
        await client.download("artifact://" + "0" * 64)
    assert error.value.response.status_code == 404


async def test_embedded_worker_and_api_only_share_a_queue(settings, monkeypatch):
    """A distinct HTTP replica can submit jobs and see the embedded agent."""
    monkeypatch.setattr("gpu_utilizer.workers.gpu_worker.PYNVML_AVAILABLE", False)
    monkeypatch.setattr(
        "gpu_utilizer.core.agent_registry._device_keys", lambda _: ["test-device"]
    )
    settings.namespace = "api-test-queue"
    embedded = create_app(
        settings.model_copy(
            update={
                "api_only": False,
                "gpu_ids": [0],
                "max_workers": 1,
                "agent_id": "test-exec",
                "handler_modules": [__name__],
            }
        )
    )
    remote = create_app(settings)
    async with (
        embedded.router.lifespan_context(embedded),
        remote.router.lifespan_context(remote),
    ):
        async with GPUUtilizer("http://test") as client:
            client._client = httpx.AsyncClient(
                transport=httpx.ASGITransport(app=remote), base_url=client.base_url
            )
            status = await client.get_status()
            assert status.total_workers == status.gpu_count == 1
            assert status.gpus[0].agent_id == "test-exec"
            assert status.gpus[0].telemetry_available is False
            task = GPUTask(model="test", handler="echo", max_retries=0)
            result = await client.submit_and_wait(task, {"item": 1}, timeout=8)
            assert result.result_data is not None
            assert result.result_data["echo"] == {"item": 1}
            assert result.worker_id == status.workers[0]["worker_id"]
            ref = await client.upload(b"image-bytes")
            handle = await reverse.using(client).adelay(input_url=ref)
            processed = await client.wait_for_result(handle.job_id, timeout=8)
            assert processed.result_url is not None
            assert await client.download(processed.result_url) == b"setyb-egami"
            binary = await reverse.using(client).adelay(b"\xff\xfe\x00")
            assert await binary.aget(timeout=8) == b"\x00\xfe\xff"
            raw_task = GPUTask(model="test", handler="api.reverse")
            ids = await client.submit_batch([raw_task, raw_task], [b"ab", b"cd"])
            assert [await client.job(j).aget(8) for j in ids] == [b"ba", b"dc"]
            assert raw_task.input_url is None
            assert remote.state.server.queue_manager.queue_prefix == settings.namespace
            with pytest.raises(JobFailed) as exc:
                await client.submit_and_wait(task, {"force_fail": True}, timeout=8)
            assert exc.value.result.error_code == "TASK_EXECUTION_FAILED"
            dead = await client.get_dead_jobs()
            assert dead[0]["job_id"] == exc.value.result.job_id
            embedded.state.server.scheduler.lost_ownership.set()
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=embedded), base_url=client.base_url
            ) as local:
                assert (await local.get("/health")).status_code == 503
            assert await client.health_check()
    assert embedded.state.server.worker_pool is None
