"""Exercise terminal cancellation with spawned processes, real Lua and late replies."""

import asyncio
import json
import os
import secrets
import time
from contextlib import asynccontextmanager
from unittest.mock import AsyncMock, Mock

import fakeredis
import httpx
import pytest

from gpu_utilizer import GPUUtilizer
from gpu_utilizer.api.server import GPUUtilizerServer, create_app
from gpu_utilizer.config.settings import Settings
from gpu_utilizer.core.scheduler import GPUScheduler
from gpu_utilizer.handlers import TaskContext
from gpu_utilizer.models.task import GPUTask, JobStatus
from gpu_utilizer.workers.cancellation import CancellationSignals, cancellation_probe


def task(handler="check.cancel"):
    return GPUTask(model="test", handler=handler, memory_estimate=1, timeout=30)


async def wait(condition, timeout=10):
    async with asyncio.timeout(timeout):
        while not condition():
            await asyncio.sleep(0.005)


@pytest.fixture
def agent(scheduler_queue, tmp_path, monkeypatch):
    monkeypatch.setattr("gpu_utilizer.workers.gpu_worker.PYNVML_AVAILABLE", False)
    monkeypatch.setattr(
        "gpu_utilizer.core.agent_registry._device_keys", lambda ids: ["local-cpu"]
    )

    @asynccontextmanager
    async def serve(grace=1.0):
        s = GPUScheduler(
            scheduler_queue,
            gpu_ids=[0],
            min_workers=1,
            max_workers=1,
            auto_scaling=False,
            cancellation_grace_period=grace,
            handler_modules=["tests.cancellation_handlers"],
            runtime_config={"artifact_root": str(tmp_path), "local_device": "-1"},
        )
        await s.start()
        try:
            yield s
        finally:
            await s.stop(grace=0)

    return serve


async def answer(q, jid):
    async with asyncio.timeout(12):
        async for part in q.watch_results([jid]):
            return part[0]
    raise AssertionError("Missing job")


def test_cancellation_has_an_independent_generation_and_attempt():
    ctx = TaskContext(task(), "j", "worker")
    assert not ctx.is_cancelled() and not ctx.should_yield()
    signals = CancellationSignals()
    assert cancellation_probe(signals.slots, 0) is None
    signals.begin(["j", "other"], {"j": "one", "other": "two"})
    ctx._is_cancelled = cancellation_probe(signals.slots, 0)
    ctx._yield_event = asyncio.Event()
    ctx._yield_event.set()
    assert ctx.should_yield() and not ctx.is_cancelled()
    ctx._yield_event.clear()
    assert signals.request("j", "one")
    assert ctx.is_cancelled() and not ctx.should_yield()
    signals.end()
    assert not signals.request("j", "one")
    signals.begin(["j"], {"j": "retry"})
    ctx._is_cancelled = cancellation_probe(signals.slots, 0)
    assert not signals.request("j", "one") and not ctx.is_cancelled()
    assert signals.request("j", "retry") and ctx.is_cancelled()
    signals.end()
    with pytest.raises(ValueError):
        signals.begin(["j", "j"], {"j": "retry"})
    with pytest.raises(ValueError):
        signals.begin(["other"], {"j": "retry"})


@pytest.mark.parametrize("invalid", [-1, float("inf"), float("nan")])
def test_invalid_grace(scheduler_queue, invalid, monkeypatch):
    monkeypatch.setenv("CANCELLATION_GRACE_PERIOD", "0.125")
    assert Settings().cancellation_grace_period == 0.125
    with pytest.raises(ValueError):
        Settings(cancellation_grace_period=invalid)
    with pytest.raises(ValueError, match="cancellation_grace_period"):
        GPUScheduler(scheduler_queue, cancellation_grace_period=invalid)


@pytest.mark.parametrize(
    ("remote", "action"), [(False, "return"), (True, "return"), (True, "checkpoint")]
)
async def test_cooperative_cleanup_preserves_process_and_terminal_state(
    agent, scheduler_queue, tmp_path, remote, action
):
    q = scheduler_queue
    async with agent() as s:
        job = await q.submit_task(task(), action)
        await wait((tmp_path / "running").exists)
        pid = json.loads((tmp_path / "running").read_text())
        flight = s.running_jobs[job]
        api = q if remote else s
        assert await api.cancel_job(job)
        assert not await api.cancel_job(job)
        assert (await answer(q, job)).status == JobStatus.CANCELLED
        await wait(lambda: job not in s.running_jobs)
        assert json.loads((tmp_path / "cleaned").read_text()) == [True, False]
        assert flight.cancel_timer is None
        result = await q.get_result(job)
        assert result.status == JobStatus.CANCELLED and result.result_data is None
        assert await q.pending_count() == 0
        # A late timer for the cancelled flight cannot touch the replacement.
        s._force_cancel(flight)
        await s._cancel_member(flight, job)
        probe = await answer(q, await q.submit_task(task(), "probe"))
        assert probe.result_data == [pid, False, False]


async def test_late_success_after_remote_cancel_before_poll(
    agent, scheduler_queue, tmp_path
):
    q = scheduler_queue
    async with agent() as s:
        job = await q.submit_task(task(), "late")
        await wait((tmp_path / "running").exists)
        s._next_cancel_check = time.monotonic() + 60
        assert await q.cancel_job(job)
        (tmp_path / "allow").touch()
        await wait(lambda: job not in s.running_jobs)
        assert json.loads((tmp_path / "cleaned").read_text()) == [False, False]
        reply = await q.get_result(job)
        assert reply.status == JobStatus.CANCELLED and reply.result_data is None


@pytest.mark.parametrize("grace", [0, 0.18])
async def test_forced_teardown_then_replacement(
    agent, scheduler_queue, tmp_path, grace
):
    q = scheduler_queue
    async with agent(grace) as s:
        job = await q.submit_task(task(), "ignore")
        await wait((tmp_path / "running").exists)
        old = json.loads((tmp_path / "running").read_text())
        start = time.monotonic()
        assert await s.cancel_job(job)
        assert (await q.get_result(job)).status == JobStatus.CANCELLED
        await wait(lambda: job not in s.running_jobs, 5)
        assert time.monotonic() - start >= grace - 0.01
        assert not (tmp_path / "cleaned").exists()
        probe = await answer(q, await q.submit_task(task(), "probe"))
        assert probe.result_data[0] != old and probe.result_data[1:] == [False, False]


async def test_microbatch_cancellation_keeps_original_lane_indices(
    agent, scheduler_queue, tmp_path
):
    q = scheduler_queue
    jobs, error = await q.submit_batch([(task("check.lanes"), i) for i in range(4)])
    assert not error
    async with agent(0.05) as s:
        await wait((tmp_path / "started-0").exists)
        pid = json.loads((tmp_path / "started-0").read_text())
        assert len(s.running_jobs[jobs[0]].claims) == 4
        for i in (0, 2, 3):
            assert await s.cancel_job(jobs[i])
        await asyncio.sleep(0.1)
        (tmp_path / "allow").touch()
        result = await answer(q, jobs[1])
        assert result.result_data == [1, False, pid]
        assert json.loads((tmp_path / "lanes-0").read_text()) == [False, [True, False]]
        assert json.loads((tmp_path / "lanes-2").read_text()) == [True, [True, True]]
        assert [r.status for r in await q.get_results(jobs)] == [
            JobStatus.CANCELLED,
            JobStatus.COMPLETED,
            JobStatus.CANCELLED,
            JobStatus.CANCELLED,
        ]


async def test_remote_group_cancellation_notifies_every_lane(
    agent, scheduler_queue, tmp_path
):
    q = scheduler_queue
    tasks = []
    for i in range(4):
        item = task("check.lanes")
        item.group_id = "cancel-me"
        tasks.append((item, i))
    jobs, error = await q.submit_batch(tasks)
    assert not error
    async with agent(2) as s:
        await wait((tmp_path / "started-0").exists)
        flight = s.running_jobs[jobs[0]]
        assert await q.cancel_group("cancel-me") == 4
        await wait(lambda: flight.cancel_timer is not None)
        timer = flight.cancel_timer
        assert timer is not None
        await s._cancel_member(flight, jobs[0])
        assert timer is flight.cancel_timer
        (tmp_path / "allow").touch()
        await wait(lambda: not s.running_jobs)
        assert timer.cancelled()
        for i in (0, 2):
            assert json.loads((tmp_path / f"lanes-{i}").read_text()) == [
                True,
                [True, True],
            ]
        assert all(
            r is not None and r.status == JobStatus.CANCELLED
            for r in await q.get_results(jobs)
        )
        assert not await q.cancelled_jobs({})


async def test_lost_lease_is_not_a_terminal_cancellation(scheduler_queue):
    q = scheduler_queue
    s = GPUScheduler(q)
    worker = Mock()
    worker.cancel = AsyncMock()
    pool = Mock()
    pool.workers = {"w": worker}
    s.worker_pool = pool
    claim = Mock(job_id="j", attempt="token")
    flight = Mock(executing=True, claims=[claim], cancelled=set())
    flight.plan.worker_id = "w"
    s._flights["w"] = flight
    q.lost_attempts = AsyncMock(return_value={"j"})
    q.cancelled_jobs = AsyncMock(side_effect=OSError("lost Redis after lease check"))
    await s._check_cancellations()
    worker.cancel.assert_awaited_once()
    worker.task_process.cancellation.request.assert_not_called()
    await s._cancel_member(flight, "foreign")
    assert flight.cancelled == {"j"}


def test_stale_timer_cannot_interrupt_a_reused_worker(scheduler_queue):
    s = GPUScheduler(scheduler_queue)
    old = Mock(executing=True)
    old.plan.worker_id = "w"
    s._flights["w"] = Mock()
    s._force_cancel(old)


async def test_cross_transport_cancellation_with_auth(
    agent, scheduler_queue, tmp_path, monkeypatch
):
    """Use a real gRPC client, authenticated HTTP routes and a spawned worker."""
    url = os.getenv("GPU_UTILIZER_TEST_REDIS_URL")
    if not url:
        fake = fakeredis.FakeServer()
        monkeypatch.setattr(
            "gpu_utilizer.core.queue_manager.redis_async.from_url",
            lambda *a, **kw: fakeredis.FakeAsyncRedis(server=fake),
        )
    token = secrets.token_urlsafe(32)
    cfg = Settings(
        _env_file=None,
        api_only=False,
        gpu_ids=[0],
        workers=1,
        min_workers=1,
        max_workers=1,
        auto_scaling=False,
        grpc_enabled=True,
        grpc_host="127.0.0.1",
        grpc_port=0,
        api_key=None,
        admin_api_key=token,
        allow_unauthenticated=False,
        redis_url=url or "redis://localhost",
        namespace=scheduler_queue.queue_prefix,
        handler_modules=["tests.cancellation_handlers"],
        artifact_root=str(tmp_path),
        cancellation_grace_period=1.75,
    )
    server = GPUUtilizerServer(settings=cfg)
    app = create_app(server_instance=server)
    await server.startup(local_device="-1")
    try:
        scheduler = server.scheduler
        assert scheduler is not None and scheduler.cancellation_grace_period == 1.75
        async with (
            GPUUtilizer(
                f"grpc://127.0.0.1:{server.grpc_port}", api_key=token
            ) as client,
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://test"
            ) as api,
        ):
            jid = await client.submit(task(), "return")
            await wait(lambda: any(tmp_path.rglob("running")))
            path = f"/jobs/{jid}"
            assert (await api.delete(path)).status_code == 401
            assert not any(tmp_path.rglob("cleaned"))
            response = await api.delete(
                path, headers={"Authorization": "Bearer " + token}
            )
            assert response.status_code == 200 and response.json() == {
                "cancelled": True
            }
            await wait(lambda: jid not in scheduler.running_jobs)
            assert json.loads(next(tmp_path.rglob("cleaned")).read_text()) == [
                True,
                False,
            ]
            assert (await client.get_job_info(jid))["status"] == "cancelled"
            assert not await client.cancel_job(jid)
    finally:
        await server.shutdown()


@pytest.mark.gpu
@pytest.mark.integration
@pytest.mark.skipif(os.getenv("GPU_UTILIZER_TEST_CUDA") != "1", reason="opt-in CUDA")
async def test_cuda_lane_cancel_after_launch_preserves_sibling_and_worker(
    scheduler_queue, tmp_path
):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    q = scheduler_queue
    jobs, error = await q.submit_batch([(task("check.cuda"), i) for i in (3, 5)])
    assert not error
    scheduler = GPUScheduler(
        q,
        gpu_ids=[0],
        min_workers=1,
        max_workers=1,
        auto_scaling=False,
        cancellation_grace_period=0.1,
        handler_modules=["tests.cancellation_handlers"],
        runtime_config={"artifact_root": str(tmp_path), "local_device": "0"},
    )
    await scheduler.start()
    try:
        marker = tmp_path / "cuda-started"
        await wait(marker.exists, timeout=30)
        pid = json.loads(marker.read_text())
        assert await q.cancel_job(jobs[0])
        assert (await answer(q, jobs[1])).result_data == [25, pid]
        assert (await q.get_result(jobs[0])).status == JobStatus.CANCELLED
        assert json.loads((tmp_path / "cuda-finished").read_text()) == [
            False,
            [True, False],
            [9, 25],
        ]
        followup = await q.submit_task(task("check.cuda"), 7)
        assert (await answer(q, followup)).result_data == [49, pid]
    finally:
        await scheduler.stop(grace=0)
