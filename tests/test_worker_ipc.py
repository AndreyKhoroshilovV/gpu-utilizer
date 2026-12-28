"""Worker IPC, device-specific sizing, graceful drain and startup admission."""

import asyncio
import os
from datetime import datetime, timedelta, timezone
from multiprocessing.shared_memory import SharedMemory
from pathlib import Path

import fakeredis.aioredis
import pytest

from gpu_utilizer import GPUTask, JobStatus
from gpu_utilizer.config.settings import Settings
from gpu_utilizer.core.queue_manager import QueueManager
from gpu_utilizer.workers import shared_inputs
from gpu_utilizer.workers.worker_pool import WorkerPool
from scripts.load_profile import BatchProfile, ProfiledPool, TimedQueue


@pytest.fixture(autouse=True)
def cpu(monkeypatch):
    """Run IPC tests without relying on host GPU telemetry."""
    monkeypatch.syspath_prepend(str(Path(__file__).parent))
    monkeypatch.setattr("gpu_utilizer.workers.gpu_worker.PYNVML_AVAILABLE", False)
    monkeypatch.setattr("gpu_utilizer.workers.context_manager.CUDA_AVAILABLE", False)
    monkeypatch.setenv("MODEL_WARMUP", "{}")


@pytest.fixture(name="segments")
def segments_fixture(monkeypatch):
    """Track shared memory segments allocated by the parent."""
    names = []

    def create(**kwargs):
        segment = SharedMemory(**kwargs)
        names.append(segment.name)
        return segment

    monkeypatch.setattr(shared_inputs, "SharedMemory", create)
    yield names
    for name in names:
        with pytest.raises(FileNotFoundError):
            SharedMemory(name=name)


async def test_batch_shared_inputs_and_live_progress_fenced_in_redis(segments):
    """Report progress only for the current attempt of each shared input."""
    q = QueueManager(serialization="msgpack")
    q.bind_redis(fakeredis.aioredis.FakeRedis())
    pool = WorkerPool([0], handler_modules=["worker_ipc_handlers"])
    await pool.start()
    try:
        wid = pool.idle_workers[0]
        task = GPUTask(model="test", handler="ipc.read")
        n = 1 << 20
        jobs = [
            await q.submit_task(task, {"payload": [data]})
            for data in [b"!" * n, "ё" * n]
        ]
        assert pool.reserve(wid, task)
        items = await q.claim_tasks(jobs, wid)
        attempt = q.attempt_id(jobs[0])
        assert attempt is not None
        attempts = {jobs[0]: attempt, jobs[1]: "previous-attempt"}
        observed = asyncio.Event()

        async def report(job, value, token):
            accepted = await q.update_progress(job, value, token)
            if accepted:
                observed.set()
            return accepted

        pool.progress_callback = report
        running = asyncio.create_task(
            pool.execute_reserved(wid, items, attempts=attempts)
        )
        await asyncio.wait_for(observed.wait(), timeout=5)
        assert not running.done()
        current = await q.get_job_info(jobs[0])
        assert current is not None and current["progress"] == 0.25
        results = await running
        assert [r.result_data for r in results] == [
            ["bytes", n, 33, 33],
            ["str", n, "ё", "ё"],
        ]
        current = await q.get_job_info(jobs[0])
        stale = await q.get_job_info(jobs[1])
        assert current is not None and current["progress"] == 1
        assert stale is not None and not stale.get("progress")
        assert pool.workers[wid].task_process.progress_callback is None
        assert len(segments) == 2
        pool.release(wid)
        assert await pool.set_gpu_target(0, 0)
        assert pool.retired_metrics["shared_memory_inputs"] == 2
        assert pool.retired_metrics["shared_memory_bytes"] == 3 * n
    finally:
        await pool.stop()
        await q.disconnect()


async def test_shared_inputs_timeout_crash_and_fallback(segments, monkeypatch):
    """Release shared input segments on timeout, child exit and fallback."""
    pool = WorkerPool(
        [0],
        handler_modules=["worker_ipc_handlers", "handlers_for_tests"],
        runtime_config={"shared_memory_threshold_bytes": 64},
    )
    await pool.start()
    try:
        worker = next(iter(pool.workers.values()))
        for handler, code in [
            ("ipc.wait", "TIMEOUT"),
            ("test.crash", "WORKER_CRASHED"),
        ]:
            r = await pool.execute_task(
                GPUTask(model="x", handler=handler, timeout=1), b"x" * 256
            )
            assert r.error_code == code, r.error_message
        assert len(segments) == 2

        def unavailable(**kwargs):
            raise OSError("no shared memory")

        monkeypatch.setattr(shared_inputs, "SharedMemory", unavailable)

        async def unavailable_progress(job, value):
            raise ConnectionError("offline")

        worker.task_process.progress_callback = unavailable_progress
        result = await pool.execute_task(
            GPUTask(model="x", handler="ipc.read"),
            {"payload": [bytearray(b"z" * 256)]},
        )
        assert result.status == JobStatus.COMPLETED
        assert result.result_data == ["bytearray", 256, 122, 122]
        assert worker.metrics()["shared_memory_fallbacks"] == 1
        assert worker.metrics()["process_restarts"] == 2
    finally:
        await pool.stop()


async def test_preload_size_warmup_and_precision_specific_reclamation():
    """Reclaim only eligible models of the specified precision."""
    pool = WorkerPool(
        [0],
        handler_modules=["runtime_handlers"],
        runtime_config={"model_warmup": {"adder": "v1"}, "model_cache_mb": 128},
    )
    await pool.start()
    try:
        worker = next(iter(pool.workers.values()))
        original = GPUTask(model="adder", version="v1", handler="runtime.batch")
        other = original.model_copy(update={"tags": {"precision": "bf16"}})
        assert [e["action"] for e in worker.metrics()["model_events"]] == ["load"]
        assert worker.preload_mb(original) == 32
        assert worker.preload_mb(other) == 64
        assert worker.preload_mb(GPUTask(model="x", model_memory_mb=40)) == 72
        assert not worker.has_model(other)
        assert await worker.warmup(other)
        assert worker.has_model(original) and worker.has_model(other)
        assert worker.reclaimable_mb(other) == 32
        assert await worker.make_room(other, 16) == 32
        assert not worker.has_model(original) and worker.has_model(other)
        assert await pool.set_gpu_target(0, 0)
        events = list(pool.retired_model_events)
        assert [e["action"] for e in events] == ["load", "load", "evict"]
        assert events[1]["precision"] == "bf16"
        assert all(e["worker_id"] == worker.worker_id for e in events)
        assert pool.retired_metrics["model_loads"] == 2
        assert pool.retired_metrics["model_evictions"] == 1
        assert "pinned_pool_mb" not in pool.retired_metrics
    finally:
        await pool.stop()


async def test_strict_telemetry_rejects_unverified_and_stale_vram():
    """Block placements on unverified or expired telemetry."""
    pool = WorkerPool([0], max_workers=2, strict_telemetry=True)
    with pytest.raises(RuntimeError, match="VRAM"):
        await pool.start()
    pool.strict_telemetry = False
    await pool.start()
    try:
        worker = next(iter(pool.workers.values()))
        pool.strict_telemetry = True
        task = GPUTask(model="test", handler="echo")
        assert not pool.reserve(worker.worker_id, task)
        assert not await pool.set_gpu_target(0, 2)
        sample = worker.gpu_info[0]
        sample.telemetry_available, sample.name = True, "Test GPU"
        worker.last_heartbeat -= timedelta(minutes=5)
        assert not pool.reserve(worker.worker_id, task)
        worker.last_heartbeat = datetime.now(timezone.utc)
        assert pool.reserve(worker.worker_id, task)
    finally:
        await pool.stop()


async def test_per_device_drain_blocks_new_work_and_preserves_reservations():
    """Keep existing reservations during a device-specific drain."""
    pool = WorkerPool([0, 1], max_workers=3)
    await pool.start()
    try:
        assert await pool.set_gpu_target(0, 2)
        first, second = [
            wid for wid, ids in pool.worker_assignments.items() if ids == [0]
        ]
        task = GPUTask(model="test", handler="echo")
        assert pool.reserve(first, task)
        pool.set_draining(0)
        assert not pool.reserve(second, task)
        assert not await pool.set_gpu_target(0, 0)
        assert second not in pool.workers
        assert not await pool.set_gpu_target(0, 2)
        await pool.auto_scale(100, eligible_gpus=[0])
        assert len(pool.workers) == 2
        result = await pool.execute_reserved(first, [("j", task, 123)])
        assert result[0].result_data is not None
        assert result[0].result_data["echo"] == 123
        pool.release(first)
        assert await pool.set_gpu_target(0, 0)
        assert list(pool.worker_assignments.values()) == [[1]]
        pool.set_draining(0, False)
        assert await pool.set_gpu_target(0, 1)
        assert len(pool.workers) == 2
    finally:
        await pool.stop()


@pytest.mark.parametrize("threads", [None, 1])
async def test_profiled_child_and_thread_isolation(monkeypatch, threads):
    """Exercise the real child pipe and check CPU limits stay process-local."""
    monkeypatch.setenv("OMP_NUM_THREADS", "3")
    monkeypatch.setenv("MKL_NUM_THREADS", "4")
    queue = TimedQueue()
    queue.bind_redis(fakeredis.aioredis.FakeRedis())
    pool = ProfiledPool(
        [0],
        handler_modules=["worker_ipc_handlers"],
        runtime_config={
            **Settings(worker_cpu_threads=threads, model_warmup={}).worker_options(),
            "profile_batches": True,
        },
    )
    profile = pool.profile = queue.profile = BatchProfile()
    await pool.start()
    try:
        worker_id = pool.idle_workers[0]
        task = GPUTask(model="test", handler="ipc.threads")
        ids, error = await queue.submit_batch([(task, None)])
        assert not error
        assert (await queue.peek_and_count())[0] == 1
        assert pool.reserve(worker_id, task)
        items = await queue.claim_tasks(ids, worker_id)
        (result,) = await pool.execute_reserved(worker_id, items)
        assert result.result_data == (["1", "1"] if threads else ["3", "4"])
        assert (
            os.environ["OMP_NUM_THREADS"] == "3"
            and os.environ["MKL_NUM_THREADS"] == "4"
        )
        attempt = queue.attempt_id(ids[0])
        assert attempt is not None
        assert await queue.complete_tasks([(ids[0], result, attempt)]) == [True]
        await queue.get_results(ids)
        pool.release(worker_id)
        report = profile.summary()
        assert report["jobs"] == 1
        timings = report["batch_ms"]
        assert timings["roundtrip"]["mean"] >= timings["child"]["mean"] > 0
        assert "cuda_batch_gap" not in timings
        assert set(report["queue_ms"]) == {"submit", "peek", "claim", "commit", "read"}
    finally:
        await pool.stop()
        await queue.disconnect()
