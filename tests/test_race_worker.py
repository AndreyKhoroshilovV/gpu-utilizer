"""Scheduled interleavings of physical workers, memory readers and CPU stream doubles."""

import asyncio
import multiprocessing
import sys
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from multiprocessing.shared_memory import SharedMemory
from types import SimpleNamespace

import pytest

from gpu_utilizer import GPUTask, JobStatus, gpu, handlers, local
from gpu_utilizer.core.admission import Placement
from gpu_utilizer.core.scheduler import GPUScheduler
from gpu_utilizer.local_tuning import Device
from gpu_utilizer.workers import shared_inputs
from gpu_utilizer.workers.gpu_worker import GPUWorker
from gpu_utilizer.workers.runtime import _Timing
from gpu_utilizer.workers.worker_pool import WorkerPool
from tests.test_stream_scheduling import streams as streams


@pytest.fixture
def local_device(monkeypatch):
    gpu.shutdown()
    monkeypatch.delenv("GPU_UTIL_URL", raising=False)
    monkeypatch.setenv("MODEL_CACHE_MB", "8")
    monkeypatch.setenv("MODEL_CPU_CACHE_MB", "16")
    monkeypatch.setenv("MODEL_SHARED_CACHE_MB", "0")
    for name in ("_REGISTRY", "_OPTIONS"):
        monkeypatch.setattr(handlers, name, getattr(handlers, name).copy())
    monkeypatch.setattr(local, "discover_devices", lambda: [Device(0, 0, 128, 256)])
    yield
    gpu.shutdown()


@pytest.mark.parametrize("fails", [False, True])
@pytest.mark.parametrize("pending", [True, False])
def test_local_reader_lives_until_enqueued_kernel_finishes(
    race, local_device, monkeypatch, fails, pending
):
    """A handler can launch work and raise before the current stream is idle."""
    launched, finish = threading.Event(), threading.Event()
    returned, observed = threading.Event(), threading.Event()
    offloaded = []

    def synchronize():
        if launched.is_set() and not finish.is_set():
            race.mark("reader_waits_for_kernel", owner="first")
            observed.set()
            assert finish.wait(5)

    stream = SimpleNamespace(synchronize=synchronize)
    cuda = SimpleNamespace(
        is_available=lambda: True,
        is_initialized=lambda: True,
        device=lambda index: nullcontext(),
        current_stream=lambda index: stream,
        memory_allocated=lambda index: 0,
        max_memory_allocated=lambda index: 0,
    )
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=cuda))

    class Model:
        def to(self, target):
            race.mark("offload", owner="second")
            offloaded.append((target, finish.is_set()))
            observed.set()
            return self

    @gpu(model="one", loader=Model, memory=1, model_memory_mb=8)
    def first(model, value):
        race.mark("kernel_launched", owner="first")
        launched.set()
        assert returned.wait(5)
        if fails:
            raise ValueError("after launch")
        return value

    @gpu(model="two", loader=Model, memory=1, model_memory_mb=8)
    def second(model, value):
        return value

    a = first.delay(5)
    try:
        assert launched.wait(5)
        b = second.delay(7)
        if not pending:
            race.mark("kernel_finished")
            finish.set()
        race.mark("handler_exits")
        returned.set()
        assert observed.wait(5)
        if pending:
            assert not offloaded
            assert a.info()["status"] == "running"
            assert b.info()["status"] == "queued"
            race.mark("kernel_finished")
    finally:
        finish.set()
        returned.set()
    if fails:
        with pytest.raises(ValueError, match="after launch"):
            a.get(timeout=5)
    else:
        assert a.get(timeout=5) == 5
    assert b.get(timeout=5) == 7
    assert offloaded == [("cpu", True)]


def test_stream_error_keeps_original_handler_failure(race, local_device, monkeypatch):
    def broken():
        race.mark("stream_cleanup_error")
        raise RuntimeError("stream fault")

    cuda = SimpleNamespace(
        is_available=lambda: True,
        is_initialized=lambda: True,
        device=lambda index: nullcontext(),
        current_stream=lambda index: SimpleNamespace(synchronize=broken),
        memory_allocated=lambda index: 0,
        max_memory_allocated=lambda index: 0,
    )
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=cuda))

    @gpu
    def explode(value):
        race.mark("handler_error")
        raise ValueError("handler fault")

    with pytest.raises(ValueError, match="handler fault") as caught:
        explode.delay(5).get(timeout=5)
    assert any("stream fault" in note for note in caught.value.__notes__)


def _read_final(args, waiting, proceed):
    """The spawned child has decoded the first two items of this dispatch."""
    waiting.set()
    if not proceed.wait(5):
        raise TimeoutError("IPC reader barrier")
    return shared_inputs._read(*args)


@pytest.fixture
async def agent(scheduler_queue, tmp_path, monkeypatch):
    monkeypatch.setattr("gpu_utilizer.workers.gpu_worker.PYNVML_AVAILABLE", False)
    pool = WorkerPool([0], max_workers=1, auto_scaling=False)
    worker = GPUWorker(
        "only",
        [0],
        pool.context_manager,
        handler_modules=["tests.test_scheduler_handlers"],
        runtime_config={
            "local_device": "-1",
            "artifact_root": str(tmp_path),
            "shared_memory_threshold_bytes": 1,
        },
    )
    pool.workers["only"] = worker
    pool.worker_assignments["only"] = [0]
    pool.idle_workers.append("only")
    pool.update_worker_activity("only")
    pool.is_running = True
    scheduler = GPUScheduler(scheduler_queue, pool, auto_scaling=False)
    scheduler.is_running = True
    scheduler._lease_deadline = float("inf")
    try:
        await asyncio.wait_for(worker.start(), 10)
        yield scheduler
    finally:
        await asyncio.wait_for(scheduler.stop(grace=0), 8)
        assert not worker.task_process.is_alive()
        assert not pool.busy_workers and not scheduler._flights


def _batch_request():
    return GPUTask(handler="schedule.quick", model="quick", memory_estimate=1)


@pytest.mark.integration
async def test_spawned_batch_without_interception(race, agent):
    q, pool = agent.queue_manager, agent.worker_pool
    task = _batch_request()
    values = ["left", "middle", "right"]
    plan = Placement("only", 0, 3, 0, 3, 0)
    async with asyncio.timeout(10):
        ids = [await q.submit_task(task, v) for v in values]
        assert await agent._dispatch(task, ids, plan) == ids
        race.mark("dispatched", owner="only")
        await agent.running_jobs[ids[0]].run
        assert [r.result_data for r in await q.get_results(ids)] == values
        assert pool.workers["only"].task_process.meta["shared_memory_inputs"] == 3
        assert not pool.busy_workers and list(pool.idle_workers) == ["only"]
        race.mark("all_results_preserved")


@pytest.mark.integration
@pytest.mark.parametrize("index", [0, 1])
@pytest.mark.parametrize("when", ["decoding", "committed"])
async def test_cancel_during_spawned_batch(race, agent, monkeypatch, index, when):
    """The parent owns every shared segment until the child finishes reading."""
    q, pool = agent.queue_manager, agent.worker_pool
    task = _batch_request()
    values = ["left", "middle", "right"]
    ids = [await q.submit_task(task, v) for v in values]
    plan = Placement("only", 0, 3, 0, 3, 0)
    created, released = [], []
    reduce = shared_inputs._Reference.__reduce__
    unlink = SharedMemory.unlink
    with multiprocessing.get_context("spawn").Manager() as gate:
        waiting, proceed = gate.Event(), gate.Event()

        def intercept(ref):
            created.append(ref.name)
            fn, args = reduce(ref)
            if len(created) == 3:
                return _read_final, (args, waiting, proceed)
            return fn, args

        def count(segment):
            if segment.name in created:
                race.mark("release_input", owner="parent")
                released.append(segment.name)
            return unlink(segment)

        monkeypatch.setattr(shared_inputs._Reference, "__reduce__", intercept)
        monkeypatch.setattr(SharedMemory, "unlink", count)
        async with asyncio.timeout(12):
            try:
                assert await agent._dispatch(task, ids, plan) == ids
                flight = agent.running_jobs[ids[0]]
                assert await asyncio.to_thread(waiting.wait, 5)
                race.mark("reading_last_input", owner="child")
                assert len(set(created)) == 3
                assert set(pool.busy_workers) == {"only"}
                assert not pool.reserve("only", task)
                if when == "decoding":
                    assert await agent.cancel_job(ids[index])
                    race.mark("cancelled_one", owner="scheduler")
                    assert flight.executing and not flight.run.done()
                assert not released
                for name in created:
                    SharedMemory(name=name).close()
            finally:
                proceed.set()
            await flight.run
            race.mark("committed")
            if when == "committed":
                assert not await agent.cancel_job(ids[index])
                race.mark("late_cancel_rejected")
    assert Counter(released) == Counter(created)
    for name in created:
        with pytest.raises(FileNotFoundError):
            SharedMemory(name=name).close()
    results = await q.get_results(ids)
    for i, result in enumerate(results):
        assert result.job_id == ids[i]
        if when == "decoding" and i == index:
            assert result.status == JobStatus.CANCELLED
        else:
            assert result.status == JobStatus.COMPLETED
            assert result.result_data == values[i]
    assert not pool.busy_workers and list(pool.idle_workers) == ["only"]
    assert not agent.running_jobs and not await q.db.hlen(q.running_key)


@pytest.mark.integration
@pytest.mark.parametrize("winner", [0, 1])
async def test_reservation_precedes_claim_and_is_reusable(
    race, agent, monkeypatch, winner
):
    q, pool = agent.queue_manager, agent.worker_pool
    task = _batch_request()
    ids = [await q.submit_task(task, v) for v in ("alpha", "beta")]
    plan = Placement("only", 0, 1, 0, 1, 0)
    reserved, resume = asyncio.Event(), asyncio.Event()
    claim = q.claim_tasks

    async def delayed(*args, **kwargs):
        race.mark("worker_reserved", owner=str(winner))
        reserved.set()
        await resume.wait()
        return await claim(*args, **kwargs)

    async with asyncio.timeout(10):
        with monkeypatch.context() as patch:
            patch.setattr(q, "claim_tasks", delayed)
            first = asyncio.create_task(agent._dispatch(task, [ids[winner]], plan))
            try:
                await reserved.wait()
                assert await agent._dispatch(task, [ids[1 - winner]], plan) == []
                race.mark("contender_denied")
                assert not pool.idle_workers and not await q.db.hlen(q.running_key)
            finally:
                resume.set()
                claimed = await first
            assert claimed == [ids[winner]]
            await agent.running_jobs[ids[winner]].run
        # Control with the real dispatcher and no claim hook.
        assert await agent._dispatch(task, [ids[1 - winner]], plan) == [ids[1 - winner]]
        await agent.running_jobs[ids[1 - winner]].run
        race.mark("contender_completed_without_hook")
        assert [r.result_data for r in await q.get_results(ids)] == ["alpha", "beta"]
        assert not pool.busy_workers and list(pool.idle_workers) == ["only"]


@pytest.mark.parametrize("load_first", [True, False])
def test_status_during_local_load(race, local_device, monkeypatch, load_first):
    """Status may return the earlier snapshot without waiting for a loading reader."""
    monkeypatch.setattr(local, "discover_devices", lambda: [Device()])
    monkeypatch.setenv("MODEL_SHARED_CACHE_MB", "1")
    loading, start, finish, running = [threading.Event() for _ in range(4)]

    @gpu(loader=lambda: 3, model="base", model_memory_mb=1)
    def base(model, value):
        return model + value

    def load():
        race.mark("inside_loader", owner="cache_lock")
        loading.set()
        assert finish.wait(5)
        return 2

    @gpu(loader=load, model="fresh", model_memory_mb=1)
    def fresh(model, value):
        running.set()
        return model + value

    assert base.delay(1).get(timeout=5) == 4
    assert local._runtime
    cache = local._runtime.models[None]
    original_get = cache.get
    original_used = cache.graphs.used
    at_get = threading.Event()

    def before_get(*args, **kwargs):
        at_get.set()
        assert start.wait(5)
        return original_get(*args, **kwargs)

    def during_snapshot(owner=None):
        if owner and owner[0] == "base":
            race.mark("status_copied_entries", owner="admission_lock")
            if not load_first:
                start.set()
                assert loading.wait(5)
                finish.set()
                assert running.wait(5)
        return original_used(owner)

    with ThreadPoolExecutor(1) as threads, monkeypatch.context() as patch:
        patch.setattr(cache, "get", before_get)
        patch.setattr(cache.graphs, "used", during_snapshot)
        job = fresh.delay(6)
        try:
            assert at_get.wait(5)
            if load_first:
                start.set()
                assert loading.wait(5)
            snapshot = threads.submit(gpu.status).result(timeout=4)
            assert [row["name"] for row in snapshot["models"]["cpu"]] == ["base"]
        finally:
            start.set()
            finish.set()
        assert job.get(timeout=5) == 8
    assert {row["name"] for row in gpu.status()["models"]["cpu"]} == {"base", "fresh"}


@pytest.mark.parametrize("restore_first", [True, False])
def test_restore_and_eviction_share_reader_lock(
    race, local_device, monkeypatch, restore_first
):
    cache = local._Models(0)
    inside, contender, reading, release = [threading.Event() for _ in range(4)]
    discard = cache.weights.discard
    key = "variant", "latest", ""

    class Model:
        def to(self, target):
            if target == "cuda:0":
                race.mark("inside_restore", owner="cache_lock")
                inside.set()
                assert contender.wait(5)
            return self

    original = cache.get("variant", Model, memory_mb=8)
    cache.offload("variant")

    def hold_discard(owner):
        if not restore_first:
            race.mark("inside_eviction", owner="cache_lock")
            inside.set()
            assert contender.wait(5)
        return discard(owner)

    def read():
        cache.access.handler = SimpleNamespace(gpu_task_name="reader")
        cache.access.readers = {}
        if not restore_first:
            race.mark("load_requested")
            contender.set()
        try:
            value = cache.get("variant", Model, memory_mb=8)
            race.mark("using_weights", owner="reader")
            reading.set()
            assert release.wait(5)
            return value
        finally:
            cache.release_readers()

    def evict():
        if restore_first:
            race.mark("evict_requested")
            contender.set()
        return cache.evict("variant")

    with ThreadPoolExecutor(2) as threads, monkeypatch.context() as patch:
        patch.setattr(cache.weights, "discard", hold_discard)
        first = threads.submit(read if restore_first else evict)
        assert inside.wait(5)
        second = threads.submit(evict if restore_first else read)
        reader, eviction = (first, second) if restore_first else (second, first)
        try:
            assert reading.wait(5)
            assert eviction.result(timeout=3) is not restore_first
            assert cache.entries[key].readers == 1
            assert not cache.release_model(key)
            assert not cache.evict("variant")
            assert cache.used == 8
        finally:
            release.set()
        assert (reader.result(timeout=5) is original) == restore_first
    assert not cache.entries[key].readers
    assert cache.evict("variant") and not cache.entries


@pytest.mark.parametrize("complete_first", [True, False])
def test_pinned_input_cannot_be_reissued_before_transfer(race, streams, complete_first):
    runtime, torch, _, _, first, *_ = streams
    runtime.execute(("initialize_cuda",))
    pool, timing = runtime.pool, _Timing()
    pool.budget = 4
    ready = threading.Event()
    a = pool.send([torch.Tensor(1)], 0, timing)
    a.ready.query.side_effect = ready.is_set
    slot = pool.slots[0][0]
    race.mark("asynchronous_copy_returned", owner="copy_stream")
    with torch.cuda.stream(first):
        tensor = a.consume()
        first.wait_event.assert_called_once_with(a.ready)
        tensor.record_stream.assert_called_once_with(first)
    if complete_first:
        race.mark("transfer_done")
        ready.set()
    b = pool.send([torch.Tensor(2)], 0, timing)
    race.mark("next_copy")
    assert pool.hits == int(complete_first)
    assert pool.slots[0][0] is slot
    if not complete_first:
        assert pool.slots[0][1] is a.ready
        ready.set()
        race.mark("transfer_done")
        assert pool.send([torch.Tensor(3)], 0, timing).data.values == [3]
        assert pool.hits == 1
    assert a.data.values == [1] and b.data.values == [2]
    assert pool.used == 4


@pytest.mark.parametrize("busy", [0, 1])
def test_lazy_release_waits_for_last_compute_lane(race, streams, busy):
    runtime, torch, _, _, first, second, _ = streams
    assert runtime.execute(("initialize_cuda",))[0] == ("initialized", True)
    task = GPUTask(model="variant", handler="race.pending")
    ctx = handlers.TaskContext(task, "job", "worker", _cache=runtime.models)
    lanes = runtime._lanes([[(ctx, 0)], [(ctx, 1)]], 2)
    assert lanes == [first, second]
    waiting, done = threading.Event(), threading.Event()
    key = "variant", "latest", ""
    value = runtime.models.get("variant", object, memory_mb=8)

    @handlers.gpu_task(
        "race.pending",
        max_batch_size=2,
        microbatch_size=1,
        cuda_streams=2,
        transfer=True,
        prepare=lambda ctx, x: torch.Tensor(x),
    )
    def launch(ctx, batch):
        assert ctx.model() is value
        assert torch.cuda.current_stream() is lanes[busy]
        return batch.values

    timing = _Timing()
    inputs = runtime.pool.send([torch.Tensor(5)], 0, timing)
    _, result, end = runtime._compute(launch, [(ctx, 5)], inputs, timing, lanes, busy)
    assert result == [5]
    end.query.side_effect = done.is_set
    assert not end.query()

    def wait_on_stream():
        race.mark("waiting_for_last_stream", owner=str(busy))
        waiting.set()
        assert done.wait(5)

    (first, second)[busy].synchronize.side_effect = wait_on_stream
    race.mark("handler_returned", owner=str(busy))
    with ThreadPoolExecutor(1) as threads:
        releasing = threads.submit(runtime.models.release_model, key)
        try:
            assert waiting.wait(5)
            assert not releasing.done()
            assert runtime.models.entries[key].value is value
            assert runtime.models.used == 8
        finally:
            race.mark("kernel_finished")
            done.set()
        assert releasing.result(timeout=5) == 8
    assert not runtime.models.entries and not runtime.models.used
    assert end.query()
    torch.cuda.synchronize.assert_not_called()
    assert runtime.models.release_model(key) == 0
