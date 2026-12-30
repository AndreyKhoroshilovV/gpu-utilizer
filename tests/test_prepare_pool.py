"""Input ordering, resource bounds and recovery in the worker's CPU pipeline."""

from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path
from threading import Barrier, Event, current_thread
from types import SimpleNamespace
from typing import Any

import pytest

from gpu_utilizer import handlers
from gpu_utilizer.handlers import TaskContext, gpu_task
from gpu_utilizer.models.task import GPUTask
from gpu_utilizer.workers import runtime as runtime_module
from gpu_utilizer.workers.runtime import Runtime, _Timing


@pytest.fixture
def worker(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Runtime]:
    monkeypatch.setattr(handlers, "_REGISTRY", {})
    monkeypatch.setattr(handlers, "_OPTIONS", {})
    monkeypatch.setattr(handlers, "_MIDDLEWARE", [])
    runtime = Runtime(
        "prepare-worker",
        [0],
        None,
        {"artifact_root": str(tmp_path), "model_warmup": {}, "profile_batches": True},
    )
    try:
        yield runtime
    finally:
        runtime.shutdown()


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("prepare_workers", 0),
        ("prepare_workers", 17),
        ("prepare_workers", True),
        ("decode_workers", 0),
        ("decode_workers", 17),
        ("decode_workers", True),
        ("ready_queue_size", 0),
        ("ready_queue_size", 6),
        ("max_preparing_batches", False),
        ("max_preparing_batches", 6),
        ("prefetch", -1),
        ("prefetch", 5),
        ("prefetch", 1.5),
    ],
)
def test_invalid_preparation_settings(name: str, value: Any) -> None:
    with pytest.raises(ValueError, match=name):
        gpu_task(**{name: value})


def _request(name: str, count: int) -> tuple:
    task = GPUTask(model="scale", handler=name).model_dump()
    return "run", name, [(str(i), task, i) for i in range(count)]


def test_split_decode_prepare_uses_independent_pools_and_ordered_slots(
    worker: Runtime,
) -> None:
    both = Barrier(2, timeout=5)
    decoded, prepared = set(), set()

    async def decode(ctx, data):
        decoded.add(current_thread())
        ctx.task.tags["decoded"] = str(data[0])
        if data[0] < 2:
            both.wait()
        return data[0] + 1

    def prepare(ctx, value):
        prepared.add(current_thread())
        assert int(ctx.task.tags["decoded"]) == value - 1
        return 2 * value

    @gpu_task(
        "split",
        batch_size=8,
        microbatch_size=1,
        decode=decode,
        decode_workers=2,
        prepare=prepare,
        prepare_workers=1,
        max_preparing_batches=2,
        ready_queue_size=1,
        prefetch=4,
    )
    def handler(ctx, xs):
        assert ctx.model_cache is worker.models
        return xs

    request = _request("split", 8)
    for i, (job, raw, _) in enumerate(request[2]):
        url = worker.artifacts.put(bytes([i]))
        request[2][i] = (job, dict(raw, input_url=url), None)
    reply, meta = worker.execute(request)
    assert reply == ("batch", [("ok", 2 * (i + 1)) for i in range(8)])
    assert len(decoded) == 2 and len(prepared) == 1 and not decoded & prepared
    assert meta["peak_preparing_batches"] == 2
    assert meta["peak_ready_slots"] == 1
    assert 0 < meta["cpu_decode_seconds"] <= meta["cpu_prepare_seconds"]
    worker.shutdown()
    assert all(not thread.is_alive() for thread in decoded | prepared)


@pytest.mark.parametrize("stage", ["decode", "prepare", "compute"])
def test_bounded_pipeline_unblocks_waiters_on_error(
    worker: Runtime, stage: str
) -> None:
    fail = True

    def check(name, value):
        if fail and value == 0 and name == stage:
            raise RuntimeError(stage)
        return value

    @gpu_task(
        "drain",
        batch_size=10,
        microbatch_size=1,
        prefetch=4,
        max_preparing_batches=3,
        ready_queue_size=1,
        decode_workers=2,
        decode=lambda ctx, x: check("decode", x),
        prepare=lambda ctx, x: check("prepare", x),
    )
    def handler(ctx, xs):
        return [check("compute", x) for x in xs]

    request = _request("drain", 10)
    assert worker.execute(request)[0][:2] == ("error", "RuntimeError: " + stage)
    fail = False
    assert worker.execute(request)[0] == ("batch", [("ok", i) for i in range(10)])


def test_decode_guards_model_access_and_preserves_before_middleware(worker: Runtime):
    seen = []

    def decode(ctx, value):
        seen.append(("decode", value))
        if value == 1:
            ctx.model(loader=object)
        return value

    @gpu_task(
        "guarded",
        batch_size=2,
        decode=decode,
        decode_workers=2,
        prepare_workers=2,
        before=lambda ctx, x: seen.append(("before", x)),
        prepare=lambda ctx, x: seen.append(("prepare", x)),
    )
    def handler(ctx, xs):
        return xs

    assert "CPU-only" in worker.execute(_request("guarded", 2))[0][1]
    assert seen == [
        ("before", 0),
        ("decode", 0),
        ("prepare", 0),
        ("before", 1),
        ("decode", 1),
    ]


def test_decode_only_reserves_ready_capacity_before_allocating(worker: Runtime):
    observed = [Event() for _ in range(8)]

    def decode(ctx, value):
        observed[value].set()
        return value

    @gpu_task(
        "decoded",
        batch_size=8,
        microbatch_size=1,
        prefetch=4,
        decode=decode,
        decode_workers=3,
        max_preparing_batches=4,
        ready_queue_size=1,
    )
    def handler(ctx, xs):
        i = xs[0]
        if i + 1 < len(observed):
            assert observed[i + 1].wait(5)
        assert not any(e.is_set() for e in observed[i + 2 :])
        return xs

    reply, meta = worker.execute(_request("decoded", 8))
    assert reply == ("batch", [("ok", i) for i in range(8)])
    assert meta["peak_ready_slots"] == 1


@pytest.mark.parametrize("stage", ["decode", "prepare"])
def test_compute_failure_cancels_waiting_leaf_tasks(
    worker: Runtime, monkeypatch, stage
):
    started, release = Event(), Event()
    calls = []
    close = runtime_module._InputBuffer.close

    def signal_after_close(buffer):
        close(buffer)
        release.set()

    monkeypatch.setattr(runtime_module._InputBuffer, "close", signal_after_close)

    def callback(_ctx, value):
        calls.append(value)
        if value == 4:
            started.set()
            assert release.wait(5)
        return value

    @gpu_task(
        "cancel.leaves",
        batch_size=8,
        microbatch_size=4,
        max_preparing_batches=1,
        prefetch=1,
        ready_queue_size=1,
        decode=callback if stage == "decode" else None,
        prepare=callback if stage == "prepare" else None,
    )
    def fail(_ctx, _items):
        assert started.wait(5)
        raise RuntimeError("compute failed")

    reply, _ = worker.execute(_request("cancel.leaves", 8))
    assert reply[:2] == ("error", "RuntimeError: compute failed")
    assert calls == list(range(5))


@pytest.mark.parametrize("field", ["user_id", "team_id", "project_id"])
def test_child_rechecks_live_batch_policy_before_reading(
    worker: Runtime, field: str
) -> None:
    seen = []

    def install(shared: bool) -> None:
        @gpu_task(
            "ownership",
            batch_size=2,
            microbatch_size=1,
            replace=True,
            batch_across_users=shared,
            prepare_workers=2,
            prepare=lambda _ctx, x: seen.append(x),
        )
        def ownership(_ctx: TaskContext, xs: list[Any]) -> list[Any]:
            return xs

    install(True)
    request = _request("ownership", 2)
    request[2][1] = ("1", {**request[2][1][1], field: "another"}, 1)
    denied = ("error", "ValueError: Incompatible batch ownership")
    reply, _ = worker.execute(request)
    if field == "user_id":
        assert reply[0] == "batch" and sorted(seen) == [0, 1]
        seen.clear()
        install(False)
        reply, _ = worker.execute(request)
    assert reply[:2] == denied
    assert seen == []


def test_parallel_artifact_reads_keep_context_and_order(
    worker: Runtime, monkeypatch: pytest.MonkeyPatch
) -> None:
    # All three reads must begin before any can return. Only the third input
    # can complete its CPU hook first.
    get = worker.artifacts.get
    reading = Barrier(3, timeout=5)
    third_ready = Event()
    progress: list[tuple[str, float]] = []
    worker.progress_callback = lambda job, value: progress.append((job, value))
    finished: list[int] = []
    handlers.register_middleware(after=lambda _ctx, x: finished.append(x))

    def read(url: str) -> bytes:
        reading.wait()
        return get(url)

    monkeypatch.setattr(worker.artifacts, "get", read)

    async def prepare(ctx: TaskContext, data: bytes) -> int:
        index = data[0]
        if index != 2:
            assert third_ready.wait(5)
        ctx.task.tags["read"] = str(index)
        ctx.progress(0.5)
        if index == 2:
            third_ready.set()
        return index

    @gpu_task("inputs", batch_size=3, prepare_workers=3, prepare=prepare)
    def inputs(ctx: TaskContext, values: list[int]) -> list[int]:
        assert [c.task.tags["read"] for c in ctx.batch] == ["0", "1", "2"]
        assert all(c.model_cache is worker.models for c in ctx.batch)
        scale = ctx.model(loader=lambda: 2)
        return [v * scale for v in values]

    request = _request("inputs", 3)
    for i in range(3):
        url = worker.artifacts.put(bytes([i]))
        request[2][i] = (str(i), dict(request[2][i][1], input_url=url), None)
    reply, meta = worker.execute(request)
    assert reply == ("batch", [("ok", 0), ("ok", 2), ("ok", 4)])
    assert meta["model_loads"] == 1
    assert progress[0] == ("2", 0.5)
    assert sorted(progress) == [(str(i), 0.5) for i in range(3)]
    assert finished == [0, 2, 4]


@pytest.mark.parametrize("workers, depth", [(2, 0), (2, 1), (1, 2), (3, 4)])
def test_read_ahead_stops_at_microbatch_limit(
    worker: Runtime, workers: int, depth: int
) -> None:
    started = [Event() for _ in range(12)]

    def prepare(_ctx: TaskContext, x: int) -> int:
        started[x].set()
        return x

    @gpu_task(
        "window",
        batch_size=12,
        microbatch_size=2,
        prepare_workers=workers,
        prefetch=depth,
        prepare=prepare,
    )
    def window(_ctx: TaskContext, xs: list[int]) -> list[int]:
        limit = min(len(started), xs[0] + 2 * (depth + 1))
        assert all(event.wait(5) for event in started[:limit])
        assert not any(event.is_set() for event in started[limit:])
        return xs

    reply, _ = worker.execute(_request("window", 12))
    assert reply == ("batch", [("ok", i) for i in range(12)])


def test_middleware_keeps_order_and_default_uses_no_reader_pool(
    worker: Runtime,
) -> None:
    calls = []

    @gpu_task("default", prepare=lambda ctx, x: ctx.model(loader=lambda: 4) + x)
    def single(_ctx: TaskContext, x: int) -> int:
        return x

    assert worker.execute(_request("default", 1))[0] == ("batch", [("ok", 4)])
    assert worker._readers is None
    handlers.register_middleware(before=lambda _ctx, x: calls.append(("start", x)))

    def prepare(_ctx: TaskContext, x: int) -> int:
        calls.append(("prepare", x))
        return x

    @gpu_task(
        "ordered",
        batch_size=4,
        microbatch_size=2,
        prepare_workers=4,
        prefetch=3,
        before=lambda _ctx, x: calls.append(("before", x)),
        prepare=prepare,
    )
    def ordered(_ctx: TaskContext, xs: list[int]) -> list[int]:
        return xs

    reply, _ = worker.execute(_request("ordered", 4))
    assert reply == ("batch", [("ok", i) for i in range(4)])
    assert calls == [
        (stage, i) for i in range(4) for stage in ("start", "before", "prepare")
    ]
    assert worker._readers is None


def test_parallel_prepare_cannot_touch_models(worker: Runtime) -> None:
    @gpu_task(
        "unsafe",
        prepare_workers=2,
        prepare=lambda ctx, _x: ctx.models.get(loader=object),
    )
    def unsafe(_ctx: TaskContext, x: Any) -> Any:
        return x

    reply, meta = worker.execute(_request("unsafe", 1))
    assert reply[0] == "error" and "CPU-only" in reply[1]
    assert meta["model_loads"] == 0


@pytest.mark.parametrize("failure", ["prepare", "compute", "finalize"])
def test_failure_drains_callbacks_and_allows_reuse(
    worker: Runtime, failure: str
) -> None:
    second_started, release, completed = Event(), Event(), Event()
    contexts = []
    fail = True

    def check(stage: str, index: int) -> None:
        if fail and index == 0 and stage == failure:
            assert second_started.wait(5)
            release.set()
            raise RuntimeError(f"failure in {stage}")

    def prepare(ctx: TaskContext, x: int) -> int:
        contexts.append(ctx)
        if x == 1 and fail:
            second_started.set()
            assert release.wait(5)
            completed.set()
        check("prepare", x)
        return x

    def finalize(_ctx: TaskContext, x: int) -> int:
        check("finalize", x)
        return x

    @gpu_task(
        "retry",
        batch_size=8,
        microbatch_size=1,
        prepare_workers=2,
        prefetch=2,
        prepare=prepare,
        finalize=finalize,
    )
    def retry(_ctx: TaskContext, xs: list[int]) -> list[int]:
        check("compute", xs[0])
        return xs

    request = _request("retry", 8)
    reply, _ = worker.execute(request)
    assert reply[:2] == ("error", f"RuntimeError: failure in {failure}")
    assert completed.is_set()
    assert all(not c.batch and c.model_cache is worker.models for c in contexts)
    readers = worker._readers
    fail = False
    assert worker.execute(request)[0] == ("batch", [("ok", i) for i in range(8)])
    assert worker._readers is readers


def test_reader_threads_join_on_resize_and_shutdown(worker: Runtime) -> None:
    readers = set()

    def prepare(_ctx: TaskContext, x: int) -> int:
        readers.add(current_thread())
        return x

    for n in (2, 3):
        previous = readers.copy()
        readers.clear()
        gpu_task("resize", replace=True, prepare_workers=n, prepare=prepare)(
            lambda _ctx, x: x
        )
        assert worker.execute(_request("resize", 1))[0] == ("batch", [("ok", 0)])
        assert all(not thread.is_alive() for thread in previous)
        assert len(readers) == 1 and all(thread.is_alive() for thread in readers)
    worker.shutdown()
    assert all(not thread.is_alive() for thread in readers)


def test_auto_readers_reuse_two_sizes_then_join_evicted_and_idle_threads(
    worker: Runtime,
):
    worker._adaptive = True
    calls = []

    def prepare(_ctx: TaskContext, x: int) -> int:
        calls.append(current_thread())
        return x

    @gpu_task(
        "auto-resize",
        prepare_workers="auto",
        prepare=prepare,
        prefetch="auto",
        max_preparing_batches="auto",
        max_batch_size=4,
        microbatch_size=2,
    )
    def auto_resize(_ctx, xs):
        return xs

    def run(width):
        controls = dict(
            prepare_workers=width, prefetch=int(width != 2), max_preparing_batches=2
        )
        request = (*_request("auto-resize", 4), controls)
        assert worker.execute(request)[0] == ("batch", [("ok", i) for i in range(4)])
        return worker._readers

    small = run(2)
    large = run(4)
    assert small is not large and run(2) is small
    assert run(4) is large
    retired = calls[0]
    assert retired.is_alive()
    run(3)
    assert not retired.is_alive()
    assert len(worker._spares) <= 2
    worker.shutdown()
    assert all(not thread.is_alive() for thread in calls)


def test_cpu_timing_counts_overlapping_work_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = SimpleNamespace(perf_counter=lambda: now)
    monkeypatch.setattr("gpu_utilizer.workers.runtime.time", clock)
    timing = _Timing()
    now = 1
    with timing.preparing():
        now = 2
        with timing.preparing():
            now = 4
        now = 5
    now = 7
    with timing.preparing():
        now = 10
    assert timing.prepare == 7


@pytest.mark.gpu
@pytest.mark.skipif(
    os.getenv("GPU_UTILIZER_TEST_CUDA") != "1", reason="opt-in CUDA test"
)
@pytest.mark.parametrize("split", [False, True])
def test_cpu_read_ahead_feeds_cuda_lanes_and_drains_failed_transfer(
    worker: Runtime,
    split: bool,
) -> None:
    torch = pytest.importorskip("torch")
    assert torch.cuda.is_available()
    fail = True

    controls: dict[str, Any] = {}
    if split:
        controls.update(
            decode=lambda _ctx, x: x + 1,
            decode_workers=2,
            ready_queue_size=1,
            max_preparing_batches=2,
        )

    @gpu_task(
        "staged",
        batch_size=8,
        microbatch_size=2,
        prepare_workers=3,
        prefetch=2,
        transfer=True,
        cuda_streams=2,
        prepare=lambda _ctx, x: torch.full((8,), float(x)),
        finalize=lambda _ctx, y: float(y.item()),
        **controls,
    )
    def staged(ctx: TaskContext, xs: Any) -> list[Any]:
        assert ctx.parallel_inference and xs.is_cuda
        if fail:
            raise ValueError("rejected")
        return list(xs.sum(dim=1).unbind())

    request = _request("staged", 7)
    assert worker.execute(request)[0][:2] == ("error", "ValueError: rejected")
    assert worker.pool.stream.query()
    fail = False
    reply, meta = worker.execute(request)
    assert reply == ("batch", [("ok", (i + int(split)) * 8) for i in range(7)])
    if split:
        assert 0 < meta["cpu_decode_seconds"] <= meta["cpu_prepare_seconds"]
        assert meta["peak_ready_slots"] == 1 and meta["peak_preparing_batches"] <= 2
    assert meta["cuda_stream_batches"] == 1
    assert 0 < meta["cpu_staging_seconds"] <= meta["cpu_prepare_seconds"]
