"""Local queue, artifact integrity and typed handler boundaries."""

import os
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import cast
from unittest.mock import Mock
from uuid import uuid4

import pytest

from gpu_utilizer import GPUTask, acceleration, gpu_task, handlers, local
from gpu_utilizer.artifacts import ArtifactStore
from gpu_utilizer.input_shapes import signature
from gpu_utilizer.models.task import JobSubmissionRequest
from gpu_utilizer.utils.devices import mig_handles


@pytest.mark.parametrize(
    "kwargs",
    [
        {"batch_size": True},
        {"batch_size": 2, "microbatch_size": 3},
        {"memory": 1, "memory_mb": 1},
        {"resumable": True, "max_batch_size": 2},
        {"max_batch_size": True},
        {"max_batch_size": 1.5},
        {"max_batch_size": 4, "microbatch_size": 1.5},
        {"microbatch_size": True},
        {
            "microbatch_size": "2",
            "max_batch_size": 4,
            "cuda_streams": 2,
            "transfer": True,
        },
    ],
)
def test_invalid_handler_sizes_fail_at_registration(kwargs):
    with pytest.raises(ValueError):
        gpu_task(**kwargs)


def test_cooperative_checkpoint_preserves_last_good_state():
    with pytest.raises(ValueError, match="hook"):
        handlers.register_middleware()
    ctx = handlers.TaskContext(GPUTask(model="job"), "job", "worker")
    with pytest.raises(ValueError, match="checkpoint"):
        ctx.yield_task()
    ctx.checkpoint(0.5, step=5)
    with pytest.raises(ValueError, match="progress"):
        ctx.checkpoint(1.5, step=15)
    assert ctx.yield_task() == handlers.Checkpoint({"step": 5}, 0.5)


def test_submission_override_does_not_mutate_shared_template():
    with pytest.raises(ValueError, match="Unknown priority"):
        GPUTask(model="job", priority="invalid")
    t = GPUTask(model="job", scheduled_at=datetime(2030, 1, 1))
    assert t.scheduled_at == datetime(2030, 1, 1, tzinfo=timezone.utc)
    url = "https://example.org/hook"
    assert (
        JobSubmissionRequest(task=t, callback_url=url).resolved_task().callback_url
        == url
    )
    assert t.callback_url is None


def test_image_modes_and_dimensions_split_compatible_inputs():
    class Image:
        __module__ = "PIL.Image"

        def __init__(self, size, mode):
            self.size = size
            self.mode = mode

    rgb = signature([Image((8, 8), "RGB"), "tag"])
    assert rgb == signature([Image((8, 8), "RGB"), "other"])
    assert rgb != signature([Image((8, 8), "L"), "tag"])
    assert rgb != signature([Image((4, 4), "RGB"), "tag"])


def test_unpicklable_child_exception_preserves_group_structure():
    class CustomFailure(Exception):
        def __copy__(self):
            raise TypeError("no clone")

    failure = ExceptionGroup("batch", [CustomFailure("oom"), StopIteration()])
    sanitized = local._job_error(failure)
    assert isinstance(sanitized, ExceptionGroup)
    assert str(sanitized.exceptions[0]) == "CustomFailure: oom"
    assert all(isinstance(exc, RuntimeError) for exc in sanitized.exceptions)


def test_exception_copy_cannot_share_tracebacks_between_readers():
    class SingletonError(Exception):
        def __copy__(self):
            return self

    original = SingletonError("no clone")
    copy = local._job_error(original)
    assert isinstance(copy, RuntimeError)
    assert str(copy) == "SingletonError: no clone"


def test_status_defers_refresh_while_loader_holds_cache_lock():
    models = local._Models(None)
    models.weights.shared_mb = 1
    with ThreadPoolExecutor(max_workers=1) as executor:
        with models.lock:
            executor.submit(models.snapshot).result(timeout=2)
            assert models._next_shared_refresh == 0
        executor.submit(models.snapshot).result(timeout=2)
        assert models._next_shared_refresh > 0
        # A subsequent loader on a different thread can still enter the cache.
        assert models.lock.acquire(timeout=2)
        models.lock.release()


def test_local_backpressure_is_atomic_and_respects_inflight(monkeypatch):
    runtime = local._Runtime()
    t = GPUTask(model="test", handler="example", max_inflight_jobs=1)
    req = local._Request(
        cast(handlers.RegisteredHandler, SimpleNamespace(gpu_task_name="example")),
        t,
        1,
        local.LocalJob(),
        0,
        {},
    )
    monkeypatch.setattr(local, "discover_devices", lambda: [SimpleNamespace(index=0)])
    runtime.inflight["example"] = 1
    assert runtime._place(req) is None
    runtime.inflight.clear()
    runtime.load[0] = 4
    assert runtime._place(req) is None
    monkeypatch.setattr(local, "_LIMIT", 1)
    with pytest.raises(RuntimeError, match="capacity"):
        runtime.put([req, req])
    assert not runtime.queued and not runtime.queues
    runtime.closing = True
    with pytest.raises(RuntimeError, match="stopping"):
        runtime.put([req])
    assert not runtime.threads


@pytest.mark.parametrize("when", ["after_prune", "during_placement"])
def test_pending_cancellations_at_shutdown_never_start_work(monkeypatch, when):
    runtime = local._Runtime()
    t = GPUTask(model="test", handler="example")
    req = local._Request(
        cast(handlers.RegisteredHandler, SimpleNamespace(gpu_task_name="example")),
        t,
        1,
        local.LocalJob(),
        0,
        {},
    )
    runtime.queues[req.key()] = deque([req])
    runtime.queued = 1
    runtime.closing = True

    def cancel_during_placement(request):
        assert request.job.cancel()
        return SimpleNamespace(index=0), SimpleNamespace(), 1, 0

    if when == "after_prune":
        prune = runtime.prune_cancelled

        def cancel_after_prune():
            prune()
            assert req.job.cancel()

        monkeypatch.setattr(runtime, "prune_cancelled", cancel_after_prune)
        monkeypatch.setattr(runtime, "_place", lambda _: pytest.fail("cancelled head"))
    else:
        monkeypatch.setattr(runtime, "_place", cancel_during_placement)
    with runtime.cv:
        assert runtime._claim() is None
    assert runtime.queued == 0 and not runtime.queues and not runtime.running


def test_after_fork_discards_inherited_workers_and_lock(monkeypatch):
    old = local._lock
    monkeypatch.setattr(local, "_runtime", local._Runtime())
    monkeypatch.setattr(local, "_lock", old)
    local._after_fork()
    assert local._runtime is None and local._lock is not old


async def test_corrupt_blob_stream_and_republish_fail_closed(tmp_path, monkeypatch):
    store = ArtifactStore(tmp_path / "blobs")
    assert store.prune(float("inf"), set()) == 0
    url = store.put(b"valid")
    path = store._path(url)
    path.write_bytes(b"bad")
    with pytest.raises(OSError, match="content"):
        _ = [chunk async for chunk in store.stream(url, 2)]
    with monkeypatch.context() as scoped:
        scoped.setattr(os, "replace", Mock(side_effect=PermissionError))
        with pytest.raises(PermissionError):
            store.put(b"valid")
    assert store.put(b"valid") == url
    with monkeypatch.context() as scoped:
        scoped.setattr(os.path, "samestat", lambda *_: False)
        assert not store._reuse(path)
    with monkeypatch.context() as scoped:
        scoped.setattr(Path, "unlink", Mock(side_effect=PermissionError))
        assert store.prune(float("inf"), set()) == 0
    assert store.get(url) == b"valid"


@pytest.mark.parametrize("size", [0, -1])
async def test_stream_requires_positive_read_bound(tmp_path, size):
    store = ArtifactStore(tmp_path)
    url = store.put(b"payload")
    with pytest.raises(ValueError, match="chunk_size"):
        await anext(store.stream(url, size))


@pytest.mark.parametrize("error", ["parent", "different", "invalid"])
def test_mig_handle_must_match_requested_instance(error):
    uid = "MIG-" + str(uuid4())
    parent = "GPU-" + str(uuid4())
    other = "MIG-" + str(uuid4())
    nvml = SimpleNamespace(
        nvmlDeviceGetHandleByUUID=lambda _: 1,
        nvmlDeviceIsMigDeviceHandle=lambda _: error != "parent",
        nvmlDeviceGetUUID=lambda h: (
            parent if h == 2 else (other if error == "different" else uid)
        ),
        nvmlDeviceGetDeviceHandleFromMigDeviceHandle=lambda _: 2,
        nvmlDeviceGetGpuInstanceId=lambda _: 0xFFFFFFFF,
    )
    with pytest.raises(RuntimeError):
        mig_handles(nvml, uid)


def test_broken_optional_jit_reports_diagnostic(monkeypatch):
    monkeypatch.setattr(acceleration, "configure_cinderx", lambda: ("auto", None))
    monkeypatch.setattr(
        acceleration, "sys", SimpleNamespace(modules={"cinderx.jit": SimpleNamespace()})
    )
    status = acceleration.cinderx_status()
    assert not status["enabled"]
    assert isinstance(status["error"], str) and "AttributeError" in status["error"]
