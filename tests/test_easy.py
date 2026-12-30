"""Ordinary functions, in-process dispatch and authenticated SDK submissions."""

import asyncio
import inspect
import sys
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import fakeredis
import grpc
import pytest

from gpu_utilizer import (
    GPUUtilizer,
    Job,
    JobGroup,
    JobResult,
    JobStatus,
    gpu,
    handlers,
    local,
)
from gpu_utilizer.api.server import create_app
from gpu_utilizer.config import Settings
from gpu_utilizer.core import queue_manager
from gpu_utilizer.workers.runtime import Runtime


@pytest.fixture(autouse=True)
def isolate_handlers(monkeypatch):
    """Keep decorator registrations and client selection local to each test."""
    monkeypatch.delenv("GPU_UTIL_URL", raising=False)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "-1")
    monkeypatch.setattr(handlers, "_REGISTRY", handlers._REGISTRY.copy())
    monkeypatch.setattr(handlers, "_OPTIONS", handlers._OPTIONS.copy())
    monkeypatch.setattr(gpu, "_client", None)
    yield
    gpu.disconnect()
    gpu.shutdown()


def test_batch_sharing_is_registration_only():
    @gpu(name="easy.shared", batch_size=8, batch_across_users=True)
    def identity(values):
        return values

    assert handlers.options_for("easy.shared")["batch_isolation"] == "project"
    assert "batch_isolation" not in identity._submission.defaults
    assert "batch_across_users" not in identity._submission.defaults
    bad_values: list[Any] = ["true", "false", 1, None]
    for invalid in bad_values:
        with pytest.raises(ValueError, match="batch_across_users"):
            handlers.gpu_task(batch_across_users=invalid)


def test_batch_and_job_limits_are_independent():
    @gpu(
        name="easy.limited",
        batch_size=16,
        max_concurrent_batches=2,
        max_inflight_jobs=20,
        batch_isolation="team",
    )
    def limited(values):
        return values

    cfg = handlers.options_for("easy.limited")
    assert cfg["max_concurrent_batches"] == 2
    assert cfg["max_inflight_jobs"] == 20
    assert not cfg["concurrency_auto"]
    assert cfg["batch_isolation"] == "team"
    task = limited._submission.build_task({})
    assert task.max_concurrent_batches == 2 and task.inflight_limit == 20
    assert limited._submission.build_task({"concurrency_limit": 3}).inflight_limit == 3
    with pytest.raises(TypeError, match="batch_isolation"):
        limited._submission.build_task({"batch_isolation": "shared"})

    @handlers.gpu_task("easy.job_cap", max_concurrency=3, concurrency=2)
    def job_cap(ctx, value):
        return value

    assert handlers.options_for("easy.job_cap")["max_inflight_jobs"] == 3
    assert job_cap._submission.build_task({}).inflight_limit == 3


@pytest.mark.parametrize(
    "kwargs",
    [
        {"concurrency": 2, "max_concurrent_batches": 1},
        {"max_inflight_jobs": 4, "max_concurrency": 2},
        {"max_concurrent_batches": False},
        {"max_concurrent_batches": 0},
        {"max_inflight_jobs": 0},
        {"max_inflight_jobs": 1.5},
        {"max_concurrent_batches": 2**32},
        {"max_inflight_jobs": 2**32},
        {"batch_isolation": "invalid"},
        {"batch_isolation": "team", "batch_across_users": True},
    ],
)
def test_invalid_limit_combinations(kwargs):
    with pytest.raises(ValueError):
        handlers.gpu_task(**kwargs)


async def test_plain_calls_and_local_submission(monkeypatch):
    submit = Mock(wraps=local.submit)
    monkeypatch.setattr(local, "submit", submit)

    @gpu
    def square(value: int) -> int:
        """Return a square."""
        return value**2

    assert square(value=4) == 16
    assert square.__doc__ == "Return a square."
    assert list(inspect.signature(square).parameters) == ["value"]
    submit.assert_not_called()
    name = square.gpu_task_name
    assert not handlers.get_handler(name).gpu_batched
    options = handlers.handler_options()[name]
    assert options["concurrency_auto"] and options["memory_auto"]
    assert square.delay(5, priority="batch").get(timeout=3) == 25
    submit.assert_called_with(name, [5], {"priority": "batch"}, group=False)
    job = await square.adelay(8)
    assert await job.aget(timeout=3) == 64
    submit.assert_called_with(name, [8], {}, group=False)
    values = iter([1, 2, 3])
    group = square.map(values, group_id="sample")
    assert group.group_id == "sample" and await group.aget(timeout=3) == [1, 4, 9]
    submit.assert_called_with(name, values, {"group_id": "sample"}, group=True)
    assert gpu.device() is None
    assert gpu.status()["completed"] == 5
    gpu.shutdown()
    assert not gpu.status()["running"]


async def test_local_batches_reuse_model_until_shutdown():
    devices = []

    def load():
        devices.append(gpu.device())
        return 2

    @gpu(loader=load, batch_size=16, memory="2GB", concurrency=1)
    async def times(model, values):
        assert gpu.device() == "cpu"
        return [model * v for v in values]

    assert not devices
    assert times.map(range(4)).get(timeout=3) == [0, 2, 4, 6]
    assert await (await times.adelay(8)).aget(timeout=3) == 16
    assert devices == ["cpu"]
    gpu.shutdown()
    assert times.delay(5).get(timeout=3) == 10
    assert devices == ["cpu", "cpu"]


@pytest.mark.parametrize(
    ("memory", "expected"), [("2GB", 2048), ("1.5 GiB", 1536), ("2.1mb", 3), (16, 16)]
)
def test_resource_limits_reach_both_sdk_and_worker(memory, expected):
    @gpu(name="easy.predict", batch_size=16, memory=memory, concurrency=2)
    def predict(values):
        return [v * 2 for v in values]

    assert predict([3, 5]) == [6, 10]
    with GPUUtilizer() as client:
        submission = predict.using(client)
        task = submission.build_task({})
        assert submission.client is client
    options = handlers.handler_options()["easy.predict"]
    assert task.handler == "easy.predict"
    assert task.max_batch_size == options["max_batch_size"] == 16
    assert task.max_concurrent_batches == options["max_concurrent_batches"] == 2
    assert task.inflight_limit is None
    assert task.memory_estimate == options["memory_mb"] == expected


def test_lazy_loader_respects_model_variants_and_reuses_weights():
    load = Mock(side_effect=[2, 3])

    @gpu(
        loader=load,
        model="weights",
        batch_size="auto",
        memory="auto",
        concurrency="auto",
        model_memory_mb=8,
    )
    def apply(model, values):
        return [model * v for v in values]

    assert apply(4, [1]) == [4]
    load.assert_not_called()
    name = apply.gpu_task_name
    options = handlers.handler_options()[name]
    assert (
        options["concurrency_auto"] and options["batch_auto"] and options["memory_auto"]
    )
    runtime = Runtime("worker", [0], None, {"model_warmup": {}, "model_cache_mb": 16})
    try:
        with GPUUtilizer() as client:
            submission = apply.using(client)
            for version, expected in [("v1", 2), ("v1", 2), ("v2", 3)]:
                task = submission.build_task({"version": version})
                inputs = [(str(i), task.model_dump(), i) for i in (1, 2)]
                reply, _ = runtime.execute(("run", name, inputs))
                assert reply == ("batch", [("ok", expected), ("ok", expected * 2)])
        assert runtime.models.used == 16
        assert load.call_count == 2
    finally:
        runtime.cpu.shutdown()


def test_worker_imports_module_and_explicit_singleton_batch(tmp_path, monkeypatch):
    """Use the same module import and worker runtime as HANDLER_MODULES."""
    module = "easy_test_module"
    script = tmp_path / f"{module}.py"
    script.write_text(
        "from gpu_utilizer import gpu\n"
        "@gpu(batch_size=1)\n"
        "async def double(values):\n"
        "    return [v * 2 for v in values]\n",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    runtime = Runtime("worker", [0], None, {"model_warmup": {}})
    try:
        handlers.load_handler_modules([module], include_builtin=False)
        name = f"{module}.double"
        handler = handlers.get_handler(name)
        assert handlers.is_async_handler(handler)
        reply, _ = runtime.execute(
            ("run", name, [("j", {"model": "demo", "handler": name}, 7)])
        )
        assert reply == ("batch", [("ok", 14)])
    finally:
        runtime.cpu.shutdown()
        sys.modules.pop(module, None)


@pytest.mark.parametrize("module", ["__main__", "__mp_main__"])
def test_script_and_imported_worker_use_the_same_name(module):
    namespace: dict[str, Any] = {
        "__name__": module,
        "__file__": "my_jobs.py",
        "gpu": gpu,
    }
    exec("@gpu\ndef task(value): return value", namespace)
    assert namespace["task"].gpu_task_name == "my_jobs.task"
    namespace["__spec__"] = SimpleNamespace(name="package.my_jobs")
    exec("@gpu\ndef task(value): return value", namespace)
    assert namespace["task"].gpu_task_name == "package.my_jobs.task"


def test_invalid_options_fail_without_loading_a_model():
    async def invalid_loader():
        return 2

    with pytest.raises(TypeError, match="loader"):
        gpu(loader=invalid_loader)
    options: dict[str, Any] = {"loader": lambda required: required}
    with pytest.raises(TypeError, match="without arguments"):
        gpu(**options)
    with pytest.raises(ValueError, match="memory"):
        gpu(memory="huge")(lambda value: value)


@pytest.mark.parametrize("option", ["prepare", "transfer", "memory_mb", "concurency"])
def test_unknown_or_worker_only_options_fail_immediately(option):
    kwargs: dict[str, Any] = {option: 1}
    with pytest.raises(TypeError, match=option):
        gpu(**kwargs)


def test_explicit_client_takes_priority_and_disconnect_restores_env(monkeypatch):
    calls = []

    def record(client, task, data):
        calls.append((client.base_url, client.api_key, task.handler, data))
        return "job-1"

    monkeypatch.setattr(GPUUtilizer, "submit_sync", record)
    monkeypatch.setenv("GPU_UTIL_URL", "grpc://env:8000")
    monkeypatch.setenv("API_KEY", "environment-key")

    @gpu(name="easy.identity")
    def identity(value):
        return value

    selected = gpu.connect("grpcs://remote:443", api_key="remote-key")
    with GPUUtilizer("https://override", api_key="override-key") as client:
        assert identity.using(client).delay(10).client is client
    assert identity.delay(20) == Job("job-1", selected)
    gpu.disconnect()
    assert identity.delay(30).job_id == "job-1"
    assert calls == [
        ("https://override", "override-key", "easy.identity", 10),
        ("grpcs://remote:443", "remote-key", "easy.identity", 20),
        ("grpc://env:8000", "environment-key", "easy.identity", 30),
    ]


def test_reconnecting_keeps_new_submissions_remote(monkeypatch):
    @gpu
    def square(value):
        return value**2

    sent = []

    def record(client, task, data):
        sent.append((client.base_url, data))
        return "job-1"

    monkeypatch.setattr(GPUUtilizer, "submit_sync", record)
    previous = gpu.connect("grpcs://first:443")
    monkeypatch.setattr(previous, "close_sync", lambda: square.delay(2))
    gpu.connect("grpcs://second:443")
    assert sent == [("grpcs://second:443", 2)]


@pytest.mark.parametrize("url", ["", "invalid", "grpcs://"])
def test_invalid_remote_never_selects_local_queue(monkeypatch, url):
    @gpu
    def identity(value):
        return value

    with pytest.raises(ValueError, match="server URL"):
        gpu.connect(url)
    monkeypatch.setenv("GPU_UTIL_URL", url)
    with pytest.raises(ValueError, match="server URL"):
        identity.delay(7)


async def test_remote_jobs_use_authenticated_sdk_and_never_fall_back(
    tmp_path, monkeypatch
):
    server = fakeredis.FakeServer()
    monkeypatch.setattr(
        queue_manager.redis_async,
        "from_url",
        lambda *a, **k: fakeredis.FakeAsyncRedis(server=server),
    )
    app = create_app(
        Settings(
            _env_file=None,
            api_only=True,
            gpu_ids=[],
            api_key="client",
            grpc_host="127.0.0.1",
            grpc_port=0,
            grpc_enabled=True,
            artifact_root=str(tmp_path),
        )
    )

    @gpu(name="easy.double")
    def double(value):
        return value * 2

    async with app.router.lifespan_context(app):
        service = app.state.server
        queue = service.queue_manager
        url = f"grpc://127.0.0.1:{service.grpc_port}"
        gpu.connect(url, api_key="wrong")
        with pytest.raises(grpc.aio.AioRpcError) as error:
            await double.adelay(1)
        assert error.value.code() == grpc.StatusCode.UNAUTHENTICATED
        assert await queue.pending_count() == 0
        gpu.connect(url, api_key="client")
        job = await double.adelay(3)
        group = await asyncio.to_thread(double.map, [4, 5])
        assert isinstance(job, Job) and isinstance(group, JobGroup)
        for handle in [job, *reversed(group)]:
            jid, task, value = await queue.claim_task(handle.job_id, "w")
            assert task.handler == "easy.double"
            handler = handlers.get_handler(task.handler)
            result = handler(handlers.TaskContext(task, jid, "w"), value)
            assert await queue.complete_task(
                jid,
                JobResult(
                    job_id=jid,
                    task_id=task.task_id,
                    status=JobStatus.COMPLETED,
                    result_data=result,
                ),
            )
        assert await job.aget(3) == 6
        assert await group.aget(3) == [8, 10]
        gpu.disconnect()


async def test_remote_batches_separate_different_shapes(monkeypatch):
    captured = []

    def record(client, tasks, data):
        captured.extend(tasks)
        return [t.task_id for t in tasks]

    async def one(client, task, data):
        return record(client, [task], [data])[0]

    monkeypatch.setattr(GPUUtilizer, "submit_batch_sync", record)
    monkeypatch.setattr(GPUUtilizer, "submit", one)
    monkeypatch.setattr(
        GPUUtilizer, "submit_sync", lambda c, t, d: record(c, [t], [d])[0]
    )

    @gpu(batch_size="auto")
    def score(values):
        return values

    client = gpu.connect("grpc://worker:9000")
    score.map([{"a": [1], "b": [2]}, {"b": [4], "a": [3]}, {"a": [1], "b": [2, 3]}])
    score.using(client).delay({"a": [1], "b": [9]})
    await score.adelay({"a": [1], "b": [9]})
    score.map([[3]], batch_key="explicit")
    score.delay([3], allow_batching=False)
    keys = [t.batch_key for t in captured]
    assert keys[0] and keys[0] == keys[1] == keys[3] == keys[4]
    assert keys[2] and keys[2] != keys[0]
    assert keys[5:] == ["explicit", None]


def test_loader_without_an_inspectable_signature_is_lazy():
    loads = []

    class ExtensionLoader:
        @property
        def __signature__(self):
            raise ValueError("signature unavailable")

        def __call__(self):
            loads.append(1)
            return 42

    @gpu(loader=ExtensionLoader(), model="extension")
    def add(model, x):
        return model + x

    assert add(2, 1) == 3
    assert not loads
    assert add.delay(1).get(timeout=5) == 43
    assert loads == [1]
