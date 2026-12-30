"""Controlled CPU tuning trials, Redis admission and real spawned CPU workers."""

import asyncio
import json
import os
import sys
from pathlib import Path
from threading import Barrier, current_thread
from types import SimpleNamespace
from typing import cast

import fakeredis
import pytest

from gpu_utilizer import GPUTask, JobResult, JobStatus, gpu_task, handlers
from gpu_utilizer.core import cpu_tuning as cpu
from gpu_utilizer.core.queue_manager import QueueManager
from gpu_utilizer.core.scheduler import GPUScheduler
from gpu_utilizer.workers.runtime import Runtime
from gpu_utilizer.workers.task_process import TaskProcess


@pytest.fixture
def fixed_host(monkeypatch):
    monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
    monkeypatch.delenv("MKL_NUM_THREADS", raising=False)
    monkeypatch.setattr(
        cpu, "detect_host", lambda: cpu.Host(16, 8, 12, None, 1, "test")
    )
    monkeypatch.setattr(cpu, "_available_mb", lambda: 4096)


def outcome(elapsed=0.1, count=4, ram=180, status=JobStatus.COMPLETED):
    return JobResult(
        job_id="job",
        task_id="task",
        status=status,
        batch_size=count,
        execution_time=elapsed,
        cpu_seconds=0.04,
        cpu_prepare_seconds=0.03,
        cpu_finalize_seconds=0.01,
        ram_mb=ram,
    )


def window(trial, elapsed=0.1, workers=1, meta=None, **kwargs):
    for _ in range(24):
        trial.observe(outcome(elapsed, **kwargs), meta or {}, workers, 4096)


def test_trial_changes_one_parameter_and_rejects_high_tail_latency():
    trial = cpu.CPUTrial(
        cpu._BASE, ["prepare_workers", "finalize_workers", "prefetch"], 8, True
    )
    window(trial)
    assert trial.probe == "prepare_workers"
    assert trial.current == {**cpu._BASE, "prepare_workers": 2}
    window(trial, 0.07)
    assert trial.reason == "accepted" and trial.best["prepare_workers"] == 2
    window(trial)
    window(trial)
    assert trial.probe == "finalize_workers"
    for _ in range(23):
        trial.observe(outcome(0.05), {}, 1, 4096)
    trial.observe(outcome(0.3), {}, 1, 4096)
    assert trial.last.throughput > 40 and trial.last.p99_ms == 300
    assert trial.reason == "rollback" and trial.current == trial.best
    window(trial)
    window(trial)
    assert trial.probe == "prefetch"
    window(trial, 0.06, meta={"pinned_pool_mb": 64})
    assert trial.reason == "rollback" and trial.rollbacks == 2


def test_decoder_and_queue_trials_are_separate_and_cpu_bounded():
    plan = {
        **cpu._BASE,
        "prefetch": 3,
        "decode_workers": 1,
        "ready_queue_size": 1,
        "max_preparing_batches": 1,
    }
    trial = cpu.CPUTrial(
        plan, ["decode_workers", "max_preparing_batches", "ready_queue_size"], 8, True
    )
    for name in trial.auto:
        window(trial, meta={"cpu_decode_seconds": 0.015})
        if trial.probe is None:
            window(trial, meta={"cpu_decode_seconds": 0.015})
        assert trial.probe == name and trial.current[name] == 2
        assert trial.last and trial.last.decode_ms == pytest.approx(15)
        assert sum(v != trial.best[k] for k, v in trial.current.items()) == 1
        window(trial, 0.06)
        assert trial.reason == "accepted"
    assert cpu.slots(trial.best, True) == 5
    assert cpu.slots({**trial.best, "max_preparing_batches": 1}, True) == 4
    assert cpu.slots(trial.best, False) == 2


@pytest.mark.parametrize(
    "cause", ["batch", "workers", "cold", "memory", "ram", "failure"]
)
def test_incomparable_or_unhealthy_windows_do_not_commit(cause):
    trial = cpu.CPUTrial(cpu._BASE, ["prepare_workers"], 8, False)
    window(trial)
    if cause == "batch":
        window(trial, count=2)
    elif cause == "workers":
        window(trial, workers=2)
    elif cause == "cold":
        window(trial, meta={"model_loads": 1})
        assert not trial.samples
    elif cause == "memory":
        trial.observe(outcome(0.04), {}, 1, 200)
    elif cause == "ram":
        window(trial, 0.05, ram=600)
    else:
        trial.observe(outcome(status=JobStatus.FAILED), {}, 1, 4096)
    assert trial.best == cpu._BASE and trial.reason != "accepted"


def test_topology_container_limits_and_rss(tmp_path):
    assert cpu.Host(32, 16, 6, 3, 2, "test").available == 3
    (tmp_path / "cpu.max").write_text("250000 100000")
    (tmp_path / "memory.max").write_text(str(256 * cpu.MIB))
    (tmp_path / "memory.current").write_text(str(96 * cpu.MIB))
    assert cpu._cgroup(tmp_path) == (2, 160)
    (tmp_path / "cpu.max").write_text("max 100000")
    assert cpu._cgroup(tmp_path) == (None, 160)
    assert cpu.detect_host().available >= 1
    if sys.platform in ("win32", "linux"):
        assert (cpu.process_memory_mb() or 0) > 0
    assert (
        cpu.slots({**cpu._BASE, "prepare_workers": 2, "library_threads": 2}, True) == 8
    )


async def manager(
    server,
    agent,
    capacity=4,
    manual=None,
    controls=None,
    namespace="gpu_utilizer:v2",
    host="node",
):
    queue = QueueManager(namespace=namespace)
    queue.bind_redis(fakeredis.FakeAsyncRedis(server=server))
    key = f"test:lease:{agent}"
    await queue.db.set(key, agent)
    pool = SimpleNamespace(
        gpu_ids=[0],
        runtime_config={"worker_cpu_threads": manual},
        busy_workers={"w": True},
        workers={"w": True},
    )
    scheduler = SimpleNamespace(
        _pool=pool,
        queue_manager=queue,
        cluster=SimpleNamespace(server_id=host),
        registry=SimpleNamespace(token=agent, locks=[key], ttl=15),
        cpu_budget=capacity,
    )
    manager = cpu.CPUManager(cast(GPUScheduler, scheduler))
    await manager.start()
    worker = SimpleNamespace(
        worker_id="w",
        gpu_info=[],
        mig_uuid=None,
        current_task=None,
        task_process=SimpleNamespace(runtime_config=pool.runtime_config, meta={}),
        handler_config=lambda _t: {
            "cpu": controls or {"prepare_workers": "auto", "microbatch_size": 4},
            "max_batch_size": 4,
        },
    )
    return manager, worker


async def test_cpu_profiles_separate_input_costs_across_the_same_handler(fixed_host):
    a, worker = await manager(fakeredis.FakeServer(), "a")
    try:

        def key(**kw):
            return a._profile_id(worker, GPUTask(model="test", **kw), {})

        base = key()
        assert base == key(user_id="b")
        assert (
            len(
                {
                    base,
                    key(tags={"dtype": "float64"}),
                    key(batch_key="x"),
                    key(data_format="raw"),
                    key(tags={"shape": "1024x1024"}),
                }
            )
            == 5
        )
    finally:
        await a.close()


async def test_two_agents_share_the_strictest_live_host_limit(fixed_host):
    server = fakeredis.FakeServer()
    a, x = await manager(server, "a", capacity=1)
    b, y = await manager(server, "b", capacity=4, namespace="other:v2")
    task = GPUTask(model="test")
    try:
        assert await a.admit(x, task)
        assert not await b.admit(y, task)
        assert b.snapshot()["effective_budget"] == 1
        a.pool.busy_workers.clear()
        assert await a.renew()
        assert await b.admit(y, task)
        key = b.s.registry.locks[0]
        await b.q.db.set(key, "new-owner")
        assert not await b.admit(y, task)
        # A dead agent's abandoned share ages out without a shutdown call.
        data = json.loads(await a.q.db.hget(b.server, "b"))
        await a.q.db.hset(b.server, "b", json.dumps({**data, "expiry": 0}))
        a.pool.busy_workers["w"] = True
        assert await a.admit(x, task)
    finally:
        await a.close()
        await b.close()
    assert not await a.q.db.exists(a.server)


async def test_one_cpu_serial_fallback_and_measured_overuse(fixed_host):
    a, worker = await manager(
        fakeredis.FakeServer(),
        "alone",
        capacity=1,
        controls={"microbatch_size": 2, "prefetch": "auto", "prepare_workers": "auto"},
    )
    task = GPUTask(model="test")
    try:
        assert await a.admit(worker, task)
        assert a.used == 1 and worker.task_process.cpu_controls["prefetch"] == 0
        for _ in range(24):
            a.observe(worker, task, outcome(0.02))
        assert a.snapshot()["stats"]["oversubscription"] == 1
        for _ in range(24):
            a.observe(worker, task, outcome(0.1))
        assert a.stats["oversubscription"] == 1
        assert a.stats["blocked"] == 0
    finally:
        await a.close()
    assert a.pool.runtime_config == {"worker_cpu_threads": None}


async def test_shorter_ttl_cannot_expire_other_agents_host_leases(fixed_host):
    server = fakeredis.FakeServer()
    a, first = await manager(server, "long", capacity=1)
    b, second = await manager(server, "short", capacity=1)
    task = GPUTask(model="test")
    try:
        assert await a.admit(first, task)
        b.s.registry.ttl = 2
        assert not await b.admit(second, task)
        assert await a.q.db.ttl(a.server) >= a.s.registry.ttl
    finally:
        await a.close()
        await b.close()


async def test_concurrent_workers_share_one_host_and_other_hosts_stay_independent(
    fixed_host,
):
    server = fakeredis.FakeServer()
    a, first = await manager(server, "one", capacity=2, namespace="one")
    b, second = await manager(server, "two", capacity=2, namespace="two")
    c, third = await manager(server, "remote", capacity=1, host="remote")
    task = GPUTask(model="test")
    try:
        candidates = []
        for owner, original in ((a, first), (b, second)):
            for idx in range(3):
                worker = SimpleNamespace(**vars(original))
                worker.worker_id = str(idx)
                owner.pool.busy_workers[worker.worker_id] = task
                candidates.append((owner, worker))
        accepted = await asyncio.gather(
            *(owner.admit(worker, task) for owner, worker in candidates)
        )
        assert sum(accepted) == 2
        assert await c.admit(third, task)
        assert await a.renew() and await b.renew()
        assert a.used == b.used == 2 and c.used == 1
        winner = accepted.index(True)
        owner, worker = candidates[winner]
        del owner.pool.busy_workers[worker.worker_id]
        assert await owner.renew()
        other, replacement = candidates[accepted.index(False)]
        assert await other.admit(replacement, task)
        assert other.used == 2
    finally:
        await asyncio.gather(a.close(), b.close(), c.close())


async def test_running_slots_can_renew_when_stricter_agent_joins(fixed_host):
    server = fakeredis.FakeServer()
    a, x = await manager(server, "one", capacity=4, manual=3)
    task = GPUTask(model="test")
    assert await a.admit(x, task)
    b, y = await manager(server, "two", capacity=1)
    try:
        assert await a.renew() and a.used == 3 and a.effective == 1
        assert not await b.admit(y, task)
        a.pool.busy_workers.clear()
        assert await a.renew()
        assert await b.admit(y, task)
        await b.q.db.set(b.s.registry.locks[0], "revoked")
        assert not await b.renew()
    finally:
        await a.close()
        await b.close()
    assert await a.renew() and await b.renew()


async def test_expired_running_share_cannot_be_reclaimed_after_reassignment(fixed_host):
    server = fakeredis.FakeServer()
    a, x = await manager(server, "first", capacity=1)
    b, y = await manager(server, "second", capacity=1)
    task = GPUTask(model="test")
    try:
        assert await a.admit(x, task)
        lease = json.loads(await a.q.db.hget(a.server, "first"))
        await a.q.db.hset(a.server, "first", json.dumps({**lease, "expiry": 0}))
        assert await b.admit(y, task)
        assert not await a.renew()
        assert await b.renew() and b.used == 1
    finally:
        await a.close()
        await b.close()


@pytest.mark.parametrize("failure", ["reply_lost", "worker_released", "cancelled"])
async def test_interrupted_admission_releases_a_written_share(
    fixed_host, monkeypatch, failure
):
    server = fakeredis.FakeServer()
    a, first = await manager(server, "a", capacity=1)
    b, second = await manager(server, "b", capacity=1)
    task = GPUTask(model="test")
    lease = a._lease

    async def interrupted(*, keys, args):
        response = await lease(keys=keys, args=args)
        if args[1] == "refresh" and args[4]:
            if failure == "reply_lost":
                raise ConnectionResetError("reservation reply lost")
            if failure == "cancelled":
                raise asyncio.CancelledError
            a.pool.busy_workers.clear()
        return response

    monkeypatch.setattr(a, "_lease", interrupted)
    try:
        if failure == "worker_released":
            assert not await a.admit(first, task)
        else:
            expected = (
                ConnectionResetError
                if failure == "reply_lost"
                else asyncio.CancelledError
            )
            with pytest.raises(expected):
                await a.admit(first, task)
        assert not a._active
        assert await b.admit(second, task)
    finally:
        await asyncio.gather(a.close(), b.close())


async def test_profile_save_does_not_block_cpu_renewal(fixed_host, monkeypatch):
    a, first = await manager(fakeredis.FakeServer(), "a", capacity=1)
    entered, finish = asyncio.Event(), asyncio.Event()

    async def save():
        entered.set()
        await finish.wait()

    monkeypatch.setattr(a, "_flush", save)
    refresh = asyncio.create_task(a.refresh())
    try:
        async with asyncio.timeout(2):
            await entered.wait()
            assert await a.admit(first, GPUTask(model="test"))
            assert await a.renew() and a.used == 1
    finally:
        finish.set()
        await refresh
        await a.close()


async def test_nested_manual_openmp_teams_reserve_their_full_width(
    fixed_host, monkeypatch
):
    monkeypatch.setenv("OMP_NUM_THREADS", " 2, 3 ")
    a, x = await manager(fakeredis.FakeServer(), "one", capacity=8)
    try:
        assert await a.admit(x, GPUTask(model="test"))
        assert a.manual == a.used == 6
        assert a.pool.runtime_config["worker_cpu_threads"] is None
    finally:
        await a.close()


@pytest.mark.parametrize("failure", ["error", "cancel", "lost", "changed"])
async def test_failed_replacement_never_starts_or_keeps_a_share(fixed_host, failure):
    server = fakeredis.FakeServer()
    a, first = await manager(server, "a", capacity=1)
    b, second = await manager(server, "b", capacity=1)
    task = GPUTask(model="test")
    first.task_process.runtime_config = {"worker_cpu_threads": 2}

    async def replace(_):
        if failure == "cancel":
            raise asyncio.CancelledError
        if failure == "lost":
            await a.q.db.set(a.s.registry.locks[0], "other")
            return
        if failure == "changed":
            first.handler_config = lambda _: {"cpu": {"prepare_workers": 2}}
            return
        raise RuntimeError("child unavailable")

    first.replace_cpu_threads = replace
    try:
        if failure == "cancel":
            with pytest.raises(asyncio.CancelledError):
                await a.admit(first, task)
        else:
            assert not await a.admit(first, task)
        assert not a._active
        if failure != "lost":
            assert await b.admit(second, task)
    finally:
        await a.close()
        await b.close()


async def test_busy_replacement_can_renew_but_not_admit_twice(fixed_host):
    a, first = await manager(fakeredis.FakeServer(), "a", capacity=1)
    task = GPUTask(model="test")
    first.task_process.runtime_config = {"worker_cpu_threads": 2}
    entered, finish = asyncio.Event(), asyncio.Event()

    async def replace(_):
        entered.set()
        await finish.wait()

    first.replace_cpu_threads = replace
    admission = asyncio.create_task(a.admit(first, task))
    try:
        async with asyncio.timeout(2):
            await entered.wait()
            assert await a.renew() and a.used == 1
            assert not await a.admit(first, task)
            admission.cancel()
            with pytest.raises(asyncio.CancelledError):
                await admission
            assert a.used == 0 and not a._active
    finally:
        finish.set()
        await asyncio.gather(admission, return_exceptions=True)
        await a.close()


def test_trial_sample_after_workload_change_is_not_new_baseline():
    trial = cpu.CPUTrial(cpu._BASE, ["prepare_workers"], 8, False)
    window(trial)
    assert trial.probe == "prepare_workers"
    trial.observe(outcome(1, count=2), {}, 1, 4096)
    assert trial.current == trial.best and not trial.samples


@pytest.mark.parametrize(
    "option, width, prefetch",
    [
        ("prepare_workers", 1, 0),
        ("decode_workers", 1, 0),
        ("finalize_workers", 1, 1),
        ("prefetch", 2, "auto"),
        ("ready_queue_size", 3, 3),
        ("max_preparing_batches", 3, 3),
    ],
)
async def test_trial_never_grows_beyond_observed_parallelism(
    fixed_host, option, width, prefetch
):
    controls = {"microbatch_size": width, "prefetch": prefetch, option: "auto"}
    a, worker = await manager(
        fakeredis.FakeServer(), "a", capacity=8, manual=1, controls=controls
    )
    try:
        task = GPUTask(model="test")
        assert await a.admit(worker, task)
        for _ in range(24):
            a.observe(worker, task, outcome(count=3))
        assert a.snapshot()["trials"][0]["reason"] == "bounded"
    finally:
        await a.close()


async def test_commit_and_restore_across_worker_and_agent_replacements(fixed_host):
    server = fakeredis.FakeServer()
    task = GPUTask(model="vision", handler="predict", version="v1")
    a, worker = await manager(server, "a")
    assert await a.admit(worker, task)
    for _ in range(24):
        a.observe(worker, task, outcome())
    assert await a.admit(worker, task)
    assert worker.task_process.cpu_controls["prepare_workers"] == 2
    for _ in range(24):
        a.observe(worker, task, outcome(0.06))
    assert a.stats["accepted"] == 1
    await a.close()
    b, replacement = await manager(server, "replacement")
    try:
        assert await b.admit(replacement, task)
        assert replacement.task_process.cpu_controls["prepare_workers"] == 2
        assert b.stats["restored"] == 1
        assert await b.admit(replacement, task.model_copy(update={"version": "v2"}))
        assert replacement.task_process.cpu_controls["prepare_workers"] == 1
    finally:
        await b.close()


async def test_manual_library_and_handler_values_take_priority(fixed_host, monkeypatch):
    monkeypatch.setenv("OMP_NUM_THREADS", "2")
    monkeypatch.setenv("MKL_NUM_THREADS", "3")
    a, x = await manager(
        fakeredis.FakeServer(),
        "a",
        capacity=8,
        controls={"prepare_workers": 2, "microbatch_size": 4, "prefetch": 0},
    )
    try:
        assert a.manual == 3
        assert a.pool.runtime_config["worker_cpu_threads"] is None
        task = GPUTask(model="test")
        assert await a.admit(x, task)
        assert a.used == 6
        for _ in range(48):
            a.observe(x, task, outcome())
        assert a.snapshot()["trials"][0]["probe"] is None
        assert x.task_process.cpu_controls == dict(
            prepare_workers=2, prefetch=0, finalize_workers=1
        )
    finally:
        await a.close()


async def test_decode_reservation_respects_manual_values_and_rolls_back_auto(
    fixed_host,
):
    controls = {
        "prepare_workers": 2,
        "decode_workers": 3,
        "prefetch": 2,
        "max_preparing_batches": "auto",
        "ready_queue_size": 2,
        "microbatch_size": 1,
    }
    a, worker = await manager(
        fakeredis.FakeServer(), "a", capacity=5, manual=1, controls=controls
    )
    try:
        task = GPUTask(model="test")
        assert await a.admit(worker, task)
        assert a.used == 5
        assert worker.task_process.cpu_controls["decode_workers"] == 3
        for _ in range(24):
            a.observe(worker, task, outcome())
        # Two simultaneous microbatches would require 2 + 3 + 2 = 7 slots.
        assert a.snapshot()["trials"][0]["probe"] is None
        assert a.snapshot()["trials"][0]["reason"] == "bounded"
    finally:
        await a.close()


@pytest.mark.parametrize("invalid", [0, 17, "unknown", False])
def test_invalid_finalize_workers(invalid):
    with pytest.raises(ValueError, match="finalize_workers"):
        gpu_task(finalize_workers=invalid)


def test_parallel_finalizers_are_ordered_isolated_and_joined(tmp_path, monkeypatch):
    monkeypatch.setattr(handlers, "_REGISTRY", {})
    monkeypatch.setattr(handlers, "_OPTIONS", {})
    monkeypatch.setattr(handlers, "_MIDDLEWARE", [])
    barrier = Barrier(2, timeout=5)
    threads = set()
    fail = True

    def finish(ctx, value):
        assert not ctx.batch
        threads.add(current_thread())
        # On the failing call the executor may cancel item 3 after item 2
        # has already started. Only the first pair is guaranteed to run.
        if not fail or value < 2:
            barrier.wait()
        if fail and value == 0:
            ctx.model(loader=object)
        return value * 2

    @gpu_task(
        "auto.batch",
        max_batch_size=4,
        prepare_workers="auto",
        prefetch="auto",
        finalize_workers="auto",
        finalize=finish,
    )
    def handler(_ctx, values):
        return values

    runtime = Runtime(
        "w",
        [0],
        None,
        {"artifact_root": str(tmp_path), "model_warmup": {}, "adaptive_cpu": True},
    )
    req = GPUTask(model="test", handler="auto.batch")
    options = dict(prepare_workers=2, prefetch=2, finalize_workers=2)
    request = (
        "run",
        "auto.batch",
        [(str(i), req.model_dump(), i) for i in range(4)],
        options,
    )
    try:
        assert "CPU-only" in runtime.execute(request)[0][1]
        assert not barrier.broken and barrier.n_waiting == 0
        fail = False
        reply, meta = runtime.execute(request)
        assert reply == ("batch", [("ok", 2 * i) for i in range(4)])
        assert meta["cpu_controls"] == options and len(threads) == 2
    finally:
        runtime.shutdown()
    assert all(not thread.is_alive() for thread in threads)


async def test_spawned_worker_receives_separate_auto_limits_and_keeps_manual_settings(
    tmp_path, monkeypatch
):
    module = tmp_path / "input_stages.py"
    module.write_text(
        """from gpu_utilizer import gpu_task

@gpu_task('stage.ipc', batch_size=8, microbatch_size=2,
          decode=lambda ctx, x: x + 1, decode_workers='auto',
          prepare=lambda ctx, x: 2 * x, prepare_workers=1,
          prefetch='auto', ready_queue_size='auto', max_preparing_batches='auto')
def run(ctx, xs):
    return xs
""",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    child = TaskProcess(
        "staged",
        [0],
        ["input_stages"],
        {
            "adaptive_cpu": True,
            "artifact_root": str(tmp_path),
            "model_warmup": {},
            "local_device": "cpu",
        },
    )
    try:
        await child.start()
        cfg = child.options["stage.ipc"]["cpu"]
        assert (
            cfg["max_preparing_batches"]
            == cfg["ready_queue_size"]
            == cfg["decode_workers"]
            == "auto"
        )
        task = GPUTask(model="test", handler="stage.ipc").model_dump(mode="json")
        for width in (2, 1):
            child.cpu_controls = {
                "decode_workers": width,
                "prepare_workers": 3,
                "prefetch": 3,
                "max_preparing_batches": width,
                "ready_queue_size": width,
            }
            actual = await child.run_batch(
                "stage.ipc", [(str(i), task, i) for i in range(8)], 8
            )
            assert actual == [("ok", 2 * (i + 1)) for i in range(8)]
            assert child.meta["cpu_controls"] == {
                **child.cpu_controls,
                "prepare_workers": 1,
                "finalize_workers": 1,
            }
            assert 0 < child.meta["peak_preparing_batches"] <= width
            assert 0 < child.meta["peak_ready_slots"] <= width
            assert child.meta["cpu_decode_seconds"] > 0
    finally:
        await child.stop()


async def test_scheduler_activates_cpu_management_and_drains_library_pool(
    fixed_host, monkeypatch, tmp_path
):
    monkeypatch.syspath_prepend(str(Path(__file__).parent))
    monkeypatch.setattr("gpu_utilizer.workers.gpu_worker.PYNVML_AVAILABLE", False)
    monkeypatch.setattr(
        "gpu_utilizer.core.agent_registry._device_keys",
        lambda ids: [str(g) for g in ids],
    )
    q = QueueManager()
    q.bind_redis(fakeredis.FakeAsyncRedis())
    scheduler = GPUScheduler(
        q,
        gpu_ids=[0],
        max_workers=1,
        auto_scaling=False,
        adaptive_cpu=True,
        cpu_budget=4,
        handler_modules=["worker_ipc_handlers"],
        runtime_config={"artifact_root": str(tmp_path), "model_warmup": {}},
    )
    await scheduler.start()
    try:
        manager = scheduler.cpu
        (worker,) = scheduler._pool.workers.values()
        task = GPUTask(model="test", handler="ipc.threads")
        initial = worker.task_process.pid
        jid = await q.submit_task(task)
        async with asyncio.timeout(10):
            while not (output := await q.get_result(jid)):
                await asyncio.sleep(0.01)
        assert output.result_data == ["1", "1"] and output.cpu_seconds is not None
        assert manager.stats["admitted"] == 1
        # Simulate a CPU-bound ML baseline without actually importing a GPU backend.
        (tuner,) = manager.profiles.values()
        tuner.samples.clear()
        window(tuner, count=1, meta={"intraop_threads": 1})
        assert tuner.probe == "library_threads"
        jid = await q.submit_task(task)
        async with asyncio.timeout(12):
            while not (output := await q.get_result(jid)):
                await asyncio.sleep(0.01)
        assert output.result_data == ["2", "2"]
        assert worker.task_process.pid != initial
        assert os.getenv("OMP_NUM_THREADS") is None
        assert manager.stats["replacements"] == 1
    finally:
        await scheduler.stop()
    assert not await q.db.exists(manager.server)


def test_lazy_cuda_does_not_report_zero_gpu_seconds(tmp_path, monkeypatch):
    monkeypatch.setattr(handlers, "_REGISTRY", {})
    monkeypatch.setattr(handlers, "_OPTIONS", {})
    monkeypatch.setattr(handlers, "_MIDDLEWARE", [])
    cuda = None
    monkeypatch.setattr("gpu_utilizer.workers.runtime._torch_cuda", lambda: cuda)

    @gpu_task("lazy.init")
    def launch(_ctx, value):
        nonlocal cuda
        cuda = SimpleNamespace(
            max_memory_allocated=lambda: 0, memory_allocated=lambda: 0
        )
        return value

    runtime = Runtime(
        "w", [0], None, {"artifact_root": str(tmp_path), "model_warmup": {}}
    )
    try:
        req = GPUTask(model="test", handler="lazy.init")
        reply, meta = runtime.execute(
            ("run", "lazy.init", [("j", req.model_dump(), 3)])
        )
        assert reply == ("batch", [("ok", 3)])
        assert "gpu_seconds" not in meta
        assert meta["peak_memory_mb"] == 0
    finally:
        runtime.shutdown()


def test_linux_v1_topology_and_memory_probes(tmp_path, monkeypatch):
    def write(path, value):
        target = tmp_path / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(str(value), encoding="utf-8")

    def system_path(path):
        return tmp_path / path.lstrip("/")

    monkeypatch.setattr(cpu, "Path", system_path)
    monkeypatch.setattr(cpu, "sys", SimpleNamespace(platform="linux"))
    monkeypatch.setattr(
        cpu,
        "os",
        SimpleNamespace(
            cpu_count=lambda: 16,
            sched_getaffinity=lambda pid: {2, 3, 7},
            sysconf=lambda key: 4096,
        ),
    )
    monkeypatch.setattr(cpu, "_last_memory", -1.0)
    monkeypatch.setattr(cpu, "_rss", None)
    for index, siblings in [(2, "2,3"), (3, "2,3"), (7, "7,8")]:
        write(
            f"sys/devices/system/cpu/cpu{index}/topology/thread_siblings_list", siblings
        )
    write("sys/devices/system/node/node0/cpulist", "2-3")
    write("sys/fs/cgroup/cpu/cpu.cfs_quota_us", 150000)
    write("sys/fs/cgroup/cpu/cpu.cfs_period_us", 100000)
    write("sys/fs/cgroup/memory/memory.limit_in_bytes", 512 * cpu.MIB)
    write("sys/fs/cgroup/memory/memory.usage_in_bytes", 200 * cpu.MIB)
    write("proc/self/statm", "900 768 100")
    host = cpu.detect_host()
    assert (host.physical, host.affinity, host.numa_nodes, host.available) == (
        2,
        3,
        1,
        1,
    )
    assert cpu.process_memory_mb() == 3
    write("proc/self/statm", "truncated")
    monkeypatch.setattr(cpu, "_last_memory", -1.0)
    assert cpu.process_memory_mb() is None
    assert cpu._available_mb() == 312
    write("proc/meminfo", "MemAvailable: 524288 kB")
    assert cpu._available_mb() == 312
    write("proc/meminfo", "MemAvailable: 65536 kB")
    assert cpu._available_mb() == 64
    write("proc/meminfo", "MemAvailable: unknown")
    assert cpu._available_mb() == 312


def test_linux_affinity_permission_failure_uses_safe_budget(tmp_path, monkeypatch):
    def denied(_):
        raise PermissionError

    monkeypatch.setattr(cpu, "Path", lambda p: tmp_path / p.lstrip("/"))
    monkeypatch.setattr(cpu, "sys", SimpleNamespace(platform="linux"))
    monkeypatch.setattr(
        cpu, "os", SimpleNamespace(cpu_count=lambda: 32, sched_getaffinity=denied)
    )
    assert cpu.detect_host().available == 1


def test_unavailable_windows_memory_counter_does_not_reuse_old_value(monkeypatch):
    windll = SimpleNamespace(
        psapi=SimpleNamespace(GetProcessMemoryInfo=lambda *_: 0),
        kernel32=SimpleNamespace(GlobalMemoryStatusEx=lambda *_: 0),
    )
    monkeypatch.setattr(cpu.ctypes, "windll", windll, raising=False)
    monkeypatch.setattr(cpu, "sys", SimpleNamespace(platform="win32"))
    monkeypatch.setattr(cpu, "_rss", 37)
    monkeypatch.setattr(cpu, "_last_memory", -1.0)
    assert cpu._available_mb() is None
    assert cpu.process_memory_mb() is None


def test_serial_trial_skips_queue_and_batch_growth():
    trial = cpu.CPUTrial({}, ["prefetch", "prepare_workers"], 8, False)
    trial.mix = (1, 1)
    trial._trial({})
    assert trial.probe is None and trial.reason == "bounded"
    assert trial.current == trial.best


async def test_missing_lease_cannot_restart_cpu_management(fixed_host):
    m, w = await manager(fakeredis.FakeServer(), "agent")
    await m.close()
    await m.close()
    m.s.registry.locks.clear()
    fresh = cpu.CPUManager(m.s)
    with pytest.raises(RuntimeError, match="live agent lease"):
        await fresh.start()
    assert not fresh._started
    assert fresh.pool.runtime_config == fresh._original_runtime_config
    assert not await m.admit(w, GPUTask(model="test"))
    await fresh.close()
    await m.q.disconnect()


async def test_cpu_profile_eviction_keeps_running_worker(fixed_host):
    m, w = await manager(fakeredis.FakeServer(), "a")
    t = GPUTask(model="test")
    try:
        assert await m.admit(w, t)
        active = next(iter(m.profiles))
        config = w.handler_config(t)
        await m.q.db.set(
            m.prefix + "profile:broken",
            json.dumps({"best": {"prepare_workers": False}}),
        )
        trial = await m._profile("broken", config)
        assert (
            trial.current["prepare_workers"] == 1 and m.stats["invalid_profiles"] == 1
        )
        m._dirty.add("broken")
        for i in range(127):
            await m._profile(str(i), config)
        assert "broken" not in m._dirty and "broken" not in m.profiles
        assert active in m.profiles and len(m.profiles) == 128
    finally:
        await m.close()
        await m.q.disconnect()


async def test_cpu_pressure_and_effective_plan_mismatches(fixed_host):
    m, w = await manager(
        fakeredis.FakeServer(),
        "a",
        controls={"prepare_workers": "auto", "prefetch": "auto"},
    )
    t = GPUTask(model="test")
    try:
        m.observe(w, t, outcome())
        assert not m.profiles
        m.free_mb = 32
        assert await m.admit(w, t)
        tune = next(iter(m.profiles.values()))
        assert (
            tune.reason == "memory_pressure"
            and w.task_process.cpu_controls["prefetch"] == 0
        )
        m.observe(w, t, outcome())
        assert not tune.samples
        m.free_mb = 1024
        assert await m.admit(w, t)
        w.task_process.meta = {"cpu_controls": {"prepare_workers": 7}}
        m.observe(w, t, outcome())
        assert tune.reason == "middleware" and not tune.samples
        tune.probe = "prepare_workers"
        tune.current["prepare_workers"] = 12
        assert await m.admit(w, t)
        assert tune.reason == "host_pressure"
        assert w.task_process.cpu_controls["prepare_workers"] == 1
    finally:
        await m.close()
        await m.q.disconnect()


@pytest.mark.parametrize("stage", ["profile", "replacement"])
async def test_reservation_lost_during_await_releases_cpu_share(
    fixed_host, monkeypatch, stage
):
    m, w = await manager(fakeredis.FakeServer(), "a")
    t = GPUTask(model="test")
    try:
        if stage == "profile":
            lookup = m._profile

            async def interrupted(*args):
                value = await lookup(*args)
                m.pool.busy_workers.clear()
                return value

            monkeypatch.setattr(m, "_profile", interrupted)
        else:
            w.task_process.runtime_config = {"worker_cpu_threads": 3}

            async def replace(threads):
                w.task_process.runtime_config["worker_cpu_threads"] = threads

            w.replace_cpu_threads = replace
            reserve = m._reserve

            async def interrupted_reserve(*args):
                value = await reserve(*args)
                if m._replacing:
                    m.pool.busy_workers.clear()
                return value

            monkeypatch.setattr(m, "_reserve", interrupted_reserve)
        assert not await m.admit(w, t)
        assert not m._active and not m._replacing and not m.used
    finally:
        await m.close()
        await m.q.disconnect()


async def test_failed_flush_remains_retryable(fixed_host, monkeypatch):
    m, w = await manager(fakeredis.FakeServer(), "a")
    t = GPUTask(model="test")
    try:
        assert await m.admit(w, t)
        for _ in range(24):
            m.observe(w, t, outcome())
        key = next(iter(m.profiles))
        m._dirty.add(key)

        async def offline(*args):
            raise OSError("Redis unavailable")

        with monkeypatch.context() as scoped:
            scoped.setattr(type(m.q.db.pipeline()), "execute", offline)
            with pytest.raises(OSError):
                await m._flush()
        assert m._dirty == {key}
        await m._flush()
        assert not m._dirty
        saved = json.loads(await m.q.db.get(m.prefix + "profile:" + key))
        assert saved["best"] == m.profiles[key].best
    finally:
        await m.close()
        await m.q.disconnect()


def test_malformed_windows_topology_does_not_loop_forever(monkeypatch):
    def topology(kind, buffer, length):
        length._obj.value = 8
        return buffer is not None

    kernel = SimpleNamespace(
        GetLogicalProcessorInformationEx=topology,
        GetProcessAffinityMask=lambda *_: False,
        GetNumaHighestNodeNumber=lambda *_: False,
    )
    monkeypatch.setattr(
        cpu.ctypes, "windll", SimpleNamespace(kernel32=kernel), raising=False
    )
    monkeypatch.setattr(cpu, "sys", SimpleNamespace(platform="win32"))
    monkeypatch.setattr(cpu, "platform", SimpleNamespace(processor=lambda: "test"))
    host = cpu.detect_host()
    assert host.logical == host.available and host.physical is None


@pytest.mark.parametrize(
    ("capacity", "readers", "depth"), [(1, 1, 1), (3, 1, 2), (4, 2, 2), (12, 2, 2)]
)
async def test_auto_staging_starts_with_parallel_inputs_within_host_slots(
    fixed_host, capacity, readers, depth
):
    options = dict(
        microbatch_size=2,
        prefetch="auto",
        prepare_workers="auto",
        max_preparing_batches="auto",
        ready_queue_size="auto",
    )
    mgr, worker = await manager(
        fakeredis.FakeServer(), "burst", capacity=capacity, manual=1, controls=options
    )
    try:
        assert await mgr.admit(worker, GPUTask(model="test"))
        plan = worker.task_process.cpu_controls
        assert plan["prepare_workers"] == readers
        assert plan["max_preparing_batches"] == plan["ready_queue_size"] == depth
        assert mgr.used <= capacity
    finally:
        await mgr.close()


@pytest.mark.parametrize(
    ("stages", "readers"),
    [({}, 4), ({"ready_queue_size": 1}, 2), ({"max_preparing_batches": 1}, 2)],
)
async def test_joint_initial_width_respects_optional_stages(
    fixed_host, stages, readers
):
    mgr, worker = await manager(
        fakeredis.FakeServer(),
        "mixed",
        capacity=12,
        manual=1,
        controls=dict(
            microbatch_size=2, prefetch="auto", prepare_workers="auto", **stages
        ),
    )
    task = GPUTask(model="mixed")
    cfg = dict(worker.handler_config(task), batch_auto=True, concurrency_auto=True)
    worker.handler_config = lambda _task: cfg
    try:
        assert await mgr.admit(worker, task)
        controls = worker.task_process.cpu_controls
        assert controls["prepare_workers"] == readers
        assert {k: controls[k] for k in stages} == stages
        assert (
            controls.keys()
            == {"prepare_workers", "prefetch", "finalize_workers"} | stages.keys()
        )
    finally:
        await mgr.close()


@pytest.mark.parametrize(("budget", "readers"), [(4, 2), (12, 4)])
async def test_joint_cpu_pool_preserves_pipeline_and_host_budget(
    fixed_host, budget, readers
):
    options = dict(
        microbatch_size=2,
        prefetch="auto",
        prepare_workers="auto",
        max_preparing_batches="auto",
        ready_queue_size="auto",
    )
    manager_, worker = await manager(
        fakeredis.FakeServer(), "mixed", capacity=budget, manual=1, controls=options
    )
    task = GPUTask(model="mixed")
    cfg = dict(worker.handler_config(task), batch_auto=True, concurrency_auto=True)
    worker.handler_config = lambda _task: cfg
    try:
        assert await manager_.admit(worker, task)
        pipeline = worker.task_process.cpu_controls
        assert pipeline["prepare_workers"] == readers
        assert pipeline["prefetch"] == 1
        assert manager_.used == readers + 2
        trial = next(iter(manager_.profiles.values()))
        assert await manager_.admit(worker, task, 2)
        compact = worker.task_process.cpu_controls
        assert compact["prepare_workers"] == readers // 2
        assert compact["prefetch"] == 0
        assert compact["max_preparing_batches"] == compact["ready_queue_size"] == 1
        assert manager_.used == readers // 2
        manager_.observe(worker, task, outcome())
        assert not trial.samples
        assert await manager_.admit(worker, task)
        assert worker.task_process.cpu_controls == pipeline
        options["prepare_workers"] = 1
        options["prefetch"] = 2
        assert await manager_.admit(worker, task, 2)
        assert worker.task_process.cpu_controls["prepare_workers"] == 1
        assert worker.task_process.cpu_controls["prefetch"] == 2
    finally:
        await manager_.close()
