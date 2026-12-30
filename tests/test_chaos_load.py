"""Sparse large models compete with an unbroken stream of small batches."""

import asyncio
import random
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from gpu_utilizer.core.scheduler import GPUScheduler
from gpu_utilizer.models.task import GPUTask, JobResult, JobStatus
from gpu_utilizer.models.worker import WorkerStatus
from gpu_utilizer.workers.gpu_worker import GPUWorker
from gpu_utilizer.workers.worker_pool import WorkerPool


@dataclass(frozen=True)
class Request:
    """Keep the original input and owner independent of the queue's task object."""

    number: int
    model: str
    user: int
    deadline: datetime

    @property
    def owner(self):
        return dict(
            user_id=f"user-{self.user}",
            tenant_id=f"tenant-{self.user % 2}",
            project_id="photos",
            team_id="demo",
        )

    def submit(self):
        return GPUTask(
            task_id=f"item-{self.number}",
            handler="echo",
            model=self.model,
            model_memory_mb=2048 if self.model == "large" else 128,
            memory_estimate=0,
            max_batch_size=2,
            max_batch_wait_ms=0,
            max_inflight_jobs=2,
            max_concurrent_batches=1,
            deadline=self.deadline,
            **self.owner,
        ), self.number


def _trace(seed, start):
    rng = random.Random(seed)
    users = [0, 1, 2] * 4
    rng.shuffle(users)
    models = ["small", "tiny"] * 6
    rng.shuffle(models)
    for step, (user, model) in enumerate(zip(users, models, strict=True)):
        if step in (0, 4):
            yield (
                step,
                Request(
                    100 + step, "large", step // 4, start + timedelta(seconds=60 + step)
                ),
            )
        for i in range(2):
            yield (
                step,
                Request(
                    2 * step + i, model, user, start + timedelta(seconds=90 + step)
                ),
            )


@pytest.fixture
async def mixed_agent(scheduler_queue, monkeypatch):
    """Run actual queue admission and completion with a synthetic device."""
    q = scheduler_queue
    clock = SimpleNamespace(now=0)
    monkeypatch.setattr(
        "gpu_utilizer.core.vram_pressure.time",
        SimpleNamespace(monotonic=lambda: clock.now),
    )
    monkeypatch.setattr("gpu_utilizer.workers.gpu_worker.PYNVML_AVAILABLE", False)
    monkeypatch.setattr(
        "gpu_utilizer.core.agent_registry._device_keys",
        lambda ids: [f"{q.queue_prefix}-{i}" for i in ids],
    )
    pool = WorkerPool([0], max_workers=1, auto_scaling=False)
    worker = GPUWorker("only", [0], pool.context_manager, handler_modules=[])
    worker.status = WorkerStatus.IDLE
    worker.task_process.handlers = ["echo"]
    worker.task_process.options = {"echo": {"max_batch_size": 2}}
    sample = worker.gpu_info[0]
    sample.name, sample.telemetry_available, sample.memory_free = "GPU", True, 2304
    pool.workers["only"] = worker
    pool.worker_assignments["only"] = [0]
    pool.idle_workers.append("only")
    pool.update_worker_activity("only")
    pool.is_running = True
    agent = GPUScheduler(q, worker_pool=pool, vram_reserve_mb=256)
    agent.is_running = True
    agent._lease_deadline = float("inf")
    await agent.registry.acquire()
    try:
        yield agent, sample, clock
    finally:
        if agent._prefetch:
            await agent._prefetch
        await agent.registry.release()


@pytest.fixture
async def traffic(mixed_agent, monkeypatch, chaos):
    """Keep admission, actual calls and Redis outcomes in separate ledgers."""
    agent, sample, clock = mixed_agent
    q, pool = agent.queue_manager, agent.worker_pool
    start = datetime.now(timezone.utc)
    accepted, observed, done = {}, {}, {}
    await q.accounting.configure(
        budgets=[dict(scope="cluster", max_queued_jobs=28, max_concurrent_jobs=2)]
    )

    async def execute(wid, items, *, attempts):
        group = set()
        results = []
        for jid, task, value in items:
            row = accepted[jid]
            assert task.deadline == row.deadline and value == row.number
            assert task.model == row.model
            assert {k: getattr(task, k) for k in row.owner} == row.owner
            group.add((row.model, row.user))
            assert attempts[jid] == q.attempt_id(jid) and jid not in observed
            observed[jid] = attempts[jid]
            results.append(
                JobResult(
                    job_id=jid,
                    task_id=task.task_id,
                    worker_id=wid,
                    status=JobStatus.COMPLETED,
                    result_data=value,
                    batch_size=len(items),
                )
            )
        assert len(group) == 1
        return results

    monkeypatch.setattr(pool, "execute_reserved", execute)

    async def scan(step, arrivals):
        if arrivals:
            ids, err = await q.submit_batch([r.submit() for r in arrivals])
            assert err is None and len(set(ids)) == len(arrivals)
            assert accepted.keys().isdisjoint(ids)
            accepted.update(zip(ids, arrivals, strict=True))
        await agent._schedule_iteration()
        if agent._scaling:
            await agent._scaling
        await asyncio.gather(*(f.run for f in agent.running_jobs.values()))
        assert not q._held and not pool.busy_workers and not agent.running_jobs
        assert not await q.db.exists(
            q.running_key,
            q.processing_key,
            f"{q.queue_prefix}:usage",
            f"{q.queue_prefix}:batches:echo",
        )
        finished = [jid for jid in observed if jid not in done]
        for jid, result in zip(finished, await q.get_results(finished), strict=True):
            row = accepted[jid]
            assert result and result.status == JobStatus.COMPLETED
            assert result.result_data == row.number and result.job_id == jid
            assert result.task_id == f"item-{row.number}"
            assert result.attempt_id == observed[jid]
            done[jid] = step
        pending = await q.pending_count()
        assert len(accepted) == pending + len(done)
        chaos.event(
            "scan",
            step=step,
            arriving=[r.number for r in arrivals],
            completed=sorted(accepted[jid].number for jid in finished),
            pending=pending,
            waiting=len(agent._pressure.since),
        )
        return finished

    def probe(number):
        return Request(number, "tiny", 0, start + timedelta(seconds=120))

    await scan(-1, [probe(-1)])
    assert len(done) == 1

    async def finish(jid, count, step, last_arrival):
        assert len(done) == len(accepted) == count - 1
        assert not agent._pressure.since and not agent._pressure.failures
        final = await q.get_result(jid)
        assert not await q.complete_task(
            jid, final.model_copy(update={"result_data": "late"}), attempt=observed[jid]
        )
        assert await q.get_result(jid) == final
        await scan(step + 1, [probe(-2)])
        assert len(accepted) == len(observed) == len(done) == count
        assert await q.ownership(list(accepted)) == [r.owner for r in accepted.values()]
        for job in accepted:
            events = [event["status"] for event in await q.get_history(job)]
            assert events == ["queued", "running", "completed"]
        status = await q.accounting.status()
        balance = status["balances"]["cluster"]
        assert not status["pending_repairs"]
        assert not balance.get("queued") and not balance.get("running")
        chaos.event(
            "recovered",
            accepted=len(accepted),
            completed=len(done),
            attempts=len(observed),
            oldest_heavy_scans=done[jid],
            tail_scans=step - last_arrival,
            late_rejected=True,
        )

    return SimpleNamespace(
        scan=scan,
        finish=finish,
        agent=agent,
        sample=sample,
        clock=clock,
        start=start,
        accepted=accepted,
        observed=observed,
        done=done,
    )


@pytest.mark.integration
@pytest.mark.parametrize("case", ["control", "a", "b", "ab"])
async def test_mixed_pressure(traffic, chaos, case):
    """Restore exactly 64 MiB after six scheduling passes with work still arriving."""
    agent, sample, clock = traffic.agent, traffic.sample, traffic.clock
    accepted, observed, done = traffic.accepted, traffic.observed, traffic.done
    pressure, steady = case in ("a", "ab"), case in ("b", "ab")
    start = traffic.start
    trace = list(_trace(chaos.seed, start))
    if pressure:
        sample.memory_free -= 64
    chaos.event(
        "inputs",
        free_mb=sample.memory_free,
        steady=steady,
        trace=[
            [t, r.number, r.model, r.user, int((r.deadline - start).total_seconds())]
            for t, r in trace
        ],
    )
    last_arrival = 11 if steady else 8
    for step in range(26):
        # Advance only the pressure timer. Redis expiry and job deadlines use
        # their real clocks. One step is one new opportunity to admit a batch.
        clock.now = step * 4
        if step == 6:
            waiting = agent._pressure.since
            age = max((clock.now - since for _, since in waiting.values()), default=0)
            assert age == (24 if pressure else 0)
            chaos.event(
                "window",
                completed=len(done) - 1,
                heavy_wait_s=age,
            )
            sample.memory_free = 2304
        arrivals = [r for t, r in trace if (t if steady else t // 4 * 4) == step]
        finished = await traffic.scan(step, arrivals)
        heavy = [jid for jid, r in accepted.items() if r.model == "large"]
        if pressure and step < 6:
            assert agent._pressure.blocked[0][1] == 64
            assert agent._pressure.since.keys() == set(heavy)
            assert observed.keys().isdisjoint(heavy)
            assert len(finished) == 2
        if step == 6:
            assert done[heavy[0]] == (6 if pressure else 0)
        if step >= last_arrival and len(accepted) == len(done):
            break
    assert done[heavy[1]] < last_arrival
    await traffic.finish(heavy[0], 28, step, last_arrival)


@pytest.mark.integration
@pytest.mark.parametrize("case", ["control", "a", "b", "ab"])
async def test_pressure_then_urgent_arrivals(traffic, monkeypatch, chaos, case):
    """After a missed slot, newer deadlines can bypass the head only until aging."""
    pressure, urgent = case in ("a", "ab"), case in ("b", "ab")
    t = traffic
    q = t.agent.queue_manager
    head = Request(100, "large", 0, t.start + timedelta(seconds=60))
    if pressure:
        t.sample.memory_free -= 64
    await t.scan(0, [head])
    jid = next(j for j, r in t.accepted.items() if r == head)
    if pressure:
        assert jid not in t.observed and t.agent._pressure.blocked[0][1] == 64
    else:
        assert t.done[jid] == 0
    chaos.event("initial_slot", blocked=pressure, free_mb=t.sample.memory_free)
    t.sample.memory_free = 2304
    # Use the actual enqueue stamp to hit the exact boundary, without sleeping
    # or changing Redis leases, monotonic time or the system wall clock.
    queued = float(await q.db.hget(q.job_key(jid), "queued_at"))
    wall = SimpleNamespace(
        time=lambda: queued + t.clock.now,
        monotonic=time.monotonic,
        perf_counter=time.perf_counter,
    )
    monkeypatch.setattr("gpu_utilizer.core.scheduler.time", wall)
    offset = random.Random(chaos.seed).randrange(3)
    for step, age in enumerate((1, 2, 4.999, 5, 5.001, 6), start=1):
        t.clock.now = age
        deadline = t.start + timedelta(seconds=(30 if urgent else 90) + step)
        light = Request(step, "small", (offset + step) % 3, deadline)
        finished = await t.scan(step, [light])
        assert len(finished) == 1
        if pressure and urgent and age < 5:
            assert jid not in t.observed and t.accepted[finished[0]] == light
        if age == 5:
            assert t.done[jid] == (4 if urgent and pressure else int(pressure))
            chaos.event("aging", urgent=urgent, age_ms=5000, head_pass=t.done[jid])
    if len(t.done) < len(t.accepted):
        step += 1
        await t.scan(step, [])
    await t.finish(jid, 9, step, 6)
