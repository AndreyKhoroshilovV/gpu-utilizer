"""Compare direct CPU inference to local handles and the full Redis/IPC result path."""

import asyncio
import runpy
from collections import Counter, defaultdict
from concurrent.futures import CancelledError
from pathlib import Path
from uuid import uuid4

import pytest

from gpu_utilizer import handlers, local
from gpu_utilizer.core.scheduler import GPUScheduler
from gpu_utilizer.local_tuning import Device
from gpu_utilizer.models.task import GPUTask, JobStatus
from gpu_utilizer.workers.worker_pool import WorkerPool

HANDLERS = Path(__file__).with_name("audit_differential_handlers.py")
ROWS = [[1, 0, 3], [2, -3, 5], [5, 1, -2], [4, -2, 4], [9, 3, 1]]
VARIANTS = [("v1", "fp32"), ("v2", "fp32"), ("v2", "fp16"), ("v1", "fp16")]


@pytest.fixture(scope="module")
def oracle():
    """Unbatched FP64 evaluation, independent of all loader and cache code."""
    torch = pytest.importorskip("torch")
    outputs = {}
    for version, weights in (
        ("v1", [[2, -1, 3], [1, 4, 2]]),
        ("v2", [[-2, 1, -3], [-1, -4, -2]]),
    ):
        model = torch.nn.Linear(3, 2, dtype=torch.float64, device="cpu")
        with torch.no_grad():
            model.weight.copy_(torch.tensor(weights))
            model.bias.copy_(torch.tensor([7, -5]))
            outputs[version] = [
                model(torch.tensor(x, dtype=torch.float64)).tolist() for x in ROWS
            ]
    assert len({tuple(v) for rows in outputs.values() for v in rows}) == 2 * len(ROWS)
    return outputs


def _compare(actual, expected):
    import torch

    # All products and partial sums are small integers exactly representable
    # even in FP16. Reject non-finite values before comparing the entire tensor.
    observed = torch.tensor(actual, dtype=torch.float64)
    assert torch.isfinite(observed).all()
    torch.testing.assert_close(
        observed, torch.tensor(expected, dtype=torch.float64), rtol=0, atol=0
    )


@pytest.mark.parametrize("damage", ["swapped", "stale", "nan", "inf", "-inf"])
def test_oracle_detects_same_shape_corruption(oracle, damage):
    expected = oracle["v2"]
    actual = [row.copy() for row in expected]
    if damage == "swapped":
        actual[0], actual[1] = actual[1], actual[0]
    elif damage == "stale":
        actual[2] = oracle["v1"][2]
    else:
        actual[2][1] = float(damage)
    with pytest.raises(AssertionError):
        _compare(actual, expected)


@pytest.fixture
def local_queue(monkeypatch, oracle):
    local.shutdown()
    monkeypatch.setattr(handlers, "_REGISTRY", handlers._REGISTRY.copy())
    monkeypatch.setattr(handlers, "_OPTIONS", handlers._OPTIONS.copy())
    monkeypatch.setattr(local, "discover_devices", lambda: [Device()])
    module = runpy.run_path(str(HANDLERS))
    try:
        yield module
    finally:
        module["resume"].set()
        local.shutdown()


def _verify(result, job, task, owner, version, precision, size, lane, width, expected):
    assert result and result.status == JobStatus.COMPLETED, result
    assert (result.job_id, result.task_id, result.batch_size) == (job, task, size)
    data = result.result_data
    assert (data["job"], data["task"], data["owner"]) == (job, task, owner)
    assert (data["version"], data["dtype"]) == (version, "torch.float" + precision[2:])
    assert (data["lane"], data["width"]) == (lane, width)
    _compare(data["values"], expected)


def test_local_job_identity_and_order(local_queue, oracle):
    name = "differential.user.16"
    for version, precision in VARIANTS:
        for batched in (False, True):
            options = {
                "version": version,
                "tags": {"precision": precision},
                "allow_batching": batched,
            }
            jobs = local.submit(name, ROWS, options, group=True)
            size = len(ROWS) if batched else 1
            assert len({j.job_id for j in jobs}) == len(ROWS)
            _compare([item["values"] for item in jobs.get(5)], oracle[version])
            for i, job in enumerate(jobs):
                _verify(
                    job.result(5),
                    job.job_id,
                    job.job_id,
                    [None] * 4,
                    version,
                    precision,
                    size,
                    i if batched else 0,
                    size,
                    oracle[version][i],
                )


@pytest.mark.parametrize("cancel", [0, 2, 4])
def test_local_cancellation_compacts_only_the_queued_batch(local_queue, oracle, cancel):
    name = "differential.user.16"
    blocker = local.submit(
        name,
        ROWS[:1],
        {"version": "v1", "tags": {"precision": "fp32", "pause": "yes"}},
        group=False,
    )
    assert local_queue["entered"].wait(5)
    assert not blocker.cancel()
    jobs = local.submit(
        name, ROWS, {"version": "v1", "tags": {"precision": "fp32"}}, group=True
    )
    assert jobs[cancel].cancel()
    local_queue["resume"].set()
    _compare(blocker.get(5)["values"], oracle["v1"][0])
    with pytest.raises(CancelledError):
        jobs[cancel].get(5)
    for i, job in enumerate(jobs):
        if i != cancel:
            _verify(
                job.result(5),
                job.job_id,
                job.job_id,
                [None] * 4,
                "v1",
                "fp32",
                4,
                i - int(i > cancel),
                4,
                oracle["v1"][i],
            )


@pytest.mark.integration
async def test_server_result_routing_across_owners_versions_and_cancellation(
    scheduler_queue, monkeypatch, oracle
):
    q = scheduler_queue
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "-1")
    monkeypatch.syspath_prepend(str(HANDLERS.parent))
    monkeypatch.setattr("gpu_utilizer.workers.gpu_worker.PYNVML_AVAILABLE", False)
    monkeypatch.setattr(
        "gpu_utilizer.core.agent_registry._device_keys", lambda _: [uuid4().hex]
    )
    pool = WorkerPool(
        [0], max_workers=1, auto_scaling=False, handler_modules=[HANDLERS.stem]
    )
    scheduler = GPUScheduler(q, pool, auto_scaling=False)
    groups = defaultdict(list)
    expected = {}
    before_send = set()
    after_compute = set()
    observed_attempts = {}
    physical = []

    async def submit(
        label,
        scope,
        width,
        version,
        precision,
        owners,
        *,
        single=False,
        cancel=None,
        early=False,
    ):
        for i, (tenant, team, project, user) in enumerate(owners):
            task = GPUTask(
                model="differential",
                handler=f"differential.{scope}.{width}",
                batch_key=label,
                version=version,
                tags={"precision": precision},
                memory_estimate=1,
                allow_batching=not single,
                max_retries=0,
                tenant_id=tenant,
                team_id=team,
                project_id=project,
                user_id=user,
            )
            jid = await q.submit_task(task, ROWS[i])
            depth = {"user": 4, "project": 3, "team": 2, "shared": 1}[scope]
            key = (
                label,
                version,
                precision,
                tuple(owners[i][:depth]),
                i if single else None,
            )
            expected[jid] = (task, i, owners[i], width, key)
            if i == cancel:
                (before_send if early else after_compute).add(jid)
                if early:
                    continue
            groups[key].append(jid)

    users = [["a", "team", "p", str(i % 2)] for i in range(len(ROWS))]
    for version, precision in VARIANTS:
        for mode, width in (("single", 16), ("batch", 16), ("micro", 2)):
            await submit(
                mode,
                "project",
                width,
                version,
                precision,
                users,
                single=mode == "single",
            )
    owners = [
        users[0],
        users[1],
        ["a", "team", "q", "0"],
        ["a", "other", "p", "0"],
        ["b", "team", "p", "0"],
    ]
    for scope in ("user", "project", "team", "shared"):
        await submit(scope, scope, 2, "v2", "fp32", owners)
    for scope in ("user", "shared"):
        for index in (0, 2, 4):
            for early in (True, False):
                await submit(
                    f"cancel-{scope}-{index}-{early}",
                    scope,
                    2,
                    "v1",
                    "fp16",
                    users if scope == "shared" else [users[0]] * 5,
                    cancel=index,
                    early=early,
                )

    execute = pool.execute_reserved
    verify_leases = q.lost_attempts

    async def preflight(attempts, **options):
        # Simulate another client cancelling after claim, before IPC.
        for jid in before_send.intersection(attempts):
            assert await q.cancel_job(jid)
        return await verify_leases(attempts, **options)

    async def before_commit(wid, items, *, attempts):
        physical.append(tuple(jid for jid, _, _ in items))
        observed_attempts.update(attempts)
        replies = await execute(wid, items, attempts=attempts)
        # All rows have actually run. Cancel before the scheduler commits any output.
        for jid in after_compute.intersection(attempts):
            assert await scheduler.cancel_job(jid)
        return replies

    monkeypatch.setattr(q, "lost_attempts", preflight)
    monkeypatch.setattr(pool, "execute_reserved", before_commit)
    try:
        await scheduler.start()
        ids = list(reversed(expected))
        observed = []
        async with asyncio.timeout(30):
            async for page in q.watch_results(ids):
                observed.extend(r.job_id for r in page)
        assert Counter(observed) == Counter(ids)
        results = await q.get_results(ids)
        assert Counter(physical) == Counter(tuple(batch) for batch in groups.values())
        assert set(observed_attempts) == set(ids) - before_send
        for jid, result in zip(ids, results, strict=True):
            task, i, owner, width, key = expected[jid]
            assert result and (result.job_id, result.task_id) == (jid, task.task_id)
            if jid in before_send or jid in after_compute:
                assert (
                    result.status == JobStatus.CANCELLED
                    and result.result_data is None
                    and result.result_url is None
                )
                continue
            assert (
                result.attempt_id == observed_attempts[jid] and not result.retry_count
            )
            batch = groups[key]
            chunk, lane = divmod(batch.index(jid), width)
            _verify(
                result,
                jid,
                task.task_id,
                owner,
                task.version,
                task.precision,
                len(batch),
                lane,
                min(width, len(batch) - chunk * width),
                oracle[task.version][i],
            )
    finally:
        await scheduler.stop()
