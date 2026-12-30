"""Independent scheduling, batch identity and latency budget invariants."""

from collections import Counter, defaultdict
from types import SimpleNamespace
from unittest.mock import patch

import fakeredis
import pytest
from hypothesis import example, given
from hypothesis import strategies as st

from gpu_utilizer.core.admission import Placement, batch_groups, compatible
from gpu_utilizer.core.objectives import Objectives, required_request_count
from gpu_utilizer.core.placement import PROTOCOL, DeviceIndex, signature
from gpu_utilizer.core.prediction import ResourcePredictor, workload_key
from gpu_utilizer.core.queue_manager import QueueManager
from gpu_utilizer.core.scheduler import GPUScheduler
from gpu_utilizer.models.task import GPUTask, JobResult, JobStatus, Priority


def _request(**opts):
    return GPUTask(
        handler="infer", model="model", memory_estimate=100, model_memory_mb=400, **opts
    )


def _device(task, *, agent="peer", delay=300, restore=60, ms=100, rate=3600, free=500):
    variant = dict(
        name=task.model, version=task.version, precision=task.precision, memory_mb=400
    )
    return dict(
        agent_id=agent,
        device_uuid="device-" + agent,
        gpu_id=0,
        protocol=PROTOCOL,
        updated_at=1000.0,
        state="active",
        telemetry_ok=True,
        handlers=["infer"],
        free_slots=1,
        memory_free=free,
        hourly_rate=rate,
        limits={"infer": {"max_batch_size": 4}},
        estimates={
            signature(workload_key(task)): dict(
                samples=8, restore_ms=restore, times={str(i): ms for i in range(1, 5)}
            )
        },
        models=[
            dict(variant, worker_id="busy", available_ms=delay),
            dict(variant, worker_id="free", available_ms=0, on_cpu=True),
        ],
    )


def test_deadline_precedes_price_between_replicas_on_one_device():
    task = _request()
    index = DeviceIndex()
    index.update([_device(task)])
    # One restored item finishes at 160 ms, four resident ones at 400 ms.
    # The resident copy is cheaper per item, but cannot meet a 200 ms deadline.
    assert index.select(task, 4, "cost", now=1000).offers[0].predicted_ms == 400
    winner = index.select(task, 4, "cost", remaining_ms=200, now=1000).offers[0]
    assert winner.predicted_ms == 160
    assert winner.restore and winner.width == 1
    assert (
        index.select(task, 4, "cost", remaining_ms=400, now=1000).offers[0].predicted_ms
        == 400
    )


def test_cost_cap_keeps_a_feasible_sibling_on_the_same_device():
    task = _request()
    index = DeviceIndex()
    index.update([_device(task)])
    assert index.select(task, 4, "latency", now=1000).offers[0].cost == pytest.approx(
        0.16
    )
    result = index.select(task, 4, "latency", cost_limit=0.11, now=1000)
    assert result.offers, result.explain()
    assert result.offers[0].cost == pytest.approx(0.1)
    assert not index.select(task, 4, "latency", cost_limit=0.09, now=1000).offers


@given(
    delay=st.integers(1, 5000),
    restore=st.integers(1, 1000),
    free=st.sampled_from([400, 500, 600, 700, 800]),
    count=st.integers(1, 6),
    price=st.integers(0, 100),
    peer_ms=st.integers(1, 700),
)
@example(delay=300, restore=60, free=500, count=1, price=99, peer_ms=250)
def test_latency_is_independent_of_tariffs_and_candidate_order(
    delay, restore, free, count, price, peer_ms
):
    task = _request()
    primary = _device(
        task, agent="a", delay=delay, restore=restore, free=free, rate=price
    )
    peer = _device(task, agent="b", ms=peer_ms, free=800, rate=100 - price)
    peer["models"] = [dict(peer["models"][0], available_ms=0)]
    # Each duration is measured at every width, allowing an exhaustive oracle.
    feasible = set()
    for n in range(1, min(4, count) + 1):
        feasible.add((peer_ms, "b", n))
        if 100 * n <= free:
            feasible.add((delay + 100, "a", n))
        if 100 * n + 400 <= free:
            feasible.add((restore + 100, "a", n))
    expected = min(ms for ms, _, _ in feasible)
    for reverse in (False, True):
        if reverse:
            primary["models"].reverse()
        index = DeviceIndex()
        index.update([peer, primary] if reverse else [primary, peer])
        winner = index.select(task, count, "latency", now=1000).offers[0]
        assert (winner.predicted_ms, winner.agent_id, winner.width) in feasible
        assert winner.predicted_ms == expected


@given(
    order=st.permutations([("z", "0"), ("a", "2"), ("a", "1")]), rate=st.integers(1, 50)
)
def test_equal_offers_use_agent_then_device_id(order, rate):
    task = _request()
    index = DeviceIndex()
    index.update(
        [
            dict(_device(task, agent=name, rate=rate), device_uuid=uuid)
            for name, uuid in order
        ]
    )
    for policy in ("latency", "cost", "throughput"):
        offers = index.select(task, 1, policy, now=1000).offers
        assert [(o.agent_id, o.device_uuid) for o in offers] == sorted(order)


@given(queue_ms=st.integers(1, 500), delay=st.integers(1, 400), age=st.integers(0, 3))
@example(queue_ms=5, delay=300, age=0)
@example(queue_ms=5, delay=1, age=0)
@example(queue_ms=100, delay=300, age=0)
@example(queue_ms=75, delay=40, age=0)
@example(queue_ms=76, delay=40, age=0)
def test_remote_grace_respects_queue_budget_without_charging_execution(
    queue_ms, delay, age
):
    task = _request(max_queue_ms=queue_ms)
    # Exact binary ages avoid conflating queue policy with timestamp rounding.
    object.__setattr__(task, "_enqueued_at", 1000 - age / 8)
    scheduler = GPUScheduler(
        QueueManager(),
        agent_id="local",
        placement_mode="cluster",
        placement_grace_ms=75,
        placement_sample_rate=0,
    )
    cluster = scheduler.cluster
    cluster.distributed = True
    remote = _device(task, delay=delay, ms=800)
    remote["models"] = remote["models"][:1]
    remote["free_slots"] = 0
    cluster.index.update([remote])
    local = Placement("worker", 0, 500, 0, 1, 0, 2000)
    clock = SimpleNamespace(time=lambda: 1000, perf_counter=lambda: 0.0)
    with patch("gpu_utilizer.core.cluster.time", clock):
        routed, wait = cluster.route("job", task, 1, local, cluster.slo.resolve(task))
    if max(delay, 75) + age * 125 >= queue_ms:
        assert routed == local and wait == 0
    else:
        assert routed is None and wait == pytest.approx(0.075)


@pytest.mark.parametrize("queue,execution,target", [(0, 2007, 2007), (0.1, 0.2, 0.3)])
def test_rrc_counts_exact_response_boundary_as_timely(queue, execution, target):
    task = _request(target_p95_ms=target)
    slo = Objectives()
    slo.record(
        task,
        JobResult(
            job_id="j",
            task_id=task.task_id,
            status=JobStatus.COMPLETED,
            queue_time=queue / 1000,
            execution_time=execution / 1000,
        ),
    )
    window = slo.snapshot()["windows"][0]
    assert window["rrc_by_target"]["p95"] == dict(timely=1, required=0)
    assert slo.violations == 0


def test_real_queue_overrun_still_counts_after_roundoff_at_the_limit():
    task = _request(target_p95_ms=3000, max_queue_ms=2007)
    slo = Objectives()
    for i, wait in enumerate((2.007, 2.007001)):
        slo.record(
            task,
            JobResult(
                job_id=str(i),
                task_id=task.task_id,
                status=JobStatus.COMPLETED,
                queue_time=wait,
                execution_time=0.1,
            ),
        )
    (window,) = slo.snapshot()["windows"]
    assert window["queue_misses"] == window["violations"] == 1
    assert window["rrc_by_target"]["p95"] == dict(timely=1, required=18)


@given(
    percent=st.integers(1, 99), hits=st.integers(0, 1024), misses=st.integers(0, 1024)
)
def test_rrc_is_the_smallest_number_of_new_successes(percent, hits, misses):
    n = hits + misses
    k = required_request_count(percent, n, hits)
    assert isinstance(k, int) and k >= 0
    assert (hits + k) * 100 >= percent * (n + k)
    if k:
        assert (hits + k - 1) * 100 < percent * (n + k - 1)


@given(
    invalid=st.one_of(
        st.tuples(st.sampled_from([0, 100]), st.just(1), st.just(1)),
        st.tuples(st.just(95), st.just(1), st.sampled_from([-1, 2])),
    )
)
def test_rrc_rejects_impossible_windows(invalid):
    with pytest.raises(ValueError):
        required_request_count(*invalid)


@given(
    rows=st.lists(
        st.tuples(
            st.sampled_from(["ok", "failed", "yield", "refusal"]),
            st.sampled_from([0, 5, 6]),
            st.sampled_from([0, 5, 10, 20, 50]),
        ),
        min_size=1,
        max_size=30,
    )
)
def test_slo_window_counts_only_terminal_outcomes(rows):
    task = _request(
        max_queue_ms=5, target_p50_ms=10, target_p95_ms=20, target_p99_ms=50
    )
    slo = Objectives()
    terminal = []
    for i, (status, queued, service) in enumerate(rows):
        if status == "refusal":
            slo.refusal(task)
        else:
            outcome = {
                "ok": JobStatus.COMPLETED,
                "failed": JobStatus.FAILED,
                "yield": JobStatus.YIELDED,
            }[status]
            slo.record(
                task,
                JobResult(
                    job_id=str(i),
                    task_id=task.task_id,
                    status=outcome,
                    queue_time=queued / 1000,
                    execution_time=service / 1000,
                ),
            )
        if status != "yield":
            terminal.append((status, queued, service))
    windows = slo.snapshot()["windows"]
    if not terminal:
        assert windows == []
        return
    (window,) = windows
    assert window["samples"] == len(terminal)
    deficits = []
    for p, target in ((50, 10), (95, 20), (99, 50)):
        m = sum(s == "ok" and q <= 5 and q + e <= target for s, q, e in terminal)
        k = 0
        while (m + k) * 100 < p * (len(terminal) + k):
            k += 1
        assert window["rrc_by_target"][f"p{p}"] == {"timely": m, "required": k}
        deficits.append(k)
    assert window["rrc"] == max(deficits)


_OWNER_FIELDS = ("tenant_id", "team_id", "project_id", "user_id")
_SCOPES = st.sampled_from(["user", "project", "team", "shared"])


@given(
    scope=_SCOPES,
    changes=st.lists(
        st.sampled_from(
            [
                "same",
                *_OWNER_FIELDS,
                "version",
                "shape",
                "dtype",
                "precision",
                "priority",
                "queue",
                "batch_key",
                "allow_batching",
                "resume_state",
                "max_queue_ms",
            ]
        ),
        min_size=1,
        max_size=24,
    ),
)
@example(
    scope="shared",
    changes=["team_id", "project_id", "tenant_id", "dtype", "same", "user_id"],
)
@example(
    scope="user",
    changes=["user_id", "same", "user_id", "allow_batching", "resume_state"],
)
def test_batch_partition_matches_owner_and_execution_contract(scope, changes):
    root = _request(
        tenant_id="t",
        team_id="g",
        project_id="p",
        user_id="u",
        tags={
            "dtype": "f32",
            "precision": "fp32",
            "shape": "224",
            "batch_across_users": "true",
        },
    )
    queued = [("0", root)]
    expected = defaultdict(list)
    expected["same"].append("0")
    singletons = []
    required = {"user": 4, "project": 3, "team": 2, "shared": 1}[scope]
    for i, field in enumerate(changes, 1):
        if field in {"shape", "dtype", "precision"}:
            updates = {"tags": {**root.tags, field: "new"}}
        elif field == "same":
            updates = {}
        else:
            updates = {
                field: {
                    "priority": Priority.BATCH,
                    "resume_state": {},
                    "allow_batching": False,
                    "max_queue_ms": 5,
                }.get(field, "other")
            }
        task = GPUTask.model_validate({**root.model_dump(), **updates})
        jid = str(i)
        queued.append((jid, task))
        shared = field == "same" or field in _OWNER_FIELDS[required:]
        assert compatible(root, task, isolation=scope) == shared
        if field in ("allow_batching", "resume_state"):
            singletons.append(jid)
        else:
            expected["same" if shared else field].append(jid)
    groups = batch_groups(queued, {"infer"}, {}, 1000, {"infer": scope})
    assert sorted(map(list, groups.values())) == sorted(expected.values())
    assert Counter(
        singletons + [id_ for group in groups.values() for id_ in group]
    ) == Counter(id_ for id_, _ in queued)


@pytest.mark.parametrize("owners", [1, 16, 255, 256, 257, 1000])
def test_owner_churn_preserves_distinct_shape_observations(owners):
    predictor = ResourcePredictor()
    root = _request()
    for i in range(max(owners, 4)):
        for shape, ms in (("128", 10), ("256", 30)):
            who = f"owner-{i % owners}"
            task = root.model_copy(
                update={**dict.fromkeys(_OWNER_FIELDS, who), "tags": {"shape": shape}}
            )
            predictor.observe(
                0,
                task,
                1,
                JobResult(
                    job_id=str(i),
                    task_id=task.task_id,
                    status=JobStatus.COMPLETED,
                    execution_time=ms / 1000,
                ),
            )
    assert predictor.snapshot()["trained_profiles"] == 2
    restored = ResourcePredictor()
    state = predictor.dump(0)
    assert "owner-" not in state
    assert restored.restore(0, state) == 2
    for shape, ms in (("128", 10), ("256", 30)):
        unseen = _request(tags={"shape": shape}, user_id="unseen")
        assert restored.predict(0, unseen, 1).execution_ms == pytest.approx(ms)


@given(
    limit=st.integers(1, 6),
    reduction=st.integers(0, 6),
    urgent=st.integers(0, 6),
    other_owner=st.booleans(),
)
@example(limit=4, reduction=3, urgent=1, other_owner=True)
async def test_reduced_quota_preserves_existing_leases_and_all_job_ids(
    limit, reduction, urgent, other_owner
):
    q = QueueManager(user_limit=limit)
    q.bind_redis(fakeredis.FakeAsyncRedis())
    try:
        rows = [
            (
                _request(
                    user_id="b" if other_owner and i % 2 else "a",
                    queue="work",
                    priority=Priority.REALTIME if i == urgent else Priority.BATCH,
                ),
                i,
            )
            for i in range(7)
        ]
        ids, error = await q.submit_batch(rows)
        assert not error
        order = [ids[urgent], *(jid for jid in ids if jid != ids[urgent])]
        assert [jid for jid, _ in await q.peek_tasks()] == order
        assert not await q.claim_tasks(order, "wrong", expected_queue="other")
        first = await q.claim_tasks(
            order, "w", max_inflight_jobs=limit, expected_queue="work"
        )
        assert [jid for jid, _, _ in first] == order[:limit]
        tokens = {jid: q.attempt_id(jid) for jid, _, _ in first}
        assert all(tokens.values())
        cap = max(1, limit - reduction)
        pending = order[limit:]
        usage = f"{q.queue_prefix}:usage"
        before = await q.db.hgetall(usage)
        assert not await q.claim_tasks(pending, "second", max_inflight_jobs=cap)
        assert await q.db.hgetall(usage) == before
        assert {jid: q.attempt_id(jid) for jid in tokens} == tokens
        seen = []
        batch = first
        while batch:
            for jid, _, data in batch:
                assert ids[data] == jid
                assert await q.cancel_job(jid)
                seen.append(jid)
            assert not await q.db.exists(usage)
            remaining = order[len(seen) :]
            batch = await q.claim_tasks(
                remaining, "next", max_inflight_jobs=cap, max_concurrent_batches=1
            )
            assert [jid for jid, _, _ in batch] == remaining[:cap]
        assert seen == order and len(set(seen)) == len(ids)
    finally:
        await q.disconnect()
