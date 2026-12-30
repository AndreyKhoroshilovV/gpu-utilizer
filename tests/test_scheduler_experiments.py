"""Protect the benchmark denominators, routing controls and pairing."""

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from gpu_utilizer.models.task import JobResult, JobStatus
from scripts.fleet_agents import inventory
from scripts.fleet_analysis import arrivals, compare, summarize
from scripts.fleet_benchmark import drive, unavailable
from scripts.fleet_hosts import Remote
from scripts.scheduler_pairs import interval
from scripts.scheduler_profile import Profile


def test_historic_users_and_shift_preserve_inputs():
    base = arrivals(1000, 0, "mixed", True, 0)
    assert len({x["user"] for x in base}) == 1000
    assert [sum(x["k"] == i for x in base) for i in range(4)] == [400, 300, 200, 100]
    shift = arrivals(1000, 10, "shift", True, 0)
    assert shift[-1]["t_planned"] == 99.9
    for old, new in zip(base, shift, strict=True):
        assert all(
            old[k] == new[k] for k in ("user", "team", "project", "variant", "priority")
        )
    for i, k in enumerate([0, 2, 3, 1], 1):
        assert sum(r["k"] == k for r in shift[i * 200 : (i + 1) * 200]) >= 150


def test_no_loss_erasure_on_timeout_or_rejection():
    rows = arrivals(100, 10, "homogeneous", False, 20, True)
    for r in rows[:90]:
        r.update(status="ok", received=r["t_planned"] + 0.02, agent="one")
    for r in rows[90:95]:
        r.update(status="rejected")
    report = summarize(rows, 10, 10, False)
    assert report["goodput"] == 9 and report["timely_fraction"] == 0.9
    assert report["share"] == {"one": 0.9}
    assert report["owed"]["at_end"] == 10 and not report["stable"]
    assert report["outcomes"] == {"ok": 90, "missing": 5, "rejected": 5}
    assert sum(r["planned"] for r in report["tenants"].values()) == 100


async def test_partial_submission_checks_identity_and_keeps_remainder():
    work = arrivals(4, 0, "homogeneous", False, 20)

    async def watch(ids):
        assert ids == ["a", "b"]
        yield [
            JobResult(
                job_id=jid,
                task_id=work[i]["task"],
                status=JobStatus.COMPLETED,
                worker_id="w",
                result_data=[jid, "w", i, 0],
            )
            for i, jid in enumerate(ids)
        ]

    client = SimpleNamespace(
        q=True,
        submit=AsyncMock(return_value=["a", "b"]),
        watch=watch,
        owner=lambda _: "one",
    )
    await drive(client, work, False, 0, 1)
    assert [x["status"] for x in work] == ["ok", "invalid", "rejected", "rejected"]


def test_heterogeneous_scaling_and_nonmonotonic_capacity():
    rows = [dict(agents=n, jobs_s=100, rate=0, status="PASS") for n in (1, 2)]
    rows.extend(
        dict(agents=2, rate=r, stable=ok)
        for r, ok in [(25, True), (50, False), (75, True)]
    )
    report = compare(
        rows,
        1,
        {
            "1": {"fixed_jobs_s": [100]},
            "2": {"fixed_jobs_s": [100, 25], "stable_tested_rate": [20, 30]},
        },
    )
    assert report[2]["fixed_jobs_s_vs_sum"] == 0.8
    assert report[2]["stable_tested_rate"] == 25
    assert report[2]["stable_tested_rate_vs_sum"] == 0.5
    assert "fixed_jobs_s_efficiency" not in report[2]
    assert compare(rows, 2)[2]["fixed_jobs_s"] is None
    with pytest.raises(ValueError):
        compare(rows, 1, {})


def test_device_registry_and_required_lab_opt_in(monkeypatch):
    def item(name):
        return dict(
            agent_id=name,
            server_id=name,
            inventory=[
                dict(
                    server_id=name,
                    agent_id=name,
                    device_uuid="GPU-" + name,
                    telemetry_ok=True,
                )
            ],
        )

    assert inventory([item("a"), item("b")], 2, True) == {"a", "b"}
    other = item("b")
    other["inventory"][0]["device_uuid"] = "GPU-a"
    with pytest.raises(ValueError):
        inventory([item("a"), other], 2, True)
    args = SimpleNamespace(level="hosts", isolated_hosts=False, start="warm")
    for k in ("URL", "SERVERS", "ADMIN_KEY"):
        monkeypatch.setenv(
            "GPU_UTILIZER_TEST_CLUSTER_" + k, json.dumps({"a": "one", "b": "two"})
        )
    assert "opt-in" in unavailable(args, 2, [])
    args.isolated_hosts = True
    assert unavailable(args, 2, []) is None
    assert unavailable(args, 4, [])
    args.level = "gpu"
    assert unavailable(args, 2, ["gpu0"])


def test_paired_statistics_and_overlapping_delivery():
    # A slow outlier must not count as a second independent block.
    assert interval([10] * 7 + [90], samples=1000)["median_pct"] == 10
    assert interval([]) is None
    profile = Profile()
    profile.deliveries(
        {
            "first": (6_000_000, 1_000_000, 2_000_000),
            "second": (8_000_000, 4_000_000, 5_000_000),
        },
        {"first": (3_000_000, 7_000_000), "second": (6_000_000, 9_000_000)},
    )
    assert profile.stages["handler_gap"].summary()["mean"] == 2
    assert profile.queue["commit_reply_to_delivery"].summary()["mean"] == -1


async def test_remote_controls_validate_identity_across_pairs():
    agents: list[dict] = [
        dict(
            agent_id=k,
            server_id=k,
            hostname=k,
            workers=[],
            inventory=[
                dict(
                    agent_id=k,
                    server_id=k,
                    device_uuid="GPU-" + k,
                    telemetry_ok=True,
                    queues=["shared", "q" + k],
                )
            ],
            scaling=dict(auto_scaling_enabled=False),
            metrics=dict(cluster=dict(metrics={}, known_agents=4)),
        )
        for k in "abcd"
    ]
    admin = SimpleNamespace(cluster=AsyncMock(return_value=dict(agents=agents)))
    client = Remote(None, admin, {k: "q" + k for k in "abcd"}, False, False)
    assert len(await client.snapshots()) == 4
    agents[2]["hostname"] = "a"
    with pytest.raises(RuntimeError, match="hostnames"):
        await client.snapshots()
    agents[2]["hostname"] = "c"
    agents[2]["inventory"][0]["queues"].append("qb")
    with pytest.raises(RuntimeError, match="exclusive"):
        await client.snapshots()
