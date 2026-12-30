"""Reproduce the benchmark's scheduling and fault probes without a GPU."""

import json
from unittest.mock import patch

import fakeredis
import pytest

from scripts import cluster_benchmark as benchmark


def test_selected_topologies_and_reproducible_replay_inputs():
    assert [n for n, _ in benchmark.SIZES] == [1, 2, 8, 32, 128, 512, 1000]
    assert {g for _, g in benchmark.SIZES} == {1, 4, 8}
    profile = benchmark.profile()
    assert profile["engine"] == "pytorch" and profile["mode"] == "single"
    assert profile["service_ms"] > 0
    result = json.loads((benchmark.ROOT / "docs/cluster-scale.json").read_text("utf-8"))
    assert result["replay"] == profile
    assert [(r["agents"], r["gpus_per_agent"]) for r in result["results"]] == list(
        benchmark.SIZES
    )
    for row in result["results"]:
        assert row["devices"] == row["agents"] * row["gpus_per_agent"]
        assert row["faults"]["survivors"] == row["agents"] - 1
        assert row["select_and_claim"]["queue_calls_per_job"] == 1


def test_nearest_rank_percentiles_and_counter_deltas():
    metrics = benchmark.latency([i * 1000 for i in reversed(range(1, 101))])
    assert [metrics[key] for key in ("p50_us", "p95_us", "p99_us")] == [50, 95, 99]
    assert benchmark.delta({"a": 10}, {"a": 45}, {"a": 1}) == {"a": 34}


@pytest.mark.parametrize("count", [1, 2])
async def test_real_claim_lua_rejects_stale_and_duplicate_assignments(count):
    q = benchmark.QueueManager()
    q.bind_redis(fakeredis.FakeAsyncRedis())
    p = benchmark.profile()
    task = benchmark._task(p)
    try:
        with patch(
            "gpu_utilizer.core.agent_registry._device_keys", side_effect=AssertionError
        ):
            agents = await benchmark.register(q, count, 4, p)
        reader = benchmark.AgentRegistry(q, "observer", [])
        index = benchmark.DeviceIndex()
        index.update(await reader.inventory())
        assert len(index.devices) == count * 4
        now = index.devices[-1]["updated_at"]
        for fresh in (True, False):
            benchmark.ranking(index, task, 3, fresh=fresh, as_of=now)
        assert index.counters["cache_hits"] == index.counters["rankings"] == 3
        benchmark.ranking(
            index, task, 20, fresh=False, as_of=now, deadline_ms=p["service_ms"]
        )
        assert index.counters["cache_hits"] == 23
        result = await benchmark.faults(q, reader, agents, task, p, 2)
        assert result["lost_lease_rejected"]
        assert result["conflicts"] == result["stale_rejected"] == 2
        assert (result["release_to_claim_ms"] is None) == (count == 1)
        assert result["survivors"] == count - 1
    finally:
        await q.disconnect()
