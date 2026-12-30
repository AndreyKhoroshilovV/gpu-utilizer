"""Opt-in proof of routing across two operator-supplied physical GPU hosts."""

import asyncio
import json
import os
from datetime import datetime, timedelta, timezone
from uuid import uuid4

import pytest

from gpu_utilizer import GPUTask, GPUUtilizer


def _routes(agents: list[dict], expected: dict[str, str]) -> dict[str, dict]:
    """Fail before submitting if the inventory cannot prove distinct destinations."""
    if len(expected) != 2 or len(set(expected.values())) != 2:
        raise ValueError("Provide two different server IDs and two dedicated queues")
    routes = {}
    for server_id, queue in expected.items():
        if not server_id or not queue:
            raise ValueError("Server and queue names must be nonempty")
        destinations = [
            (agent, d)
            for agent in agents
            for d in agent.get("inventory", [])
            if "echo" in d["handlers"]
            and (d.get("queues") is None or queue in d["queues"])
        ]
        if not destinations or any(
            agent.get("server_id") != server_id or d["server_id"] != server_id
            for agent, d in destinations
        ):
            raise ValueError(f"{queue} must be served exclusively by {server_id}")
        workers = {}
        for agent, d in destinations:
            if d["state"] not in ("idle", "active") or not d["telemetry_ok"]:
                continue
            if not d["device_uuid"].startswith("GPU-") or not agent.get("hostname"):
                raise ValueError("A hardware GPU UUID and hostname are required")
            for worker in agent["workers"]:
                if d["gpu_id"] in worker["gpu_ids"]:
                    workers[worker["worker_id"]] = {
                        "agent_id": agent["agent_id"],
                        "server_id": server_id,
                        "hostname": agent["hostname"],
                        "device_uuid": d["device_uuid"],
                    }
        if not workers:
            raise ValueError(f"No live worker for {queue} on {server_id}")
        routes[queue] = workers
    left, right = routes.values()
    if left.keys() & right.keys():
        raise ValueError("Worker IDs overlap")
    for key in ("agent_id", "hostname", "device_uuid"):
        if {v[key] for v in left.values()} & {v[key] for v in right.values()}:
            raise ValueError(f"Both routes report the same {key}")
    return routes


def test_route_checks_reject_duplicate_physical_devices_and_shared_queues():
    def agent(name):
        return {
            "server_id": name,
            "agent_id": name,
            "hostname": name,
            "inventory": [
                {
                    "server_id": name,
                    "device_uuid": "GPU-" + name,
                    "gpu_id": 0,
                    "handlers": ["echo"],
                    "queues": [name],
                    "state": "idle",
                    "telemetry_ok": True,
                }
            ],
            "workers": [{"worker_id": name, "gpu_ids": [0]}],
        }

    expected = {"a": "a", "b": "b"}
    assert set(_routes([agent("a"), agent("b")], expected)) == {"a", "b"}
    for field, value in (
        ("device_uuid", "GPU-a"),
        ("queues", None),
        ("telemetry_ok", False),
    ):
        other = agent("b")
        other["inventory"][0][field] = value
        with pytest.raises(ValueError):
            _routes([agent("a"), other], expected)
    with pytest.raises(ValueError, match="hostname"):
        _routes([agent("a"), {**agent("b"), "hostname": "a"}], expected)


@pytest.mark.integration
@pytest.mark.skipif(
    not os.environ.get("GPU_UTILIZER_TEST_CLUSTER_URL"),
    reason="Two preconfigured physical GPU hosts are required",
)
async def test_two_physical_servers_execute_control_jobs():
    """Submit exactly one CPU echo to each existing server. Never provision resources."""
    url = os.environ["GPU_UTILIZER_TEST_CLUSTER_URL"]
    expected = json.loads(os.environ["GPU_UTILIZER_TEST_CLUSTER_SERVERS"])
    admin = os.environ["GPU_UTILIZER_TEST_CLUSTER_ADMIN_KEY"]
    token = os.environ.get("GPU_UTILIZER_TEST_CLUSTER_JOB_KEY") or admin
    project = os.environ.get("GPU_UTILIZER_TEST_CLUSTER_PROJECT")
    async with (
        asyncio.timeout(60),
        GPUUtilizer(url, api_key=admin, timeout=8) as operator,
        GPUUtilizer(url, api_key=token, project_id=project, timeout=8) as client,
    ):
        routes = _routes((await operator.cluster("agents"))["agents"], expected)
        probes = {}
        completed = []
        try:
            for queue in routes:
                nonce = uuid4().hex
                task = GPUTask(
                    handler="echo",
                    model="echo",
                    queue=queue,
                    memory_estimate=0,
                    allow_batching=False,
                    max_retries=0,
                    timeout=10,
                    deadline=datetime.now(timezone.utc) + timedelta(seconds=40),
                )
                jid = await client.submit(task, nonce)
                probes[jid] = (queue, nonce)
            results = await client.wait_for_results(list(probes), timeout=35)
            assert len(results) == 2
            for result in results:
                queue, nonce = probes.pop(result.job_id)
                assert result.status == "completed" and result.worker_id
                assert result.result_data == {
                    "echo": nonce,
                    "job_id": result.job_id,
                    "worker_id": result.worker_id,
                }
                destination = routes[queue][result.worker_id]
                completed.append(
                    {
                        "job_id": result.job_id,
                        "worker_id": result.worker_id,
                        **destination,
                    }
                )
            assert {row["server_id"] for row in completed} == set(expected)
            print(json.dumps(completed, indent=2))
        finally:
            if probes:
                await asyncio.gather(
                    *(client.cancel_job(jid) for jid in probes), return_exceptions=True
                )
