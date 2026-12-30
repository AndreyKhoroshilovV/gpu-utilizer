"""Opt-in lab hosts. Verify exclusive physical routes before sending shared work."""

from __future__ import annotations

import asyncio
import json
import os
import sys
from contextlib import asynccontextmanager

from gpu_utilizer.api.client import GPUUtilizer, JobFailed, SubmissionError

from .fleet_agents import counters, inventory
from .fleet_analysis import ROOT


async def preflight(routes):
    pairs = list(routes.items())
    if len(pairs) not in (2, 4) or len(set(routes.values())) != len(routes):
        raise ValueError("Provide 2 or 4 dedicated lab servers with exclusive queues")
    for i in range(0, len(pairs), 2):
        env = {
            **os.environ,
            "GPU_UTILIZER_TEST_CLUSTER_SERVERS": json.dumps(dict(pairs[i : i + 2])),
        }
        env.pop("PYTEST_ADDOPTS", None)
        proc = await asyncio.create_subprocess_exec(
            sys.executable,
            "-B",
            "-m",
            "pytest",
            "-o",
            "addopts=",
            "-q",
            "-p",
            "no:cacheprovider",
            "tests/test_cluster_hosts.py::test_two_physical_servers_execute_control_jobs",
            cwd=ROOT,
            env=env,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
        )
        output, _ = await proc.communicate()
        if proc.returncode or b"1 passed" not in output:
            raise RuntimeError(
                "Physical route check failed or skipped; refusing shared load"
            )


class Remote:
    q = None

    def __init__(self, client, admin, routes, real, auto):
        self.client, self.admin = client, admin
        self.routes = routes
        self.names = [routes[k] for k in sorted(routes)]
        self.owners = {}
        self.real, self.auto = real, auto
        self.inventory = None

    async def snapshots(self):
        agents = (await self.admin.cluster("agents"))["agents"]
        inventory(agents, len(self.names), True)
        machines = {a.get("hostname") for a in agents}
        if not all(machines) or len(machines) != len(self.names):
            raise RuntimeError(
                "Physical controls require distinct hostnames across all pairs"
            )
        found = {}
        layout = {}
        for agent in agents:
            label = self.routes[agent["server_id"]]
            (device,) = agent["inventory"]
            if (
                "shared" not in (device.get("queues") or [])
                or label not in device["queues"]
                or set(device["queues"]) & set(self.names) != {label}
            ):
                raise RuntimeError("Missing shared or non-exclusive control queue")
            if self.real and not {f"night.{i}" for i in range(4)} <= set(
                device["handlers"]
            ):
                raise RuntimeError("Missing offline model deployment")
            if agent["scaling"]["auto_scaling_enabled"] != self.auto:
                raise RuntimeError("Incorrect deployment policy")
            layout[label] = (agent["agent_id"], device["device_uuid"])
            for worker in agent["workers"]:
                if self.owners.setdefault(worker["worker_id"], label) != label:
                    raise RuntimeError("Duplicate worker identity")
            found[label] = counters(agent)
        if self.inventory and self.inventory != layout:
            raise RuntimeError("Fleet changed during the run")
        self.inventory = layout
        return found

    def owner(self, worker):
        return self.owners.get(worker)

    async def submit(self, requests):
        try:
            return await self.client.submit_batch(
                [t for t, _ in requests], [x for _, x in requests]
            )
        except SubmissionError as error:
            return error.accepted

    async def watch(self, ids):
        async def read(jid):
            try:
                return await self.client.wait_for_result(jid, timeout=600)
            except JobFailed as err:
                return err.result

        tasks = [asyncio.create_task(read(jid)) for jid in ids]
        try:
            for task in asyncio.as_completed(tasks):
                result = await task
                if result.worker_id and result.worker_id not in self.owners:
                    await self.snapshots()
                yield [result]
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

    async def monitor(self, stats):
        # The public API cannot independently measure the Redis host's CPU or RTT.
        await asyncio.sleep(0.8)
        await self.snapshots()


@asynccontextmanager
async def hosts(n, real, auto):
    env = os.environ
    routes = json.loads(env["GPU_UTILIZER_TEST_CLUSTER_SERVERS"])
    if n != len(routes):
        raise ValueError(
            "Use exactly the provisioned agents; do not silently include other servers"
        )
    endpoint = env["GPU_UTILIZER_TEST_CLUSTER_URL"]
    secret = env["GPU_UTILIZER_TEST_CLUSTER_ADMIN_KEY"]
    async with (
        GPUUtilizer(endpoint, api_key=secret, timeout=10) as admin,
        GPUUtilizer(
            endpoint,
            api_key=env.get("GPU_UTILIZER_TEST_CLUSTER_JOB_KEY") or secret,
            project_id=env.get("GPU_UTILIZER_TEST_CLUSTER_PROJECT"),
            timeout=10,
        ) as client,
    ):
        remote = Remote(client, admin, routes, real, auto)
        await remote.snapshots()
        await preflight(routes)
        yield remote
