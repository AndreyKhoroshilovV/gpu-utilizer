"""Audit rental reconciliation on an isolated Redis including the idle bucket."""

from __future__ import annotations

import asyncio
import sys
import tempfile
from pathlib import Path

from gpu_utilizer import GPUTask, JobResult, JobStatus
from gpu_utilizer.core.queue_manager import QueueManager
from scripts.load_redis import PrivateRedis
from scripts.night_data import dump


async def accounting(url):
    q = QueueManager(
        redis_url=url, namespace="private:accounting", accounting_enabled=True
    )
    await q.connect()
    try:
        device: dict = dict(
            device_uuid="private-example",
            agent_id="local",
            server_id="stand",
            hourly_rate=0.5,
        )
        await q.accounting.configure(enabled=True)
        assert await q.accounting.heartbeat(**device)
        await asyncio.sleep(0.2)
        jobs = [GPUTask(model="test", handler="echo", user_id=u) for u in ("1", "2")]
        ids, err = await q.submit_batch([(task, None) for task in jobs])
        assert (
            not err
            and len(
                await q.claim_tasks(
                    ids,
                    "local",
                    placement=dict(**device, estimated_seconds=0.3, reserved_mb=32),
                )
            )
            == 2
        )
        await asyncio.sleep(0.3)
        responses = [
            (
                jid,
                JobResult(
                    job_id=jid,
                    task_id=task.task_id,
                    status=JobStatus.COMPLETED,
                    execution_time=0.3,
                    gpu_seconds=0.2,
                ),
                q.attempt_id(jid) or "",
            )
            for task, jid in zip(jobs, ids, strict=True)
        ]
        assert await q.complete_tasks(responses) == [True, True]
        assert await q.complete_tasks(responses) == [False, False]
        usage = await q.accounting.usage(by="user")
        totals = usage["totals"]
        by_device = await q.accounting.usage(by="gpu")
        owners = [row for row in usage["rows"] if row["value"] in ("1", "2")]
        assert len(owners) == 2
        allocated = sum(row["allocated_cost_usd"] for row in owners)
        assert abs(allocated - totals["allocated_cost_usd"]) < 1e-8
        assert abs(totals["gpu_seconds"] - 0.2) < 1e-7
        assert totals["completed"] == 2 and totals["batches"] == 1
        assert (
            abs(by_device["totals"]["rental_cost_usd"] - totals["rental_cost_usd"])
            < 1e-8
        )
        balance = totals["rental_cost_usd"] - allocated - totals["unallocated_cost_usd"]
        return dict(
            rent_per_hour_usd=0.5,
            owner_sum=allocated,
            users=owners,
            node=by_device,
            by_user=usage,
            balance_usd=balance,
            duplicate_rejected=True,
            totals=totals,
            source="Private Redis, hypothetical tariff. Two logical jobs, one synthetic 200 ms GPU interval.",
        )
    finally:
        await q.disconnect()


async def verify(path):
    with tempfile.TemporaryDirectory() as tmp:
        service = PrivateRedis(Path(tmp))
        try:
            await service.start()
            a = await accounting(service.url)
            assert abs(a["balance_usd"]) < 1e-8
            dump(path, a)
        finally:
            service.stop()


if __name__ == "__main__":
    asyncio.run(verify(Path(sys.argv[1])))
