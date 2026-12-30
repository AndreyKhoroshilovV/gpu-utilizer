"""Inject a Redis restart and missing claim reply in a private local instance."""

from __future__ import annotations

import asyncio
import json
import tempfile
from pathlib import Path
from unittest.mock import patch

from gpu_utilizer.core.queue_manager import QueueManager
from gpu_utilizer.models.task import GPUTask, JobResult, JobStatus
from scripts.load_redis import PrivateRedis


async def run() -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        service = PrivateRedis(Path(tmp))
        await service.start()
        a, b = (
            QueueManager(
                redis_url=service.url,
                namespace="recovery",
                lease_ttl=1,
                reap_interval=60,
                accounting_enabled=True,
            )
            for _ in range(2)
        )
        try:
            await a.connect()
            await b.connect()
            t = GPUTask(
                model="test", handler="echo", retry_strategy="immediate", max_retries=2
            )
            jid = await a.submit_task(t, 17)
            claim = a._run_batch

            async def disconnect(*args, **kwargs):
                rows = await claim(*args, **kwargs)
                assert rows and rows[0]
                raise ConnectionResetError(
                    "Injected loss of a successful Redis response"
                )

            with patch.object(a, "_run_batch", disconnect):
                try:
                    await a.claim_task(jid, "vanished")
                except ConnectionResetError:
                    pass
                else:
                    raise AssertionError("Expected the reply to be lost")
            token = await b.db.hget(b.job_key(jid), "attempt")
            assert isinstance(token, bytes) and a.attempt_id(jid) is None
            await a.disconnect()
            # SAVE applies only to the loopback child started by this script.
            await b.db.execute_command("SAVE")
            assert (Path(tmp) / "snapshot.rdb").is_file()
            service.stop()
            await asyncio.sleep(1.05)
            await service.start()
            # Exercise reconnection and NOSCRIPT recovery on the surviving client.
            assert await b.reap_expired() == 1
            assert await b.peek_tasks()
            current = await b.claim_task(jid, "replacement")
            assert current and current[2] == 17
            r = JobResult(
                job_id=jid,
                task_id=t.task_id,
                status=JobStatus.COMPLETED,
                result_data=17,
            )
            await a.connect()
            assert not await a.complete_task(jid, r, attempt=token.decode())
            fresh = b.attempt_id(jid)
            assert fresh and fresh != token.decode()
            assert await b.complete_task(jid, r, attempt=fresh)
            assert not await b.complete_task(jid, r, attempt=fresh)
            result = await a.get_result(jid)
            assert result and result.result_data == 17
            totals = (await a.accounting.usage())["totals"]
            assert totals["completed"] == 1 and len(await a.accounting.events()) == 2
            return dict(
                recovered=1,
                events=2,
                completed=1,
                stale_rejected=True,
                duplicate_rejected=True,
            )
        finally:
            await asyncio.gather(a.disconnect(), b.disconnect())
            service.stop()


if __name__ == "__main__":
    print(json.dumps(asyncio.run(asyncio.wait_for(run(), 60))))
