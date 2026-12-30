"""Compare public state transitions in Redis and the local execution engine."""

import json
import os
import threading
from concurrent.futures import CancelledError
from pathlib import Path

import pytest

from gpu_utilizer import gpu, handlers, local
from gpu_utilizer.local_tuning import Device
from tests.stateful_driver import QueueDriver
from tests.stateful_model import JobModel

pytestmark = pytest.mark.integration


@pytest.fixture
def driver_history(request):
    """Keep only public outcomes and ordinal identifiers for replay."""
    trace = os.getenv("GPU_UTILIZER_DRIVER_TRACE")
    destination = Path(trace).resolve() if trace else None
    steps = []
    yield steps
    if destination:
        with destination.open("a", encoding="utf-8") as file:
            row = {"name": request.node.name, "steps": steps}
            file.write(json.dumps(row, separators=(",", ":")) + "\n")


class LocalDriver:
    """Use a preceding job to hold the worker until an explicit claim step."""

    def __init__(self):
        self.started = threading.Event()
        self.unblock = threading.Event()
        self.entered = threading.Event()
        self.finish = threading.Event()
        self.failure = False

        @gpu(concurrency=1)
        def controlled(value):
            if value == 0:
                self.started.set()
                assert self.unblock.wait(5)
                return 0
            self.entered.set()
            assert self.finish.wait(5)
            if self.failure:
                raise ValueError("controlled failure")
            return value

        self.handler = controlled

    def step(self, op):
        if op == "submit":
            self.blocker = self.handler.delay(0)
            assert self.started.wait(5)
            self.handle = self.handler.delay(1)
            self.job_id = self.handle.job_id
        elif op == "claim":
            self.unblock.set()
            assert self.blocker.get(5) == 0
            assert self.entered.wait(5)
        elif op == "cancel":
            return "ok" if self.handle.cancel() else "reject"
        elif op in ("success", "fatal"):
            self.failure = op == "fatal"
            self.finish.set()
            if self.failure:
                with pytest.raises(ValueError, match="controlled failure"):
                    self.handle.get(5)
            else:
                assert self.handle.get(5) == 1
        elif op == "read":
            state = self.handle.info()["status"]
            if state == "completed":
                assert self.handle.get(0) == 1
            else:
                expected = {
                    "cancelled": CancelledError,
                    "failed": ValueError,
                    "queued": TimeoutError,
                    "running": TimeoutError,
                }[state]
                with pytest.raises(expected):
                    self.handle.get(0)
        else:
            raise ValueError(op)
        return "ok"

    def snapshot(self):
        info = self.handle.info()
        assert info["job_id"] == self.job_id
        status = info["status"]
        value = None
        if status == "completed":
            result = self.handle.result(0)
            assert result.job_id == self.job_id
            value = result.result_data
        return {"status": status, "value": value}

    def close(self):
        self.unblock.set()
        self.finish.set()
        gpu.shutdown()


@pytest.mark.parametrize("tail", ["cancel", "claim read success", "claim read fatal"])
async def test_local_and_redis_agree_on_common_transitions(
    scheduler_queue, driver_history, monkeypatch, tmp_path, tail
):
    gpu.shutdown()
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("GPU_UTIL_URL", raising=False)
    monkeypatch.setattr(handlers, "_REGISTRY", handlers._REGISTRY.copy())
    monkeypatch.setattr(handlers, "_OPTIONS", handlers._OPTIONS.copy())
    monkeypatch.setattr(local, "discover_devices", lambda: [Device()])
    local_driver = LocalDriver()
    driver = QueueDriver(scheduler_queue.db)
    model = JobModel()
    try:
        for op in f"submit read {tail} read cancel read".split():
            expected = model.step(op)
            local_reply = local_driver.step(op)
            reply = await driver.step(op)
            snap = await driver.snapshot()
            local_state = local_driver.snapshot()
            driver_history.append(
                dict(
                    op=op,
                    reply=reply,
                    expected=expected,
                    state=snap,
                    local=local_state,
                    local_reply=local_reply,
                )
            )
            assert local_reply == reply == expected
            assert snap == model.snapshot()
            row = snap["jobs"][0]
            assert local_state == {"status": row["status"], "value": row["value"]}
        final = local_driver.snapshot()
    finally:
        local_driver.close()
        await driver.close()
    assert local_driver.entered.is_set() == (tail != "cancel")
    assert local_driver.step("read") == "ok" and local_driver.snapshot() == final


@pytest.mark.parametrize(
    "history",
    [
        "claim renew expire renew progress success recover claim stale_yield "
        "stale_renew stale_progress restart success stale_success stale_failure",
        "claim checkpoint yield claim progress failure claim progress fatal "
        "retry submit conflict claim restart stale_success success",
        "claim checkpoint yield claim progress release claim yield claim restart success",
    ],
)
async def test_rebound_coordinator_checks_attempt_and_dispatch(
    scheduler_queue, driver_history, history
):
    model = JobModel()
    driver = QueueDriver(scheduler_queue.db)
    try:
        for op in f"submit {history} read restart read".split():
            expected = model.step(op)
            reply = await driver.step(op)
            snap = await driver.snapshot()
            driver_history.append(
                dict(op=op, reply=reply, expected=expected, state=snap)
            )
            assert reply == expected, op
            assert snap == model.snapshot(), op
        assert model.snapshot()["jobs"][-1]["status"] == "completed"
    finally:
        await driver.close()
    assert not [
        k async for k in scheduler_queue.db.scan_iter(match=driver.namespace + ":*")
    ]
