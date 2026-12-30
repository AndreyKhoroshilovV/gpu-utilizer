"""Replayable, sequential model checks of Redis leases and logical outcomes."""

import asyncio
import json
import os
from pathlib import Path

import fakeredis
import pytest
from hypothesis import settings
from hypothesis import strategies as st
from hypothesis.stateful import (
    RuleBasedStateMachine,
    initialize,
    precondition,
    rule,
    run_state_machine_as_test,
)
from redis.asyncio import Redis

from tests.stateful_driver import QueueDriver
from tests.stateful_model import OPERATIONS, JobModel

STORIES = {
    "lost": (
        "submit submit conflict claim renew progress checkpoint expire restart "
        "renew success recover claim stale_progress stale_yield success stale_success "
        "stale_renew stale_failure restart read read retry cancel"
    ),
    "cancel_first": "submit claim expire cancel recover claim renew success read",
    "recover_first": "submit claim expire recover cancel renew success read",
    "cancel_replacement": "submit claim expire recover claim cancel stale_success read",
    "replay": (
        "submit claim progress checkpoint yield restart claim progress timeout claim "
        "failure retry submit conflict claim stale_success stale_renew success read read"
    ),
    "unsaved": "submit claim checkpoint progress release claim failure claim success read",
    "lost_twice": "submit claim expire recover claim expire recover retry claim success read",
    "clear": (
        "submit submit conflict claim progress checkpoint yield restart claim progress "
        "expire recover claim stale_success stale_renew timeout read retry restart "
        "submit claim release clear read clear retry"
    ),
    "replaced_checkpoint": (
        "submit claim checkpoint yield claim checkpoint yield claim progress "
        "timeout claim release claim success read"
    ),
    "illegal_final": "submit claim success " + " ".join(OPERATIONS),
    "illegal_dead": "submit claim fatal success progress renew release yield cancel read retry",
}


class Comparison:
    """Keep actual responses and detached snapshots, using ordinal IDs only."""

    def __init__(self, db, name):
        self.driver = QueueDriver(db)
        self.model = JobModel()
        self.name = name
        self.steps: list[dict] = []

    async def apply(self, op):
        assert op in OPERATIONS
        expected = self.model.step(op)
        record = {"op": op, "clock": self.model.now, "expected": expected}
        self.steps.append(record)
        actual = await self.driver.step(op)
        record["reply"] = actual
        observed = await self.driver.snapshot()
        record["state"] = observed
        assert actual == expected, [step["op"] for step in self.steps]
        predicted = self.model.snapshot()
        if observed != predicted:
            record["predicted"] = predicted
        assert observed == predicted, [step["op"] for step in self.steps]

    async def close(self):
        try:
            # The driver has no listener. Exhaust any due promotion or fan-out
            # via a real scan, then require a second scan to be a fixed point.
            if self.steps and "state" in self.steps[-1]:
                for _ in range(2):
                    await self.driver.q.pending_count()
                    assert await self.driver.snapshot() == self.steps[-1]["state"]
        finally:
            await self.driver.close()
            trace = os.getenv("GPU_UTILIZER_STATE_TRACE")
            if trace:
                episode = {"name": self.name, "steps": self.steps}
                with Path(trace).open("a", encoding="utf-8") as file:
                    file.write(json.dumps(episode, separators=(",", ":")) + "\n")


async def _replay(db, name, commands):
    pair = Comparison(db, name)
    try:
        for op in commands:
            await pair.apply(op)
    finally:
        await pair.close()


@pytest.mark.parametrize("story", STORIES)
async def test_contract_history(scheduler_queue, story):
    await _replay(scheduler_queue.db, story, STORIES[story].split())


async def test_saved_history(scheduler_queue):
    """Set GPU_UTILIZER_STATE_REPLAY to a JSON trace or a list of operation names."""
    path = os.getenv("GPU_UTILIZER_STATE_REPLAY")
    if path:
        history = json.loads(Path(path).read_text(encoding="utf-8-sig"))
        commands = (
            history
            if isinstance(history, list)
            else [s["op"] for s in history["steps"]]
        )
    else:
        commands = STORIES["clear"].split()
    assert commands and commands[0] == "submit"
    await _replay(scheduler_queue.db, "replay_file", commands)


class QueueMachine(RuleBasedStateMachine):
    """Mix legal paths with unfenced late messages and post-final commands."""

    def __init__(self):
        super().__init__()
        self.loop = asyncio.new_event_loop()
        url = os.getenv("GPU_UTILIZER_TEST_REDIS_URL")
        self.db = Redis.from_url(url) if url else fakeredis.FakeAsyncRedis()
        self.pair = Comparison(self.db, "generated")

    def current(self):
        jobs = self.pair.model.snapshot()["jobs"]
        return jobs[-1] if jobs else {}

    def run_step(self, op):
        self.loop.run_until_complete(self.pair.apply(op))

    @initialize()
    def begin(self):
        self.run_step("submit")

    @rule(op=st.sampled_from(OPERATIONS))
    def any_command(self, op):
        self.run_step(op)

    @precondition(lambda self: self.current().get("status") == "queued")
    @rule()
    def reserve(self):
        self.run_step("claim")

    @precondition(lambda self: self.current().get("live"))
    @rule(op=st.sampled_from(("checkpoint", "progress", "renew", "expire", "release")))
    def work(self, op):
        self.run_step(op)

    @precondition(lambda self: self.current().get("live"))
    @rule(op=st.sampled_from(("failure", "fatal", "timeout", "success", "yield")))
    def settle(self, op):
        self.run_step(op)

    @precondition(
        lambda self: (
            self.current().get("status") == "running" and not self.current()["live"]
        )
    )
    @rule()
    def reap(self):
        self.run_step("recover")

    @precondition(lambda self: self.current().get("dead"))
    @rule()
    def replay(self):
        self.run_step("retry")

    @precondition(lambda self: self.pair.model.snapshot()["attempts"] > 1)
    @rule(op=st.sampled_from(tuple(k for k in OPERATIONS if k.startswith("stale_"))))
    def late(self, op):
        self.run_step(op)

    def teardown(self):
        try:
            self.loop.run_until_complete(self.pair.close())
        finally:
            self.loop.run_until_complete(self.db.aclose())
            self.loop.close()


def test_generated_histories():
    extended = os.getenv("GPU_UTILIZER_PROPERTY_PROFILE") == "gpu-extended"
    run_state_machine_as_test(
        QueueMachine,
        settings=settings(stateful_step_count=40 if extended else 18),
    )
