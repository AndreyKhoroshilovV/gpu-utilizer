"""Bound scheduled races independently of the event loop under test."""

import asyncio
import json
import os
import sys
import threading
import time
import traceback
from pathlib import Path

import pytest


def _frames(frame):
    return [
        f"{Path(f.f_code.co_filename).name}:{line}:{f.f_code.co_name}"
        for f, line in traceback.walk_stack(frame)
    ]


class RaceWatch:
    """Keep ordered milestones and resource labels, never application payloads."""

    def __init__(self, name):
        self.name = name
        path = os.getenv("GPU_UTILIZER_RACE_TRACE")
        self.trace = Path(path).resolve() if path else None
        self.started = time.monotonic()
        self.steps = []
        self.loop = None
        self.expired = threading.Event()
        self.done = threading.Event()
        self.thread = threading.Thread(
            target=self._watch, daemon=True, name="race-watch"
        )

    def mark(self, event, *, owner=None):
        try:
            self.loop = asyncio.get_running_loop()
        except RuntimeError:
            pass
        self.steps.append((event, owner, round(time.monotonic() - self.started, 6)))

    def record(self, outcome):
        data = {"case": self.name, "outcome": outcome, "events": self.steps.copy()}
        if outcome != "passed":
            names = {t.ident: t.name for t in threading.enumerate()}
            data["threads"] = {
                f"{names.get(tid)}:{tid}": _frames(frame)
                for tid, frame in sys._current_frames().items()
            }
            data["tasks"] = [
                {
                    "name": task.get_name(),
                    "cancelled": task.cancelled(),
                    "cancelling": task.cancelling(),
                    "stack": [
                        f"{f.f_code.co_name}:{f.f_lineno}" for f in task.get_stack()
                    ],
                }
                for task in (asyncio.all_tasks(self.loop) if self.loop else ())
            ]
        line = json.dumps(data, separators=(",", ":"))
        if self.trace:
            with self.trace.open("a", encoding="utf-8") as file:
                file.write(line + "\n")
        if outcome != "passed":
            print(line, file=sys.stderr, flush=True)

    def _watch(self):
        if not self.done.wait(30):
            self.expired.set()
            self.record("watchdog")


@pytest.fixture
def race(request):
    """Each test also bounds its own waits, so dead barriers fail locally."""
    monitor = RaceWatch(request.node.nodeid)
    monitor.mark("setup")
    monitor.thread.start()
    try:
        yield monitor
    finally:
        monitor.done.set()
        monitor.thread.join(2)
        assert not monitor.thread.is_alive()
        assert not monitor.expired.is_set(), monitor.steps


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_call(item):
    monitor = item.funcargs.get("race")
    result = yield
    if isinstance(monitor, RaceWatch):
        monitor.record("failed" if result.excinfo else "passed")
