"""Bound and timestamp phase changes in paired recovery tests."""

import json
import os
from pathlib import Path
from time import perf_counter_ns

import pytest


class Timeline:
    def __init__(self, node, monitor):
        self.seed = int(os.getenv("GPU_UTILIZER_CHAOS_SEED", "7301"))
        path = os.getenv("GPU_UTILIZER_CHAOS_TRACE")
        self.path = Path(path) if path else None
        self.node = node
        self.monitor = monitor
        self.start = perf_counter_ns()
        self.count = 0
        self.complete = False

    def event(self, name, **values):
        """Only record synthetic observations, never request bodies or tokens."""
        assert self.count < 256 and not self.complete
        self.monitor.mark(name)
        self.count += 1
        self.complete = name == "recovered"
        if self.path:
            row = {
                "test": self.node,
                "seed": self.seed,
                "ms": round((perf_counter_ns() - self.start) / 1e6, 3),
                "event": name,
                "values": values,
            }
            line = json.dumps(row, allow_nan=False)
            assert len(line) <= 8192
            with self.path.open("a", encoding="utf-8") as file:
                file.write(line + "\n")


@pytest.fixture
def chaos(request, race):
    log = Timeline(request.node.nodeid, race)
    log.event("start")
    return log


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_call(item):
    log = item.funcargs.get("chaos")
    outcome = yield
    if isinstance(log, Timeline) and not outcome.excinfo:
        assert log.complete, "Missing final drain and recovery check"
