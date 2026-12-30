"""Verify single-fault experiments and optionally export their timing matrix."""

import json
import os
from pathlib import Path
from time import perf_counter_ns

import pytest


class FaultLog:
    """Record observations only. The tests inject faults at actual I/O boundaries."""

    def __init__(self, case):
        destination = os.getenv("GPU_UTILIZER_FAULT_TRACE")
        self.path = Path(destination).resolve() if destination else None
        self.row = {"case": case}
        self.start = None

    def control(self, phase):
        assert phase in ("before", "after") and phase not in self.row
        assert (phase == "after") == ("recovery" in self.row)
        self.row[phase] = True

    def inject(self, operation, phase):
        assert self.row.get("before") and self.start is None
        self.row.update(operation=operation, phase=phase)
        self.start = perf_counter_ns()

    def _elapsed(self):
        assert self.start is not None
        return round((perf_counter_ns() - self.start) / 1e6, 4)

    def observed(self, witness, outcome):
        assert "outcome" not in self.row and witness and outcome
        self.row.update(witness=witness, outcome=outcome, observed_ms=self._elapsed())

    def recovered(self, resolution, **measurements):
        assert self.row.get("outcome") and "recovery" not in self.row
        self.row.update(
            recovery=resolution, recovery_ms=self._elapsed(), metrics=measurements
        )

    def finish(self, passed):
        if self.path:
            with self.path.open("a", encoding="utf-8") as file:
                file.write(json.dumps({**self.row, "passed": passed}) + "\n")
        if passed:
            assert self.row.get("after"), "Missing fault or recovery control"


@pytest.fixture
def fault(request):
    return FaultLog(request.node.nodeid)


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_call(item):
    log = item.funcargs.get("fault")
    result = yield
    if isinstance(log, FaultLog):
        log.finish(not result.excinfo)
