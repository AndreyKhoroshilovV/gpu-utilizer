"""One-way, per-dispatch cancellation flags shared with a spawned worker."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from multiprocessing.sharedctypes import RawArray
from typing import Any

# Same upper bound as GPUTask.max_batch_size. Slot zero is the dispatch generation.
_MAX_BATCH = 1024


class CancellationSignals:
    """Only the agent writes. No shared lock can be stranded by a killed worker."""

    def __init__(self) -> None:
        self.slots = RawArray("Q", _MAX_BATCH + 1)
        self._generation = 0
        self._members: dict[str, tuple[str, int]] = {}

    def begin(self, ids: Iterable[str], attempts: dict[str, str]) -> None:
        members = {}
        for i, jid in enumerate(ids, 1):
            if i > _MAX_BATCH or jid in members or not attempts.get(jid):
                raise ValueError("Invalid cancellation slots or missing attempt IDs")
            members[jid] = (attempts[jid], i)
        self._generation += 1
        self._members = members
        # The child receives the run command only after this write. A subsequent
        # dispatch cannot start until this one has replied or the child is reaped.
        self.slots[0] = self._generation

    def request(self, job_id: str, attempt: str) -> bool:
        current = self._members.get(job_id)
        if current is None or current[0] != attempt:
            return False
        self.slots[current[1]] = self._generation
        return True

    def end(self) -> None:
        self._members.clear()
        self.slots[0] = 0


def cancellation_probe(slots: Any, index: int) -> Callable[[], bool] | None:
    """Capture the original lane before the runtime splits a batch into chunks."""
    if slots is None or not (generation := slots[0]):
        return None

    def cancelled() -> bool:
        return bool(slots[index + 1] == generation)

    return cancelled
