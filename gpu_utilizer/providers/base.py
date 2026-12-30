"""Provider contract. The Redis controller owns admission and graceful drain."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from .config import ResourceConfig


@dataclass(frozen=True)
class Observation:
    """Last known provider state, independent of the agent's readiness."""

    state: str
    ready: bool
    capacity: int
    revision: str | None = None


class ResourceProvider(ABC):
    """One allowlisted target. Methods run off the scheduler's event loop."""

    capabilities: tuple[str, ...] = ("discover", "drain", "resume")

    def __init__(self, config: ResourceConfig, client: Any = None) -> None:
        self.config = config
        self._client: Any = client

    @abstractmethod
    def discover(self, devices: list[dict]) -> Observation:
        """Read only the configured target and verify its ownership marker."""

    def apply(self, action: str, operation_id: str, observed: Observation) -> None:
        """Submit an idempotent transition after the controller's safety checks."""
        cfg = self.config
        if action == "start" and cfg.allow_start:
            if observed.state == "stopped":
                self._change(True, operation_id, observed)
        elif action == "stop" and cfg.allow_stop and cfg.dedicated and not cfg.reserved:
            if observed.ready:
                self._change(False, operation_id, observed)
        else:
            raise PermissionError("Operation not allowed on this resource")

    def _change(self, start: bool, operation_id: str, observed: Observation) -> None:
        raise NotImplementedError("This provider cannot change physical capacity")

    def close(self) -> None:
        """Close a lazily created SDK client."""
        if self._client is not None:
            self._client.close()
            self._client = None

    def _verify(self, labels: Mapping[str, str] | None) -> None:
        if (labels or {}).get("gpu-utilizer") != self.config.name:
            raise PermissionError("Resource ownership label mismatch")


class StaticProvider(ResourceProvider):
    """Physical power management remains with the server operator."""

    def discover(self, devices: list[dict]) -> Observation:
        if not devices:
            return Observation("discovered", False, 0)
        count = sum(d.get("state") in {"active", "idle"} for d in devices)
        return Observation("ready" if count else "idle", bool(count), count)
