"""Adapters for explicitly configured resources. No SDK imports at startup."""

from .base import Observation, ResourceProvider, StaticProvider
from .cloud import EC2Provider, GCEProvider, KubernetesProvider
from .config import ConsolidationConfig, ResourceConfig
from .telemetry import drained_telemetry

PROVIDERS: dict[str, type[ResourceProvider]] = {
    "static": StaticProvider,
    "aws": EC2Provider,
    "gcp": GCEProvider,
    "kubernetes": KubernetesProvider,
}

__all__ = [
    "PROVIDERS",
    "ConsolidationConfig",
    "EC2Provider",
    "GCEProvider",
    "KubernetesProvider",
    "Observation",
    "ResourceConfig",
    "ResourceProvider",
    "StaticProvider",
    "drained_telemetry",
]
