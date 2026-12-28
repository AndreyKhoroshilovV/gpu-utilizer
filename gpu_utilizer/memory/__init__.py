"""Memory management components."""

from typing import TYPE_CHECKING, Any

from .residency import ModelManager, gpu_model

if TYPE_CHECKING:
    from .pool_manager import MemoryPoolManager

__all__ = [
    "MemoryPoolManager",
    "ModelManager",
    "gpu_model",
]


def __getattr__(name: str) -> Any:
    if name == "MemoryPoolManager":
        from .pool_manager import MemoryPoolManager

        return MemoryPoolManager
    raise AttributeError(name)
