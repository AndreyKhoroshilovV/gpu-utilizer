"""API components for GPU Utilizer."""

from typing import TYPE_CHECKING, Any

from .client import GPUUtilizer

if TYPE_CHECKING:
    from fastapi import FastAPI


def create_app(*args: Any, **kwargs: Any) -> "FastAPI":
    """Keep importing the client free of server and CUDA initialization."""
    from .server import create_app as factory

    return factory(*args, **kwargs)


__all__ = [
    "GPUUtilizer",
    "create_app",
]
