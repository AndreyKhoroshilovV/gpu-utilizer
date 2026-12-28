"""The native build and runtime diagnostics must agree on module names."""

from importlib import import_module
from importlib.machinery import EXTENSION_SUFFIXES

# Only modules exercised by the installed-wheel tests belong in this group.
MODULES = (
    "gpu_utilizer.api.wire",
    "gpu_utilizer.core.admission",
    "gpu_utilizer.core.capacity",
    "gpu_utilizer.core.prediction",
    "gpu_utilizer.core.tuning",
)


def native_modules() -> list[str]:
    """Report modules actually loaded as extensions, including wrapped loaders."""
    return [
        name
        for name in MODULES
        if (import_module(name).__file__ or "").endswith(tuple(EXTENSION_SUFFIXES))
    ]
