"""Opt-in CinderX JIT configuration, local to each Python process."""

import os
import sys
import warnings
from functools import cache
from importlib import import_module
from types import ModuleType


@cache
def enable_cinderx() -> ModuleType:
    """Request auto compilation once. Importing CinderX alone does not set a threshold."""
    try:
        jit = import_module("cinderx.jit")
    except (ImportError, OSError) as exc:
        raise RuntimeError(
            "CinderX could not be loaded. Install cinderx on a supported Python build."
        ) from exc
    if not jit.is_available():
        raise RuntimeError(
            "CinderX native JIT is unavailable. Check Python compatibility and CINDERX_DISABLE."
        )
    jit.auto()
    if not jit.is_enabled():
        raise RuntimeError("CinderX auto JIT did not start.")
    return jit


@cache
def configure_cinderx() -> tuple[str, str | None]:
    """Read the process environment once, including on fresh worker imports."""
    mode = os.getenv("GPU_UTILIZER_CINDERX", "").strip().lower() or "off"
    if mode not in {"off", "auto", "required"}:
        raise ValueError("GPU_UTILIZER_CINDERX must be off, auto or required")
    if mode != "off":
        try:
            enable_cinderx()
        except Exception as exc:
            # An optional runtime extension may fail during import or initialization.
            if mode == "required":
                raise RuntimeError(f"GPU_UTILIZER_CINDERX=required: {exc}") from exc
            message = (
                f"CinderX initialization failed ({type(exc).__name__}). "
                "Check the cinderx installation, Python compatibility and CINDERX_DISABLE."
            )
            warnings.warn(
                f"{message} Continuing without auto JIT.", RuntimeWarning, stacklevel=2
            )
            return mode, message
    return mode, None


def cinderx_status() -> dict[str, str | bool | int | None]:
    """Snapshot JIT state without importing CinderX or changing an external policy."""
    mode, error = configure_cinderx()
    jit = sys.modules.get("cinderx.jit")
    available = None if mode == "off" else False
    enabled = False
    version = None
    functions = []
    if jit is not None:
        from importlib.metadata import PackageNotFoundError
        from importlib.metadata import version as package_version

        try:
            version = package_version("cinderx")
        except PackageNotFoundError:
            pass
        try:
            available = jit.is_available()
            enabled = available and error is None and jit.is_enabled()
            if enabled:
                functions = jit.get_compiled_functions()
        except (AttributeError, OSError, RuntimeError) as exc:
            error = error or f"CinderX status unavailable ({type(exc).__name__})."
    return {
        "mode": mode,
        "available": available,
        "enabled": enabled,
        "version": version,
        "error": error,
        "compiled_functions": len(functions),
        "gpu_utilizer_functions": sum(
            (getattr(f, "__module__", "") or "").partition(".")[0] == "gpu_utilizer"
            for f in functions
        ),
    }
