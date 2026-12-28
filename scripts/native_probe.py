"""Temporary project module used only by release_smoke.py --native."""

import json
import multiprocessing
import os
import runpy
import sys
from importlib import import_module
from pathlib import Path

import gpu_utilizer
from gpu_utilizer import TaskContext, gpu_task
from gpu_utilizer._native import MODULES, native_modules
from gpu_utilizer.acceleration import cinderx_status


def _report() -> dict:
    root = Path(gpu_utilizer.__file__).resolve().parent
    if not root.is_relative_to(Path(sys.prefix).resolve()):
        raise RuntimeError(f"Expected an installed native wheel under {sys.prefix}")
    loaded = native_modules()
    if not loaded or set(loaded) != set(MODULES):
        raise RuntimeError(f"Expected native extensions {MODULES}, loaded {loaded}")
    binaries = {}
    for name in loaded:
        path = Path(import_module(name).__file__ or "").resolve()
        if not path.is_relative_to(root):
            raise RuntimeError(f"{name} loaded outside the installed package: {path}")
        binaries[name] = path.name
    parent = multiprocessing.parent_process()
    return {
        "pid": os.getpid(),
        "parent": parent.pid if parent else None,
        "process": type(multiprocessing.current_process()).__name__,
        "native": binaries,
        "cinderx": cinderx_status(),
    }


@gpu_task("smoke.runtime", memory_mb=0)
def runtime(_ctx: TaskContext, _data: object) -> dict:
    """Collect the worker's own evidence on its execution thread."""
    return _report()


def client() -> None:
    """Run the original example and submit one extra job over the same transport."""
    runpy.run_path("client.py", run_name="__main__")
    worker = runtime.delay({}).get(timeout=30)
    print(json.dumps({"client": _report(), "worker": worker}))


def verify(endpoint: str, evidence: str) -> None:
    """Reject a source fallback, a disabled required JIT or a local handler call."""
    reports = {**json.loads(evidence), "service": _report()}
    print(json.dumps({"transport": endpoint.split(":")[0], **reports}), flush=True)
    worker = reports["worker"]
    if (
        len({reports[key]["pid"] for key in ("service", "client", "worker")}) != 3
        or worker["parent"] != os.getpid()
        or worker["process"] != "SpawnProcess"
    ):
        raise RuntimeError("The job did not run in a separate spawned worker")
    mode = os.getenv("GPU_UTILIZER_CINDERX", "").strip().lower() or "off"
    if mode not in {"required", "off"}:
        raise RuntimeError("--native requires GPU_UTILIZER_CINDERX=off or required")
    for role, report in reports.items():
        status = report["cinderx"]
        if (
            report["native"] != reports["service"]["native"]
            or status["mode"] != mode
            or status["enabled"] != (mode == "required")
            or status["error"]
            or (mode == "required" and not status["available"])
        ):
            raise RuntimeError(f"Unexpected {role} runtime for CinderX mode {mode}")
