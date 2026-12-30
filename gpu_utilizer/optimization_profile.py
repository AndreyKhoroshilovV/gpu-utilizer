"""An explicitly applied, data-only execution plan for a dedicated Redis agent."""

from __future__ import annotations

import json
import logging
import os
import platform
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from .core.scaling_history import device_signature, fingerprint
from .models.worker import has_telemetry

if TYPE_CHECKING:
    from .models.worker import GPUInfo
    from .workers.task_process import TaskProcess
    from .workers.worker_pool import WorkerPool


logger = logging.getLogger(__name__)


class Plan(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    workers: int = Field(ge=1, le=4)
    batch_size: int = Field(ge=1, le=1024)
    prepare_workers: int = Field(ge=1, le=16)
    prefetch: int = Field(ge=0, le=4)

    @property
    def mode(self) -> str:
        return f"w{self.workers}-b{self.batch_size}-cpu{self.prepare_workers}-p{self.prefetch}"


class AppliedPlan(BaseModel):
    model_config = ConfigDict(
        extra="forbid", strict=True, frozen=True, hide_input_in_errors=True
    )

    format: Literal["gpu-utilizer/1"] = "gpu-utilizer/1"
    module: str = Field(min_length=1)
    handler: str = Field(min_length=1)
    registration: str
    hardware: str
    plan: Plan


def machine(sample: GPUInfo | None) -> str:
    return fingerprint(
        [
            platform.machine(),
            platform.processor(),
            os.cpu_count(),
            device_signature(sample),
            sample.device_uuid if sample else None,
        ]
    )


def write_json(path: Path, data: dict, *, profile: bool = False) -> None:
    """Atomic replacement. Never overwrite another handler's applied profile."""
    if path.is_symlink() or (path.exists() and not path.is_file()):
        raise ValueError(f"Expected a regular file at {path}")
    if path.exists() and path.stat().st_size > (16384 if profile else 4 * 1024 * 1024):
        raise ValueError(f"Refusing to overwrite an oversized file at {path}")
    if path.exists() and not profile:
        try:
            previous = json.loads(path.read_bytes())
        except (ValueError, RecursionError):
            previous = None
        if (
            not isinstance(previous, dict)
            or previous.get("format") != "gpu-utilizer/optimize/1"
        ):
            raise ValueError(f"{path} already exists. Choose a new --output path.")
    if path.exists() and profile:
        old = AppliedPlan.model_validate_json(path.read_bytes())
        if old.module != data["module"] or old.handler != data["handler"]:
            raise ValueError(
                f"{path} belongs to another handler. Choose a different --profile."
            )
    content = json.dumps(data, indent=2, allow_nan=False, ensure_ascii=False) + "\n"
    with NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, delete=False
    ) as out:
        tmp = Path(out.name)
        try:
            out.write(content)
            out.close()
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)


def bind_plan(process: TaskProcess, payload: dict[str, Any]) -> None:
    """Restrict the trusted registration. Never synthesize handler imports from a file."""
    selection = AppliedPlan.model_validate(payload)
    name = selection.handler
    plan = selection.plan
    config = process.options.get(name)
    if not config or selection.registration != fingerprint(config):
        raise ValueError("Handler configuration changed. Run gpu-util optimize again.")
    if plan.workers > min(
        config.get("max_concurrent_batches", 4), config.get("max_inflight_jobs", 4)
    ):
        raise ValueError("Tuned worker count exceeds the handler limit")
    if plan.batch_size > min(
        config["max_batch_size"], config.get("max_inflight_jobs", 1024)
    ):
        raise ValueError("Tuned batch size exceeds the handler limit")
    cpu = config["cpu"].copy()
    override = {}
    for field in ("prepare_workers", "prefetch"):
        value = getattr(plan, field)
        if cpu[field] == "auto":
            override[field] = cpu[field] = value
        elif cpu[field] != value:
            raise ValueError(f"Handler has a fixed {field}")
    process.options[name] = {
        **config,
        "max_batch_size": plan.batch_size,
        "batch_auto": False,
        "cpu": cpu,
    }
    process.tuned_handler = name
    process.tuned_controls = override
    process.runtime_config["tuned_plan"] = payload


def configure_pool(pool: WorkerPool, filename: str) -> dict | None:
    """Read only for a matching single-device deployment with explicit modules."""
    path = Path(filename)
    if (
        not path.exists()
        or len(pool.gpu_ids) != 1
        or len(pool.handler_modules or []) != 1
    ):
        return None
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 16384:
        raise ValueError("Expected a small regular optimization profile")
    profile = AppliedPlan.model_validate_json(path.read_bytes())
    if pool.handler_modules != [profile.module]:
        return None
    worker = next(iter(pool.workers.values()))
    sample = next((s for s in worker.gpu_info if has_telemetry(s)), None)
    if machine(sample) != profile.hardware:
        logger.warning("Ignoring optimization profile for different hardware")
        return None
    target = profile.plan.workers
    if not pool.min_workers <= target <= pool.max_workers or (
        not pool.auto_scaling and target != pool.max_workers
    ):
        raise ValueError(
            "Optimized worker count conflicts with configured worker limits"
        )
    payload = profile.model_dump()
    for current in pool.workers.values():
        bind_plan(current.task_process, payload)
    pool.max_workers = target
    pool.set_auto_scaling(False)
    logger.info("Using %s for %s", profile.plan.mode, profile.handler)
    return payload
