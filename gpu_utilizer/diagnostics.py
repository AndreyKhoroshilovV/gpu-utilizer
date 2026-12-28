"""Local deployment checks and synthetic microbenchmarks for the CLI."""

from __future__ import annotations

import asyncio
import json
import math
import platform
import time
from collections.abc import Callable
from contextlib import redirect_stdout
from importlib import import_module
from io import StringIO
from statistics import median

import click
from pydantic import ValidationError
from pydantic_settings import SettingsError
from redis.asyncio import Redis

from . import __version__
from ._native import MODULES, native_modules
from .acceleration import cinderx_status
from .config.settings import Settings, get_settings
from .handlers import list_handlers, load_handler_modules
from .models.task import GPUTask
from .utils.devices import mig_handles


async def _redis_probe(url: str) -> str:
    # Bound retries as well as each connection attempt. Never print the URL.
    async with (
        asyncio.timeout(3),
        Redis.from_url(url, socket_timeout=1, socket_connect_timeout=1) as db,
    ):
        if not await db.ping() or await db.eval("return 1", 0) != 1:
            raise RuntimeError("Unexpected Redis response")
        return "PING and Lua EVAL succeeded"


def _grpc_probe() -> str:
    import grpc

    # Generated bindings check the installed grpcio and protobuf versions.
    import_module("gpu_utilizer.api.v1.jobs_pb2_grpc")
    return f"grpcio {grpc.__version__}, v1 bindings loaded"


def _nvml_probe(cfg: Settings) -> str:
    nvml = import_module("pynvml")
    nvml.nvmlInit()
    try:
        devices = []
        if cfg.mig_uuid:
            handles = [("MIG", mig_handles(nvml, cfg.mig_uuid)[1])]
        else:
            indices = cfg.gpu_ids or range(nvml.nvmlDeviceGetCount())
            handles = [
                (f"GPU {i}", nvml.nvmlDeviceGetHandleByIndex(i)) for i in indices
            ]
        if not handles:
            raise RuntimeError("No visible GPU")
        for label, handle in handles:
            name = nvml.nvmlDeviceGetName(handle)
            if isinstance(name, bytes):
                name = name.decode("utf-8", "replace")
            mem = nvml.nvmlDeviceGetMemoryInfo(handle)
            devices.append(
                f"{label} {name} ({mem.free // 2**20}/{mem.total // 2**20} MiB free)"
            )
        return f"driver {nvml.nvmlSystemGetDriverVersion()}, " + ", ".join(devices)
    finally:
        nvml.nvmlShutdown()


def _cuda_probe() -> tuple[bool, str]:
    # NVML can report healthy GPUs even when the ML runtime is CPU-only.
    backends = []
    try:
        torch = import_module("torch")
        if torch.cuda.is_available():
            return True, f"PyTorch {torch.__version__}, CUDA {torch.version.cuda}"
        backends.append(f"PyTorch {torch.__version__} cannot access CUDA")
    except Exception as exc:
        backends.append(f"PyTorch unavailable ({type(exc).__name__})")
    try:
        cupy = import_module("cupy")
        if cupy.cuda.runtime.getDeviceCount() > 0:
            return True, f"CuPy {cupy.__version__}, CUDA device detected"
        backends.append("CuPy found no CUDA devices")
    except Exception as exc:
        backends.append(f"CuPy unavailable ({type(exc).__name__})")
    return False, ", ".join(backends) + ". Check the driver and install a CUDA build."


@click.command()
@click.option(
    "--require-cuda", is_flag=True, help="Fail if no CUDA backend is available."
)
@click.option("--json", "as_json", is_flag=True, help="Print machine-readable checks.")
@click.option(
    "--local", is_flag=True, help="Check @gpu devices without server settings or Redis."
)
def doctor(require_cuda: bool, as_json: bool, local: bool = False) -> None:
    """Check local dependencies, Redis and handler imports without submitting jobs."""
    checks: dict[str, dict[str, str]] = {}

    def record(name: str, ok: bool, detail: str, required: bool = True) -> None:
        status = "ok" if ok else "error" if required else "warn"
        checks[name] = {"status": status, "detail": detail}

    def probe(
        name: str, check: Callable[[], str], hint: str, required: bool = True
    ) -> None:
        try:
            detail = check()
        except Exception as exc:
            # Driver, Redis and user import errors can contain credentials.
            record(name, False, f"{type(exc).__name__}. {hint}", required)
        else:
            record(name, True, detail)

    def handlers() -> str:
        # A plugin may print during import. Keep --json parseable.
        with redirect_stdout(StringIO()):
            load_handler_modules(cfg.handler_modules)
        return ", ".join(list_handlers())

    if local:
        from .local_tuning import discover_devices

        devices = discover_devices(refresh=True)
        record("Python", True, platform.python_version())
        record(
            "Local devices",
            any(device.index is not None for device in devices) or not require_cuda,
            ", ".join(
                f"{d.name} ({d.free_mb}/{d.total_mb} MiB free)"
                if d.index is not None
                else "cpu"
                for d in devices
            ),
        )
        available, message = _cuda_probe()
        record("CUDA", available, message, require_cuda)
        _report(checks, as_json)
        return
    try:
        cfg = get_settings()
    except (ValidationError, SettingsError) as exc:
        # Settings suppress input values so credentials never appear in the report.
        record("Configuration", False, str(exc))
        _report(checks, as_json)
        return
    record("Python", True, platform.python_version())
    if cfg.allow_unauthenticated:
        record(
            "Auth",
            False,
            "ALLOW_UNAUTHENTICATED is enabled. All clients have administrative access.",
            required=False,
        )
    elif not cfg.auth_configured:
        record(
            "Auth",
            False,
            "Protected routes are locked. Configure ADMIN_API_KEY, API_KEY or SSO.",
            required=False,
        )
    else:
        record("Auth", True, "Authentication required")
    active = native_modules()
    record(
        "mypyc",
        len(active) in (0, len(MODULES)),
        ", ".join(active) if active else "Python modules",
    )
    jit = cinderx_status()
    jit_detail = (
        f"{jit['version']}, mode={jit['mode']}, "
        f"{jit['gpu_utilizer_functions']} GPU Utilizer functions compiled in this process"
        if jit["enabled"]
        else "Disabled"
    )
    if jit["error"]:
        jit_detail = "JIT unavailable. Running in fallback mode."
    record("CinderX", not jit["error"], jit_detail, required=False)
    probe(
        "Redis",
        lambda: asyncio.run(_redis_probe(cfg.redis_url)),
        "Check REDIS_URL and Lua permissions.",
    )
    probe("gRPC", _grpc_probe, "Check the grpcio and protobuf installations.")
    probe(
        "Handlers",
        handlers,
        "Check HANDLER_MODULES and their dependencies. For local modules run "
        "python -m gpu_utilizer.cli doctor in the project directory.",
    )
    probe(
        "NVML",
        lambda: _nvml_probe(cfg),
        "Check the NVIDIA driver, GPU_IDS and MIG_UUID.",
        not cfg.api_only and (cfg.strict_telemetry or bool(cfg.mig_uuid)),
    )
    available, message = _cuda_probe()
    record("CUDA", available, message, require_cuda)
    _report(checks, as_json)


def _report(checks: dict[str, dict[str, str]], as_json: bool) -> None:
    ok = all(c["status"] != "error" for c in checks.values())
    if as_json:
        click.echo(json.dumps({"version": __version__, "ok": ok, "checks": checks}))
    else:
        click.echo(f"GPU Utilizer {__version__}")
        for name, result in checks.items():
            click.echo(f"[{result['status'].upper()}] {name}  {result['detail']}")
        if "CUDA" in checks and checks["CUDA"]["status"] != "ok":
            click.echo("CPU-only smoke test: gpu-util benchmark --device cpu")
    if not ok:
        raise click.exceptions.Exit(1)


def _cuda_workload(gpu_id: int) -> tuple[str, Callable[[], None]]:
    try:
        torch = import_module("torch")
    except (ImportError, OSError) as exc:
        raise click.ClickException(
            "Install CUDA-enabled PyTorch or use --device cpu."
        ) from exc
    if not torch.cuda.is_available():
        raise click.ClickException(
            "PyTorch cannot access CUDA. Check the driver or use --device cpu."
        )
    if gpu_id >= torch.cuda.device_count():
        raise click.ClickException("Invalid --gpu-id. Check CUDA_VISIBLE_DEVICES.")
    device = f"cuda:{gpu_id}"
    left = torch.ones((1024, 1024), device=device, dtype=torch.float32)
    right = torch.ones_like(left)
    out = torch.empty_like(left)

    def run() -> None:
        torch.mm(left, right, out=out)
        torch.cuda.synchronize(device)

    return f"{device} ({torch.cuda.get_device_name(gpu_id)})", run


def _measure(
    run: Callable[[], object], iterations: int, warmup: int
) -> dict[str, float]:
    for _ in range(warmup):
        run()
    elapsed = []
    for _ in range(iterations):
        start = time.perf_counter_ns()
        run()
        elapsed.append((time.perf_counter_ns() - start) / 1e6)
    elapsed.sort()
    mean = sum(elapsed) / iterations
    return {
        "mean_ms": mean,
        "p50_ms": median(elapsed),
        "p95_ms": elapsed[math.ceil(0.95 * iterations) - 1],
        "operations_per_second": 1000 / mean,
    }


@click.command()
@click.option(
    "--device", type=click.Choice(["cuda", "cpu"]), default="cuda", show_default=True
)
@click.option(
    "--gpu-id",
    type=click.IntRange(min=0),
    default=0,
    show_default=True,
    help="Visible CUDA device index.",
)
@click.option(
    "--iterations", type=click.IntRange(1, 100000), default=50, show_default=True
)
@click.option("--warmup", type=click.IntRange(1, 10000), default=5, show_default=True)
@click.option("--json", "as_json", is_flag=True, help="Print machine-readable metrics.")
def benchmark(
    device: str, gpu_id: int, iterations: int, warmup: int, as_json: bool
) -> None:
    """Time local CUDA matrix multiplication or CPU task serialization. No queue I/O."""
    if device == "cuda":
        workload = "PyTorch 1024x1024 FP32 matrix multiplication with synchronization"
        target, run = _cuda_workload(gpu_id)
    else:
        target = "CPU"
        workload = "GPUTask JSON encode and decode"
        task = GPUTask(model="benchmark", handler="echo")

        def run() -> None:
            GPUTask.model_validate_json(task.model_dump_json())

    metrics = _measure(run, iterations, warmup)
    if as_json:
        click.echo(
            json.dumps(
                {
                    "device": target,
                    "workload": workload,
                    "iterations": iterations,
                    "warmup": warmup,
                    **metrics,
                }
            )
        )
    else:
        click.echo(f"Local microbenchmark on {target} (queue excluded)")
        click.echo(f"{workload}, {iterations} iterations after {warmup} warmups")
        click.echo(
            f"{metrics['operations_per_second']:.2f} ops/s, "
            f"mean {metrics['mean_ms']:.4f} ms, "
            f"p50 {metrics['p50_ms']:.4f} ms, p95 {metrics['p95_ms']:.4f} ms"
        )
