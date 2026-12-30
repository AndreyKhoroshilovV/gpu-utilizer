"""Compare isolated mypyc builds of scheduler functions with the Python originals."""

from __future__ import annotations

import argparse
import inspect
import json
import os
import platform
import subprocess
import sys
import timeit
from collections.abc import Callable
from datetime import datetime, timedelta, timezone
from functools import partial
from importlib import import_module
from importlib.machinery import ExtensionFileLoader
from importlib.metadata import version
from importlib.util import find_spec
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from types import ModuleType
from typing import Any

from gpu_utilizer._native import native_modules
from gpu_utilizer.core import admission, prediction, tuning
from gpu_utilizer.models.task import GPUTask

_BENCHMARK_COMMAND = (
    "uv run --isolated --locked --group mypyc python -m scripts.benchmark_mypyc"
)


def _source() -> str:
    """Run the same functions as the production scheduler in isolation."""
    if native_modules():
        raise RuntimeError(
            "GPU Utilizer already uses native modules. This benchmark requires a pure "
            f"Python baseline. From a source checkout run {_BENCHMARK_COMMAND}"
        )
    return "\n\n".join(
        [
            inspect.getsource(tuning),
            """from statistics import median
from gpu_utilizer.core.prediction import _Line, _MIN_SAMPLES
from gpu_utilizer.handlers import BatchIsolation, batch_owner, resolve_handler_name
from gpu_utilizer.models.task import GPUTask""",
            inspect.getsource(prediction.workload_key),
            inspect.getsource(admission.batch_key),
            inspect.getsource(admission.group_key),
            inspect.getsource(admission.batch_groups),
            inspect.getsource(prediction._fit),
        ]
    )


def _trial(factory: type[tuning.DeviceTuner]) -> dict[str, Any]:
    """Replay four synthetic worker counts, including a throughput regression."""
    tuner = factory()
    now = 0.0
    for workers, rate in enumerate((368, 571, 790, 721), 1):
        for _ in range(16):
            now += 16 / rate
            tuner.observe(
                workers=workers,
                jobs=16,
                service_ms=16000 * workers / rate,
                now=now,
                free_mb=4096,
                reserve_mb=256,
            )
    return tuner.snapshot(4, 4, 4096)


def _compare(
    label: str,
    python: Callable[[], Any],
    compiled: Callable[[], Any],
    iterations: int,
    rounds: int,
) -> dict[str, Any]:
    # Dict equality alone ignores FIFO order inside each batch.
    expected, actual = python(), compiled()
    if expected != actual or (
        label.startswith("group_")
        and [list(group) for group in expected.values()]
        != [list(group) for group in actual.values()]
    ):
        raise RuntimeError(
            f"mypyc result differs from the Python implementation: {label}"
        )
    timers = [timeit.Timer(python), timeit.Timer(compiled)]
    for timer in timers:
        timer.timeit(number=32)
    samples: list[list[float]] = [[], []]
    for index in range(rounds):
        for i in (0, 1) if index % 2 == 0 else (1, 0):
            seconds = timers[i].timeit(number=iterations)
            samples[i].append(seconds * 1e6 / iterations)
    a, b = map(median, samples)
    return {
        "name": label,
        "iterations_per_round": iterations,
        "python_us": a,
        "mypyc_us": b,
        "saved_us": a - b,
        "mypyc_wins": sum(x > y for x, y in zip(*samples, strict=True)),
        "python_rounds_us": samples[0],
        "mypyc_rounds_us": samples[1],
    }


def _benchmarks(native: ModuleType, rounds: int) -> list[dict[str, Any]]:
    running: dict[str, Any] = {}
    models = ("resnet18", "superres", "whisper")
    task = GPUTask(
        model=models[0],
        handler="benchmark.forward",
        max_batch_size=16,
        tags={"precision": "fp16"},
    )
    rows = [
        (str(i), task.model_copy(update={"model": models[i % 3]})) for i in range(64)
    ]
    now = datetime.now(timezone.utc)
    variants: list[dict[str, Any]] = [
        {"deadline": now + timedelta(days=1)},
        {"deadline": now - timedelta(days=1)},
        {"resumable": True},
        {"handler": "other"},
        {"allow_batching": False},
        {"user_id": "other"},
    ]
    mixed = [(str(i), task.model_copy(update=v)) for i, v in enumerate(variants)]
    allowed = {"benchmark.forward"}
    policies: list[dict[str, admission.BatchIsolation] | None] = [
        None,
        {"benchmark.forward": "project"},
        {"benchmark.forward": "team"},
        {"benchmark.forward": "shared"},
    ]
    for shared_handlers in policies:
        if admission.batch_groups(
            mixed, allowed, running, now.timestamp(), shared_handlers
        ) != native.batch_groups(
            mixed, allowed, running, now.timestamp(), shared_handlers
        ):
            raise RuntimeError(
                "mypyc changed eligibility or grouping of mixed requests"
            )
    results = [
        _compare(
            "batch_key",
            partial(admission.batch_key, task),
            partial(native.batch_key, task),
            10000,
            rounds,
        )
    ]
    for n in (1, 16, 64):
        page = rows[:n]
        results.append(
            _compare(
                f"group_{n}",
                partial(
                    admission.batch_groups, page, allowed, running, now.timestamp()
                ),
                partial(native.batch_groups, page, allowed, running, now.timestamp()),
                10000 // n,
                rounds,
            )
        )
    values = {n: [float(i + n) for i in range(8)] for n in range(1, 9)}
    for upper, label in ((False, "fit_duration"), (True, "fit_memory")):
        results.append(
            _compare(
                label,
                partial(prediction._fit, values, upper=upper),
                partial(native._fit, values, upper=upper),
                1000,
                rounds,
            )
        )
    results.append(
        _compare(
            "tuner_64",
            partial(_trial, tuning.DeviceTuner),
            partial(_trial, native.DeviceTuner),
            150,
            rounds,
        )
    )
    return results


def _worker(rounds: int) -> None:
    """Only this subprocess loads the temporary shared library (Windows locks it)."""
    build = import_module("mypyc.build")
    import_module("setuptools").setup(
        name="scheduler_native",
        version="0.0",
        script_args=["build_ext", "--inplace"],
        ext_modules=build.mypycify(
            [
                "scheduler_native.py",
                "--ignore-missing-imports",
                "--explicit-package-bases",
            ],
            debug_level="0",
        ),
    )
    native = import_module("scheduler_native")
    if not isinstance(native.__loader__, ExtensionFileLoader):
        raise RuntimeError(
            "Native module missing, refusing to compare Python to itself"
        )
    report = {
        "python": sys.version,
        "platform": platform.platform(),
        "mypy": version("mypy"),
        "rounds": rounds,
        "measurements": _benchmarks(native, rounds),
    }
    Path("report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )


def run(rounds: int) -> str:
    """Build and benchmark outside the source tree, even when compilation fails."""
    source = _source()
    if not find_spec("mypyc") or not find_spec("setuptools"):
        raise RuntimeError(f"Missing build tools. Use {_BENCHMARK_COMMAND}")
    root = str(Path(__file__).resolve().parents[1])
    with TemporaryDirectory(prefix="gpu-util-mypyc-") as directory:
        work = Path(directory)
        (work / "scheduler_native.py").write_text(source, encoding="utf-8")
        (work / "mypy.ini").write_text("[mypy]\n", encoding="utf-8")
        subprocess.run(
            [
                sys.executable,
                "-B",
                "-c",
                "import sys; from scripts.benchmark_mypyc import _worker; _worker(int(sys.argv[1]))",
                str(rounds),
            ],
            env=dict(os.environ, MYPYPATH=root, PYTHONPATH=root),
            cwd=work,
            check=True,
        )
        return (work / "report.json").read_text(encoding="utf-8")


def main() -> None:
    """Print per-call times and optionally save all matched measurements."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--rounds",
        type=int,
        default=12,
        help="Paired measurements per case (even, default 12)",
    )
    parser.add_argument("--output", type=Path, help="Save per-round timings to JSON")
    args = parser.parse_args()
    if args.rounds < 2 or args.rounds % 2:
        parser.error("--rounds must be a positive even number for alternating order")
    try:
        report = run(args.rounds)
    except (RuntimeError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"{exc}\n")
    if args.output:
        args.output.write_text(report, encoding="utf-8")
    print("case              Python us   mypyc us   saved us   mypyc wins")
    for row in json.loads(report)["measurements"]:
        print(
            f"{row['name']:16} {row['python_us']:10.3f} {row['mypyc_us']:10.3f}"
            f" {row['saved_us']:10.3f}   {row['mypyc_wins']}/{args.rounds}"
        )


if __name__ == "__main__":
    main()
