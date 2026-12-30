"""Interleave two isolated source trees on a disposable Redis and CPU worker."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]


async def sample(tree: Path, n: int, passes: int, mode: str) -> dict:
    sys.path[:0] = [str(tree), str(tree / "tests")]
    import gpu_utilizer
    from gpu_utilizer import GPUTask
    from gpu_utilizer.core.queue_manager import QueueManager
    from gpu_utilizer.core.scheduler import GPUScheduler
    from scripts.load_redis import PrivateRedis

    assert Path(str(gpu_utilizer.__file__)).is_relative_to(tree)
    with tempfile.TemporaryDirectory(dir=ROOT / ".bench-cache") as tmp:
        service = PrivateRedis(Path(tmp))
        await service.start()
        q = QueueManager(redis_url=service.url, namespace="single:" + uuid4().hex)
        extra: dict = {} if mode == "previous" else {"placement_mode": mode}
        scheduler = GPUScheduler(
            q,
            agent_id="local",
            max_workers=1,
            auto_scaling=False,
            persist_profiles=False,
            handler_modules=["test_scheduler_handlers"],
            **extra,
        )
        try:
            await q.connect()
            with (
                patch(
                    "gpu_utilizer.core.agent_registry._device_keys",
                    lambda ids: [f"cpu-{g}" for g in ids],
                ),
                patch("gpu_utilizer.workers.gpu_worker.PYNVML_AVAILABLE", False),
            ):
                await scheduler.start()
                times = []
                widths = []
                for turn in range(passes + 1):
                    work = [
                        (
                            GPUTask(
                                model="test",
                                handler="schedule.quick",
                                memory_estimate=1,
                                max_batch_size=16,
                                max_batch_wait_ms=0,
                            ),
                            i,
                        )
                        for i in range(n)
                    ]
                    ready = {}
                    start = time.perf_counter()
                    ids = []
                    for i in range(0, n, 128):
                        batch, err = await q.submit_batch(work[i : i + 128])
                        if err:
                            raise RuntimeError(err)
                        ids.extend(batch)
                    async with asyncio.timeout(90):
                        async for page in q.watch_results(ids):
                            for job in page:
                                ready[job.job_id] = job
                    duration = time.perf_counter() - start
                    if [ready[jid].result_data for jid in ids] != list(range(n)):
                        raise ValueError("Mismatched results")
                    if turn:
                        times.append(duration)
                        widths.append(
                            statistics.mean(r.batch_size for r in ready.values())
                        )
                return {
                    "mode": mode,
                    "seconds": times,
                    "mean_batch_width": widths,
                    "jobs_per_s": [n / x for x in times],
                }
        finally:
            await scheduler.stop()
            await q.disconnect()
            service.stop()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-dir", type=Path)
    parser.add_argument(
        "--include-cluster",
        action="store_true",
        help="Also measure forced cluster mode on the same single device",
    )
    parser.add_argument("--jobs", type=int, default=128)
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--passes", type=int, default=6)
    parser.add_argument(
        "--output", type=Path, default=Path(".bench-cache/single-agent.json")
    )
    parser.add_argument("--child", choices=["previous", "auto", "local", "cluster"])
    args = parser.parse_args()
    if min(args.jobs, args.rounds, args.passes) < 1:
        parser.error("Positive counts required")
    if args.child:
        print(
            json.dumps(
                asyncio.run(
                    sample(
                        Path(os.environ["GPU_TEST_TREE"]),
                        args.jobs,
                        args.passes,
                        args.child,
                    )
                )
            )
        )
        return
    (ROOT / ".bench-cache").mkdir(exist_ok=True)
    modes = ["previous", "auto"] if args.baseline_dir else ["local", "auto"]
    if args.include_cluster:
        modes.append("cluster")
    samples = []
    for i in range(args.rounds):
        for mode in modes[:: 1 if i % 2 == 0 else -1]:
            tree = args.baseline_dir.resolve() if mode == "previous" else ROOT
            if not (tree / "tests/test_scheduler_handlers.py").is_file():
                parser.error("Use an unpacked source tree with tests")
            env = {
                **os.environ,
                "GPU_TEST_TREE": str(tree),
                "PYTHONPATH": os.pathsep.join([str(tree), str(tree / "tests")]),
                "PYTHONDONTWRITEBYTECODE": "1",
            }
            cmd = [
                sys.executable,
                "-B",
                str(Path(__file__).resolve()),
                "--child",
                mode,
                "--jobs",
                str(args.jobs),
                "--passes",
                str(args.passes),
            ]
            p = subprocess.run(
                cmd,
                cwd=ROOT,
                env=env,
                capture_output=True,
                text=True,
                timeout=240,
                check=False,
            )
            if p.returncode:
                raise RuntimeError(p.stderr[-2000:] or p.stdout[-500:])
            row = json.loads(p.stdout.strip().splitlines()[-1])
            samples.append(row)
            print(mode, round(statistics.median(row["jobs_per_s"]), 2), flush=True)
    medians = {
        k: statistics.median(
            v for r in samples if r["mode"] == k for v in r["jobs_per_s"]
        )
        for k in modes
    }
    report = {
        "description": "CPU echo, one worker, real Redis, submission to last result. No CUDA. One warm-up excluded per child.",
        "python": sys.version.split()[0],
        "jobs_per_pass": args.jobs,
        "rounds": args.rounds,
        "passes": args.passes,
        "median_jobs_per_s": medians,
        "change_percent": 100 * (medians["auto"] / medians[modes[0]] - 1),
        "samples": samples,
    }
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(medians, report["change_percent"])


if __name__ == "__main__":
    main()
