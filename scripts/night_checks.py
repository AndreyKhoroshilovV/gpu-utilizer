"""Independent local policy, Redis, interface and logical-device exercises."""

from __future__ import annotations

import asyncio
import os
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

from gpu_utilizer import GPUTask, JobResult, JobStatus
from gpu_utilizer.api.metrics import prometheus
from gpu_utilizer.core.placement import DeviceIndex
from gpu_utilizer.core.prediction import ResourcePredictor
from gpu_utilizer.core.queue_manager import QueueManager
from gpu_utilizer.core.scheduler import GPUScheduler
from scripts import cluster_benchmark as cb
from scripts import cluster_recovery
from scripts.load_redis import PrivateRedis
from scripts.night_data import dump, read
from scripts.night_report_ledger import accounting

ROOT = Path(__file__).resolve().parents[1]
SIZES = (
    (1, 1),
    (2, 1),
    (8, 1),
    (32, 1),
    (128, 1),
    (512, 1),
    (1000, 1),
    (8, 4),
    (128, 8),
    (1000, 8),
)


def predictions():
    results = []
    for users in (1, 16, 256, 257, 1000):
        p = ResourcePredictor()
        errors = []
        for i in range(1200):
            t = GPUTask(
                model="repeat", handler="schedule.quick", user_id=f"u{i % users}"
            )
            pred = p.predict(0, t, 1).execution_ms
            if pred is not None:
                errors.append(abs(pred - 50))
            p.observe(
                0,
                t,
                1,
                JobResult(
                    job_id="j",
                    task_id=t.task_id,
                    status=JobStatus.COMPLETED,
                    execution_time=0.05,
                    peak_memory_mb=100,
                ),
            )
        results.append(
            dict(
                users=users,
                predictions=len(errors),
                samples=1200,
                mae=statistics.mean(errors) if errors else None,
            )
        )
    return results


def decisions(profile):
    from gpu_utilizer.core.agent_registry import AgentRegistry

    def device(name, rate, ms, warm, **extra):
        registry = AgentRegistry(QueueManager(), name, [0])
        registry.devices = {0: name}
        d = cb.snapshot(
            registry,
            dict(profile, service_ms=ms),
        )["inventory"][0]
        if not warm:
            d["models"] = []
        d.update(hourly_rate=rate, **extra)
        return d

    task = cb._task(profile)
    task.model_memory_mb = 100
    a = device("cold", 1, 15, False)
    b = device("warm", 4, 24, True)
    cases = [
        ("cold-cheap", [a, b], None),
        ("memory", [dict(a, memory_free=12), b], None),
        (
            "MIG-1g.synthetic",
            [dict(a, device_uuid="MIG-test", memory_free=40), b],
            None,
        ),
        ("queue", [a, dict(b, available_ms=200)], None),
        ("deadline", [a, b], 30),
        ("none", [], None),
    ]
    rows = []
    for name, devices, deadline in cases:
        for policy in ("cost", "latency", "throughput", "consolidation"):
            idx = DeviceIndex()
            idx.update(devices)
            dec = idx.select(task, 1, policy, diagnostics=True, remaining_ms=deadline)
            chosen = dec.offers[0].agent_id if dec.offers else None
            expected = None
            if devices:
                # Single-item, no eviction, cold load at 2 MiB/ms. USD/hour.
                manual = [(65, 1, "cold"), (224 if name == "queue" else 24, 4, "warm")]
                if name in ("memory", "MIG-1g.synthetic"):
                    manual = manual[1:]
                expected = min(
                    manual,
                    key=lambda x: (
                        bool(deadline and x[0] > deadline),
                        policy == "consolidation" and x[2] != "warm",
                        x[0] * (x[1] if policy == "cost" else 1),
                    ),
                )[2]
            rows.append(
                dict(
                    case=name,
                    strategy=policy,
                    chosen=chosen,
                    expected=expected,
                    matches=expected == chosen,
                    decision=dec.explain(),
                )
            )
    return rows


async def simulate(out):
    m = read(out / "manifest.json")
    profile = dict(
        cb.profile(),
        model="whisper-asr",
        service_ms=m["reference"][0]["median"],
        samples=20,
        source="manifest reference solo FP16 including preprocessing",
        engine="pytorch",
        mode="single",
    )
    dump(out / "policy-cases.json", decisions(profile))
    original = cb.snapshot

    def hetero(reg, p):
        res = original(reg, p)
        for d in res["inventory"]:
            code = (int(d["agent_id"].split("-")[-1]) + d["gpu_id"]) % 3
            d["name"] = [
                "3070 measured",
                "synthetic fast",
                "synthetic small partition",
            ][code]
            d.update(
                memory_total=[8192, 40960, 5120][code],
                memory_free=[6144, 32768, 4096][code],
                hourly_rate=[0.5, 2, 0.25][code],
            )
            for value in d["estimates"].values():
                value["times"]["1"] *= [1, 0.5, 1.5][code]
        return res

    for name, fn, sizes in (
        ("homogeneous", original, SIZES),
        ("heterogeneous", hetero, SIZES),
    ):
        before = time.perf_counter()
        with (
            patch.object(cb, "snapshot", fn),
            patch.object(cb, "profile", lambda: profile),
        ):
            stats: dict = dict(
                kind="synthetic control plane, no GPU execution",
                replay=profile,
                results=[],
                failed=[],
            )
            for size in sizes:
                try:
                    step = await cb.run((size,), 40)
                    stats["results"].extend(step["results"])
                    stats.update(
                        redis=step["results"][0]["redis"],
                        python=step["python"],
                        system=step["system"],
                    )
                except Exception as exc:
                    stats["failed"].append(
                        dict(agents=size[0], width=size[1], error=type(exc).__name__)
                    )
                dump(out / f"simulation-{name}.json", stats)
        stats.update(
            scales=[1, 0.5, 1.5] if name == "heterogeneous" else [1],
            usd_hour=[0.5, 2, 0.25] if name == "heterogeneous" else None,
            wall_s=time.perf_counter() - before,
            telemetry="initial publication plus controlled invalidation; no background publishing",
            cpu_scope="Generator and scheduler in same process. Loopback Redis measured separately.",
        )
        dump(out / f"simulation-{name}.json", stats)


async def real(url, n, shared, quota=False):
    q = QueueManager(
        redis_url=url,
        namespace=f"private:{n}:{shared}:{quota}",
        user_limit=1 if quota else None,
    )
    await q.connect()
    sched = GPUScheduler(
        q,
        max_workers=1,
        auto_scaling=False,
        handler_modules=["test_scheduler_handlers"],
    )
    try:
        count = 4 if quota else 16 if n == 16 else 1000
        requests = []
        for i in range(count):
            u = f"u{i // 2 if quota else i % n}"
            requests.append(
                (
                    GPUTask(
                        model="test",
                        handler="schedule.shared" if shared else "schedule.quick",
                        user_id=u,
                        team_id="a",
                        project_id="p",
                        memory_estimate=1,
                        max_batch_size=16,
                        max_batch_wait_ms=0,
                    ),
                    i,
                )
            )
        ids = []
        for i in range(0, count, 128):
            jobs, err = await q.submit_batch(requests[i : i + 128])
            assert err is None
            ids.extend(jobs)
        await sched.start()
        widths = []
        for i in range(0, len(ids), 128):
            async for group in q.watch_results(ids[i : i + 128]):
                for result in group:
                    j = ids.index(result.job_id)
                    assert result.result_data == (
                        [requests[j][0].user_id, j, result.batch_size] if shared else j
                    )
                    widths.append(result.batch_size)
        status = await sched.get_system_status()
        metrics = prometheus(status)
        return dict(
            n=n,
            quota=quota,
            share=shared,
            results=len(widths),
            batches=status.metrics["batches"],
            max_width=max(widths),
            series=len(
                {
                    line.split(" ")[0]
                    for line in metrics.splitlines()
                    if line and not line.startswith("#")
                }
            ),
            user_labels=any(
                user in metrics for user in ("user_id=", "tenant_id=", "project_id=")
            ),
        )
    finally:
        await sched.stop()
        await q.disconnect()


async def caps(url):
    result = []
    for scope in ("user", "project", "team"):
        limit: dict = {scope + "_limit": 1}
        owner: dict = {scope + "_id": "limited"}
        first, second = (
            QueueManager(
                redis_url=url,
                namespace="private:limit:" + scope,
                **limit,
            )
            for _ in range(2)
        )
        await asyncio.gather(first.connect(), second.connect())
        try:
            jobs = [GPUTask(model="test", handler="echo", **owner) for _ in range(2)]
            ids, err = await first.submit_batch([(t, None) for t in jobs])
            assert not err
            a, b = await asyncio.gather(
                first.claim_task(ids[0], "left"), second.claim_task(ids[1], "right")
            )
            result.append(
                dict(
                    scope=scope,
                    limit=1,
                    requests=2,
                    claimed=int(bool(a)) + int(bool(b)),
                )
            )
        finally:
            await asyncio.gather(first.disconnect(), second.disconnect())
    return result


async def checks(out):
    result = dict(predictor=predictions())
    try:
        result["recovery"] = await cluster_recovery.run()
    except Exception as exc:
        result["recovery"] = dict(error=type(exc).__name__)
    with tempfile.TemporaryDirectory() as tmp:
        service = PrivateRedis(Path(tmp))
        try:
            await service.start()
            metrics = []
            result["redis"] = metrics
            for name, fn in [("caps", caps), ("accounting", accounting)]:
                try:
                    result[name] = await fn(service.url)
                except Exception as exc:
                    result[name] = dict(error=type(exc).__name__)
            dump(out / "integration.json", result)
            for n, shared, quota in (
                (16, False, False),
                (16, True, False),
                (2, True, True),
                (1, True, False),
                (1000, True, False),
            ):
                try:
                    metrics.append(
                        await asyncio.wait_for(real(service.url, n, shared, quota), 80)
                    )
                except Exception as exc:
                    metrics.append(
                        dict(n=n, quota=quota, share=shared, error=type(exc).__name__)
                    )
                dump(out / "integration.json", result)
            result.update(redis=metrics)
            dump(out / "integration.json", result)
            env = dict(
                os.environ,
                GPU_UTILIZER_TEST_REDIS_URL=service.url,
                GPU_UTILIZER_TEST_LOAD="1",
            )
            suites = dict(
                ownership="tenancy accounting auth access_keys",
                controls="consolidation providers cluster forecast cpu_tuning agent_registry cluster_hosts",
                interfaces="cluster_dashboard cluster_contract live grpc cli_commands api_integration local",
                faults="queue_redis worker_recovery queue_recovery_edges scheduler reliable_queue",
                runner="night",
            )
            for name, modules in suites.items():
                env["PYTHONPATH"] = os.environ["PYTHONPATH"]
                if name == "controls":
                    env["PYTHONPATH"] += os.pathsep + str(
                        ROOT / ".bench-cache/provider-sdk"
                    )
                paths = [f"tests/test_{n}.py" for n in modules.split()]
                command = [
                    sys.executable,
                    "-B",
                    "-m",
                    "pytest",
                    "-o",
                    "addopts=",
                    "-p",
                    "no:cacheprovider",
                    "-v",
                    "--disable-warnings",
                    "--tb=short",
                    "-m",
                    "not gpu",
                    *paths,
                ]
                res = subprocess.run(
                    command,
                    cwd=ROOT,
                    env=env,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    errors="replace",
                    timeout=430,
                )
                result[name] = dict(
                    exit=res.returncode,
                    evidence={
                        test_line.split(" ")[0]: next(
                            (
                                status
                                for status in ("PASSED", "SKIPPED", "FAILED", "ERROR")
                                if status in test_line
                            ),
                            "other",
                        )
                        for test_line in res.stdout.splitlines()
                        if test_line.startswith("tests/test_")
                    },
                    paths=paths,
                    summary=res.stdout.strip().splitlines()[-1][:160],
                    failures=[
                        item.split(" - ")[0]
                        for item in res.stdout.splitlines()
                        if item.startswith("FAILED tests/")
                    ],
                )
                dump(out / "integration.json", result)
        finally:
            service.stop()


async def inference(out):
    """Time the common forward separately on prepared, device-resident inputs."""
    import torch

    from scripts.night_data import MICRO, dist
    from scripts.night_models import MODELS, check, forward, load, read_input

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    summary = []
    for k, name in enumerate(MODELS):
        net = load(k)
        for width in (1, MICRO[k]):
            controls = [i % 2 for i in range(width)]
            raw = [read_input(k, v) for v in controls]
            x = raw if k == 3 else torch.stack(raw).cuda()
            samples = []
            cpu = []
            for j in range(22):
                begin, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
                start = time.perf_counter()
                begin.record()
                value = forward(k, net, x)
                end.record()
                end.synchronize()
                elapsed = (time.perf_counter() - start) * 1000
                assert all(row["valid"] for row in check(k, value, controls))
                if j >= 2:
                    samples.append(begin.elapsed_time(end))
                    cpu.append(elapsed)
            summary.append(
                dict(
                    model=name,
                    width=width,
                    event_ms=samples,
                    wall_ms=cpu,
                    event=dist(samples),
                    wall=dist(cpu),
                    jobs_s=width * 1000 / statistics.mean(cpu),
                )
            )
            dump(out / "inference.json", summary)
        del net
        torch.cuda.empty_cache()


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT / "tests"))
    os.environ["PYTHONPATH"] += os.pathsep + str(ROOT / "tests")
    asyncio.run(
        {"checks": checks, "simulation": simulate, "inference": inference}[sys.argv[1]](
            Path(sys.argv[2])
        )
    )
