"""Bounded local timings and aggregation across live execution agents."""

from __future__ import annotations

import math
import socket
import time
from collections import defaultdict, deque
from collections.abc import Iterable
from typing import Any

from ..models.task import GPUStatusInfo, JobResult, JobStatus, SystemStatus
from ..models.worker import WorkerStatus, has_telemetry
from ..workers.worker_pool import WorkerPool

_WORKER_SUMS = (
    "model_cache_hits",
    "model_loads",
    "model_load_ms",
    "model_evictions",
    "model_offloads",
    "model_restores",
    "cuda_stream_batches",
    "batch_items",
    "batches",
    "oom_count",
    "gpu_seconds",
    "cuda_graph_captures",
    "cuda_graph_replays",
    "cuda_graph_fallbacks",
    "cpu_prepare_seconds",
    "cpu_finalize_seconds",
    "transfer_seconds",
    "pinned_pool_hits",
    "pinned_pool_misses",
    "shared_memory_bytes",
    "shared_memory_inputs",
    "shared_memory_fallbacks",
    "process_restarts",
)
_AGENT_SUMS = _WORKER_SUMS + (
    "idle_with_pending_seconds",
    "execution_errors",
    "completed",
    "yielded",
    "throughput",
    "batch_capacity",
    "scheduled",
    "pinned_pool_mb",
    "model_cpu_mb",
    "mps_workers",
)


def _percentiles(values: Iterable[float]) -> dict:
    samples = sorted(values)
    return {
        f"p{p}": (
            round(samples[math.ceil(p * len(samples) / 100) - 1], 3) if samples else 0
        )
        for p in (50, 95, 99)
    }


class AgentMetrics:
    """Accumulate execution and scheduling measurements for one agent."""

    def __init__(self, gpu_hourly_rates: dict[int, float] | None = None) -> None:
        self.start = time.monotonic()
        self.gpu_hourly_rates = dict(gpu_hourly_rates or {})
        self.counters: defaultdict[str, float] = defaultdict(int)
        self.queue_ms: deque[float] = deque(maxlen=256)
        self.total_ms: deque[float] = deque(maxlen=256)
        self.idle_since: dict[int, float] = {}
        self.peak_mb = 0

    def idle(self, pool: WorkerPool, pending: bool) -> None:
        """Count GPU-seconds with pending work and no reserving process."""
        now = time.perf_counter()
        busy = {pool.worker_assignments[w][0] for w in pool.busy_workers}
        for gpu in pool.gpu_ids:
            if pending and gpu not in busy:
                self.idle_since.setdefault(gpu, now)
            elif gpu in self.idle_since:
                self.counters["idle_with_pending_seconds"] += now - self.idle_since.pop(
                    gpu
                )

    def finish(self, result: JobResult, queue_time: float) -> None:
        """Record end-to-end timing and outcome counters for one completed attempt."""
        if result.status == JobStatus.COMPLETED:
            self.counters["completed"] += 1
        elif result.status == JobStatus.YIELDED:
            self.counters["yielded"] += 1
        elif result.status in (JobStatus.FAILED, JobStatus.TIMEOUT):
            self.counters["execution_errors"] += 1
        self.queue_ms.append(queue_time * 1000)
        self.total_ms.append((queue_time + (result.execution_time or 0)) * 1000)
        self.peak_mb = max(self.peak_mb, result.peak_memory_mb or 0)

    def snapshot(
        self, agent_id: str, pool: WorkerPool, reserved: dict[int, int]
    ) -> dict:
        """Combine current and retired worker metrics in an agent report."""
        now = time.monotonic()
        counters = self.counters.copy()
        counters.update(pool.retired_metrics)
        # Idle gaps between batches may be shorter than a Windows clock tick.
        idle_now = time.perf_counter()
        counters["idle_with_pending_seconds"] += sum(
            idle_now - t for t in self.idle_since.values()
        )
        counters["throughput"] = counters["completed"] / max(1.0, now - self.start)
        profiles: dict[str, Any] = (
            {"retired": pool.retired_profiles} if pool.retired_profiles else {}
        )
        workers = []
        events = list(getattr(pool, "retired_model_events", ()))
        counters["pinned_pool_mb"] = 0.0
        counters["model_cpu_mb"] = 0
        counters["mps_workers"] = 0
        for wid, worker in pool.workers.items():
            row = worker.get_info().model_dump(mode="json", exclude={"gpu_info"})
            row["agent_id"] = agent_id
            row["resident_models"] = sorted(worker.resident_models)
            if wid in pool.busy_workers:
                row["status"] = WorkerStatus.BUSY.value
                row["current_task_id"] = pool.busy_workers[wid].task_id
            workers.append(row)
            stats = worker.metrics()
            row["process_peak_mb"] = stats.get("process_peak_mb", 0)
            row["pinned_pool_mb"] = stats.get("pinned_pool_mb", 0)
            row["process_restarts"] = stats.get("process_restarts", 0)
            events.extend(stats.get("model_events", []))
            counters["pinned_pool_mb"] += stats.get("pinned_pool_mb", 0)
            counters["mps_workers"] += int(
                row.get("worker_config", {}).get("mps") == "enabled"
            )
            row["model_cpu_mb"] = sum(
                m["memory_mb"]
                for m in stats.get("resident_models", [])
                if m.get("on_cpu")
            )
            counters["model_cpu_mb"] += row["model_cpu_mb"]
            profiles[wid] = stats.get("profiles", {})
            for key in _WORKER_SUMS:
                counters[key] += stats.get(key, 0)
        devices = []
        samples = pool.gpu_info()
        for gpu in pool.gpu_ids:
            sample = samples.get(gpu)
            real = sample if sample and has_telemetry(sample) else None
            rate = self.gpu_hourly_rates.get(gpu)
            has_process = any(gpu in ids for ids in pool.worker_assignments.values())
            devices.append(
                GPUStatusInfo(
                    gpu_id=gpu,
                    agent_id=agent_id,
                    telemetry_available=real is not None,
                    utilization_available=real is not None
                    and real.utilization_available,
                    device_uuid=sample.device_uuid if sample else None,
                    parent_uuid=sample.parent_uuid if sample else None,
                    hourly_rate_usd=rate,
                    estimated_cost_usd=(
                        rate * (now - self.start) / 3600 if rate is not None else None
                    ),
                    name=sample.name if sample else f"GPU {gpu}",
                    utilization=real.utilization if real else 0.0,
                    memory_used=real.memory_used if real else 0,
                    memory_total=real.memory_total if real else 0,
                    temperature=real.temperature if real else None,
                    power_draw=real.power_draw if real else None,
                    compute_capability=real.compute_capability if real else "unknown",
                    cuda_cores=real.cuda_cores if real else None,
                    cuda_cores_source=real.cuda_cores_source if real else None,
                    status=(
                        "busy"
                        if gpu in reserved
                        else "available"
                        if has_process
                        else "idle"
                    ),
                ).model_dump(mode="json")
            )
        return {
            "agent_id": agent_id,
            "hostname": socket.gethostname(),
            "workers": workers,
            "gpus": devices,
            "scaling": pool.get_scaling_info(),
            "reserved_mb": reserved,
            "metrics": {
                **counters,
                "profiles": profiles,
                "model_events": sorted(events, key=lambda e: e["timestamp"])[-256:],
                "peak_memory_mb": self.peak_mb,
                "latency_ms": _percentiles(self.total_ms),
                "queue_latency_ms": _percentiles(self.queue_ms),
            },
            "recent_ms": {
                "latency": list(self.total_ms),
                "queue_latency": list(self.queue_ms),
            },
        }


def _cost(agents: list[dict]) -> dict:
    """Estimate wall-clock cost per leased device, even with overlapping workers."""
    devices = [gpu for agent in agents for gpu in agent["gpus"]]
    priced = [gpu for gpu in devices if gpu.get("estimated_cost_usd") is not None]
    # External inference services don't report a leased GPU or its rate.
    completed = sum(
        agent["metrics"].get("completed", 0) for agent in agents if agent["gpus"]
    )
    estimate = sum(gpu["estimated_cost_usd"] for gpu in priced)
    complete = bool(priced) and len(priced) == len(devices)
    return {
        "priced_devices": len(priced),
        "unpriced_devices": len(devices) - len(priced),
        "hourly_usd": sum(gpu["hourly_rate_usd"] for gpu in priced) if priced else None,
        "estimated_usd": estimate if priced else None,
        "usd_per_completed_job": (
            estimate / completed if complete and completed else None
        ),
    }


def system_status(agents: list[dict], queue_stats: dict, uptime: float) -> SystemStatus:
    """Merge active agent reports with queue counters."""
    workers = [row for a in agents for row in a["workers"]]
    gpus = [device for a in agents for device in a["gpus"]]
    physical = [g for g in gpus if g["telemetry_available"]]
    sampled = [g for g in physical if g.get("utilization_available", True)]
    reports = [a["metrics"] for a in agents]
    metrics = {k: sum(row.get(k, 0) for row in reports) for k in _AGENT_SUMS}
    metrics["agent_count"] = len(agents)
    metrics["profiles"] = {a["agent_id"]: a["metrics"]["profiles"] for a in agents}
    metrics["prediction"] = {
        a["agent_id"]: a["metrics"].get("prediction", {}) for a in agents
    }
    metrics["cost"] = _cost(agents)
    metrics["scheduling"] = {
        a["agent_id"]: a["metrics"].get("scheduling", {}) for a in agents
    }
    metrics["model_events"] = sorted(
        [
            dict(e, agent_id=a["agent_id"])
            for a in agents
            for e in a["metrics"].get("model_events", [])
        ],
        key=lambda e: e["timestamp"],
    )[-256:]
    metrics["redis_seconds"] = sum(
        row.get("redis", {}).get("seconds", 0) for row in reports
    )
    metrics["retries"] = sum(getattr(q, "retries", 0) for q in queue_stats.values())
    metrics["lost_leases"] = sum(
        getattr(q, "lost_leases", 0) for q in queue_stats.values()
    )
    remaining = sum(q.pending_count + q.running_count for q in queue_stats.values())
    metrics["eta_seconds"] = (
        remaining / metrics["throughput"]
        if metrics["throughput"]
        else (None if remaining else 0)
    )
    metrics["utilization_samples"] = len(sampled)
    metrics["peak_memory_mb"] = max(
        (row["peak_memory_mb"] for row in reports), default=0
    )
    metrics["model_cache_hit_rate"] = metrics["model_cache_hits"] / max(
        1, metrics["model_cache_hits"] + metrics["model_loads"]
    )
    metrics["batch_fill_ratio"] = metrics["batch_items"] / max(
        1, metrics["batch_capacity"]
    )
    metrics["gpu_seconds_per_job"] = metrics["gpu_seconds"] / max(
        1, metrics["completed"]
    )
    for kind in ("latency", "queue_latency"):
        metrics[f"{kind}_ms"] = _percentiles(
            v for a in agents for v in a.get("recent_ms", {}).get(kind, [])
        )
    return SystemStatus(
        total_workers=len(workers),
        active_workers=sum(w["status"] in ("idle", "busy") for w in workers),
        idle_workers=sum(w["status"] == "idle" for w in workers),
        failed_workers=sum(w["status"] in ("failed", "zombie") for w in workers),
        total_queued_tasks=sum(q.pending_count for q in queue_stats.values()),
        running_tasks=sum(q.running_count for q in queue_stats.values()),
        queue_stats={int(p): q for p, q in queue_stats.items()},
        gpu_count=len(gpus),
        gpu_utilization=sum(g["utilization"] for g in sampled) / max(1, len(sampled)),
        gpu_memory_used=sum(g["memory_used"] for g in physical),
        gpu_memory_total=sum(g["memory_total"] for g in physical),
        gpus=gpus,
        workers=workers,
        metrics=metrics,
        uptime=uptime,
        throughput=metrics["throughput"],
        error_rate=100 * metrics["execution_errors"] / max(1, metrics["scheduled"]),
    )
