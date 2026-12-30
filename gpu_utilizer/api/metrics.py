"""Prometheus text exposition from a single scheduler snapshot."""

from collections import Counter

from ..models.task import SystemStatus


def prometheus(status: SystemStatus) -> str:
    """Render system and queue counters in the Prometheus text format."""
    values: list[str] = []

    def sample(name: str, value: object, **labels: object) -> None:
        if not isinstance(value, (int, float)):
            return
        tags = ",".join(f'{key}="{escape(str(val))}"' for key, val in labels.items())
        suffix = "{" + tags + "}" if labels else ""
        values.append(f"gpu_utilizer_{name}{suffix} {float(value):.16g}")

    def escape(value: str) -> str:
        return value.replace("\\", "\\\\").replace("\n", "\\n").replace('"', '\\"')

    for key in (
        "total_workers",
        "active_workers",
        "idle_workers",
        "failed_workers",
        "total_queued_tasks",
        "running_tasks",
        "gpu_count",
        "throughput",
        "error_rate",
    ):
        sample(key, getattr(status, key))
    metrics = status.metrics
    # Default agent IDs change on restart. Use a physical device identity or
    # the server-local index, and suppress ambiguous series on old snapshots.
    servers = metrics.get("server_ids", {})
    identities = [
        (
            gpu.device_uuid,
            None if gpu.device_uuid else servers.get(gpu.agent_id),
            gpu.gpu_id,
        )
        for gpu in status.gpus
    ]
    identity_counts = Counter(identities)
    for gpu, identity in zip(status.gpus, identities, strict=True):
        if identity_counts[identity] > 1:
            continue
        uuid, server, index = identity
        labels = {"device_uuid": uuid or "", "server_id": server or "", "gpu_id": index}
        sample("telemetry_available", gpu.telemetry_available, **labels)
        sample(
            "utilization_available",
            gpu.telemetry_available and gpu.utilization_available,
            **labels,
        )
        sample("hourly_rate_usd", gpu.hourly_rate_usd, **labels)
        sample("estimated_cost_usd", gpu.estimated_cost_usd, **labels)
        if gpu.telemetry_available:
            if gpu.utilization_available:
                sample("utilization_percent", gpu.utilization, **labels)
            sample("memory_used_mb", gpu.memory_used, **labels)
            sample("memory_total_mb", gpu.memory_total, **labels)
            sample("temperature_celsius", gpu.temperature, **labels)
            sample("power_watts", gpu.power_draw, **labels)
    for priority, counts in status.queue_stats.items():
        for key in (
            "pending_count",
            "running_count",
            "completed_count",
            "failed_count",
        ):
            sample("queue_" + key, getattr(counts, key), priority=priority)
    for metric, value in metrics.get("cluster", {}).items():
        sample("cluster_" + metric, value)
    # A reservation lives for exactly one claimed attempt's lease.
    sample("cluster_reservation_expirations", metrics.get("lost_leases"))
    for key in (
        "agent_count",
        "model_cache_hits",
        "model_loads",
        "model_load_ms",
        "model_evictions",
        "model_offloads",
        "model_restores",
        "model_cpu_mb",
        "cuda_stream_batches",
        "mps_workers",
        "batches",
        "batch_items",
        "oom_count",
        "gpu_seconds",
        "cuda_graph_captures",
        "cuda_graph_replays",
        "cuda_graph_fallbacks",
        "pinned_pool_hits",
        "pinned_pool_misses",
        "pinned_pool_mb",
        "process_restarts",
        "lost_leases",
        "retries",
        "cpu_prepare_seconds",
        "cpu_decode_seconds",
        "cpu_finalize_seconds",
        "transfer_seconds",
        "redis_seconds",
        "shared_memory_bytes",
        "shared_memory_inputs",
        "shared_memory_fallbacks",
        "eta_seconds",
        "idle_with_pending_seconds",
        "execution_errors",
        "peak_memory_mb",
        "model_cache_hit_rate",
        "batch_fill_ratio",
        "gpu_seconds_per_job",
    ):
        sample(key, metrics.get(key))
    for key in ("priced_devices", "unpriced_devices", "usd_per_completed_job"):
        sample(key, metrics.get("cost", {}).get(key))
    reports = metrics.get("prediction", {}).values()
    for key in (
        "profiles",
        "trained_profiles",
        "observations",
        "time_predictions",
        "memory_predictions",
        "cost_placements",
    ):
        measurements = [
            report[key]
            for report in reports
            if isinstance(report.get(key), (int, float))
        ]
        if measurements:
            sample("prediction_" + key, sum(measurements))
    for key in ("queue_latency_ms", "latency_ms"):
        for bucket in ("p50", "p95", "p99"):
            sample(key, metrics.get(key, {}).get(bucket), quantile="0." + bucket[1:])
    return "\n".join(values) + "\n"
