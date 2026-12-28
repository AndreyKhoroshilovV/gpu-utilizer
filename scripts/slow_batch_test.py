#!/usr/bin/env python3
"""Slow batch test with longer running tasks for better monitoring."""

import random
import time

import httpx

try:
    from . import diagnostic_http
except ImportError:  # Running python scripts/<name>.py directly.
    import diagnostic_http

API_BASE = "http://localhost:8000"


def create_slow_task(task_type, index):
    """Create a slower test task."""
    # Make tasks much slower and bigger for monitoring
    return {
        "task_id": f"slow_{task_type}_{index}_{int(time.time() * 1000)}",
        "task_type": task_type,
        "model": f"large-model-{task_type}-v2",
        "version": "latest",
        "framework": "pytorch",
        "priority": random.choice([2, 3, 4]),  # Lower priority = slower queue
        "timeout": 120,
        "max_retries": 2,
        "memory_estimate": random.randint(2048, 8192),  # Bigger memory = slower
        "batch_size": random.randint(8, 32),  # Bigger batches = slower
        "requires_model_cache": True,
        "allow_batching": True,
        "data_format": "tensor",
        "user_id": f"demo_user_{random.randint(1, 3)}",
        "project_id": "monitoring_demo",
        "tags": {
            "demo": "slow_monitoring",
            "index": str(index),
            "expected_duration": "long",
        },
    }


def submit_job(task_data):
    """Submit a job to the API."""
    payload = {
        "task": task_data,
        "input_data": f"Large input dataset for {task_data['task_id']}"
        " with complex processing requirements",
        "client_id": "slow_batch_demo",
        "client_version": "1.0",
    }

    return diagnostic_http.submit(API_BASE, payload, raw_error=True)


def get_status():
    """Get current system status."""
    try:
        response = httpx.get(f"{API_BASE}/status", timeout=5)
        if response.status_code == 200:
            return response.json()
    except (httpx.HTTPError, ValueError):
        pass
    return None


def main():
    """Submit tasks at a controlled pace and display queue progress."""
    print("🐌 GPU Utilizer SLOW Batch Test (for monitoring)")
    print("=" * 60)
    print("This will submit slower tasks that you can monitor in the web UI")
    print("Open http://localhost:8000 to watch them in real-time!")
    print("=" * 60)

    # Submit fewer but slower tasks
    task_types = ["custom", "training", "processing"]  # Slower types
    jobs_per_type = 3
    delay_between_jobs = 2.0  # 2 seconds delay

    submitted_jobs = []

    for task_type in task_types:
        print(f"\n📤 Submitting {jobs_per_type} SLOW {task_type} jobs...")

        for i in range(jobs_per_type):
            task = create_slow_task(task_type, i)
            result = submit_job(task)

            if result["success"]:
                print(f"  ✅ {task['task_id']}")
                print(f"     → Job ID: {result['job_id']}")
                print(
                    f"     → Memory: {task['memory_estimate']}MB, Batch: {task['batch_size']}"
                )
                submitted_jobs.append(result["job_id"])
            else:
                print(f"  ❌ {task['task_id']} → {result['error']}")

            # Show current status
            status = get_status()
            if status:
                print(
                    f"     📊 Queue: {status.get('total_queued_tasks', 0)} | "
                    f"Running: {status.get('running_tasks', 0)} | "
                    f"Workers: {status.get('active_workers', 0)}/{status.get('total_workers', 0)}"
                )

            print(f"  ⏱️ Waiting {delay_between_jobs}s before next job...")
            time.sleep(delay_between_jobs)

    print(f"\n🎯 Submitted {len(submitted_jobs)} slow jobs!")
    print("🌐 Check http://localhost:8000 to monitor execution!")

    # Monitor for a bit
    print("\n👀 Monitoring for 30 seconds...")
    for i in range(6):
        time.sleep(5)
        status = get_status()
        if status:
            queue_total = sum(
                q.get("completed_count", 0) + q.get("failed_count", 0)
                for q in status.get("queue_stats", {}).values()
            )
            print(
                f"  📊 [{i * 5 + 5}s] Queue: {status.get('total_queued_tasks', 0)} | "
                f"Running: {status.get('running_tasks', 0)} | "
                f"Total Processed: {queue_total}"
            )


if __name__ == "__main__":
    main()
