#!/usr/bin/env python3
"""Quick batch test script for GPU Utilizer."""

import random
import time

import httpx

try:
    from . import diagnostic_http
except ImportError:  # Running python scripts/<name>.py directly.
    import diagnostic_http

API_BASE = "http://localhost:8000"


def create_task(task_type, index):
    """Create a test task."""
    return {
        "task_id": f"{task_type}_task_{index}_{int(time.time() * 1000)}",
        "task_type": task_type,
        "model": f"test-model-{task_type}",
        "version": "latest",
        "framework": "pytorch",
        "priority": random.choice([1, 2, 3]),
        "timeout": 60,
        "max_retries": 2,
        "memory_estimate": random.randint(512, 2048),
        "batch_size": random.randint(1, 8),
        "requires_model_cache": True,
        "allow_batching": True,
        "data_format": "tensor",
        "user_id": f"test_user_{random.randint(1, 5)}",
        "project_id": f"test_project_{random.randint(1, 3)}",
        "tags": {"test": "batch", "index": str(index)},
    }


def submit_job(task_data):
    """Submit a job to the API."""
    payload = {
        "task": task_data,
        "input_data": f"Test input for {task_data['task_id']}",
        "client_id": "batch_test",
        "client_version": "1.0",
    }

    return diagnostic_http.submit(API_BASE, payload, raw_error=True)


def main():
    """Submit the sample batch and report accepted and failed requests."""
    print("🚀 GPU Utilizer Batch Test")
    print("=" * 50)

    # Test different task types
    task_types = ["inference", "training", "processing", "preprocessing", "custom"]
    jobs_per_type = 5

    submitted_jobs = []
    failed_jobs = []

    for task_type in task_types:
        print(f"\n📤 Submitting {jobs_per_type} {task_type} jobs...")

        for i in range(jobs_per_type):
            task = create_task(task_type, i)
            result = submit_job(task)

            if result["success"]:
                print(f"  ✅ {task['task_id']} → {result['job_id']}")
                submitted_jobs.append(
                    {
                        "task_id": task["task_id"],
                        "job_id": result["job_id"],
                        "type": task_type,
                    }
                )
            else:
                print(f"  ❌ {task['task_id']} → {result['error']}")
                failed_jobs.append(
                    {
                        "task_id": task["task_id"],
                        "error": result["error"],
                        "type": task_type,
                    }
                )

            # Small delay
            time.sleep(0.1)

    print("\n📊 Summary:")
    print(f"  ✅ Submitted: {len(submitted_jobs)}")
    print(f"  ❌ Failed: {len(failed_jobs)}")

    if failed_jobs:
        print("\n❌ Failures:")
        for job in failed_jobs[:3]:  # Show first 3
            print(f"  - {job['task_id']} ({job['type']}): {job['error']}")

    # Check system status
    try:
        response = httpx.get(f"{API_BASE}/status", timeout=5)
        if response.status_code == 200:
            status = response.json()
            print("\n📈 System Status:")
            print(
                f"  Workers: {status.get('total_workers', 0)} total"
                f", {status.get('active_workers', 0)} active"
            )
            print(
                f"  Queue: {status.get('total_queued_tasks', 0)} queued"
                f", {status.get('running_tasks', 0)} running"
            )
        else:
            print(f"\n⚠️ Could not get system status: {response.status_code}")
    except (httpx.HTTPError, ValueError) as e:
        print(f"\n⚠️ Error getting status: {e}")


if __name__ == "__main__":
    main()
