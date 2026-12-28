#!/usr/bin/env python3
"""Exercise several GPU Utilizer workloads."""

import random
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import httpx

try:
    from . import diagnostic_http
except ImportError:  # Running python scripts/<name>.py directly.
    import diagnostic_http

API_BASE = "http://localhost:8000"


def create_realistic_task(task_type, index, priority=None):
    """Build a representative task."""
    priorities = [
        0,
        1,
        2,
        3,
        4,
    ]  # REALTIME, INTERACTIVE, BATCH, BACKGROUND, BEST_EFFORT

    if priority is None:
        priority = random.choice(priorities)

    # Choose parameters for each task type
    task_configs = {
        "inference": {
            "memory_estimate": random.randint(512, 2048),
            "batch_size": random.randint(1, 8),
            "timeout": 30,
            "model": f"resnet{random.choice([18, 34, 50])}",
        },
        "training": {
            "memory_estimate": random.randint(2048, 8192),
            "batch_size": random.randint(8, 64),
            "timeout": 120,
            "model": f"bert-{random.choice(['base', 'large'])}",
        },
        "processing": {
            "memory_estimate": random.randint(1024, 4096),
            "batch_size": random.randint(4, 32),
            "timeout": 60,
            "model": f"vgg{random.choice([16, 19])}",
        },
    }

    config = task_configs.get(task_type, task_configs["inference"])

    return {
        "task_id": f"real_{task_type}_{index}_{int(time.time() * 1000)}",
        "task_type": task_type,
        "model": config["model"],
        "version": "latest",
        "framework": random.choice(["pytorch", "tensorflow", "onnx"]),
        "priority": priority,
        "timeout": config["timeout"],
        "max_retries": 3,
        "memory_estimate": config["memory_estimate"],
        "batch_size": config["batch_size"],
        "requires_model_cache": True,
        "allow_batching": task_type
        != "training",  # Training typically runs without batching
        "data_format": "tensor",
        "user_id": f"user_{random.randint(1, 10)}",
        "project_id": f"project_{random.choice(['ml', 'cv', 'nlp', 'rl'])}",
        "tags": {
            "environment": "production",
            "priority_reason": random.choice(
                ["user_request", "scheduled", "batch_job"]
            ),
            "expected_load": random.choice(["light", "medium", "heavy"]),
        },
    }


def submit_job(task_data):
    """Submit a job through the API."""
    # Use representative inputs
    input_data_samples = {
        "inference": f"Image classification task with {task_data['batch_size']} images",
        "training": f"Training dataset with {random.randint(1000, 10000)} samples",
        "processing": f"Signal processing with {random.randint(100, 1000)} data points",
    }

    payload = {
        "task": task_data,
        "input_data": input_data_samples.get(
            task_data["task_type"], "Generic input data"
        ),
        "client_id": "real_world_test",
        "client_version": "1.0",
    }

    try:
        response = httpx.post(f"{API_BASE}/jobs", json=payload, timeout=10)
        if response.status_code == 200:
            result = response.json()
            return {
                "success": True,
                "job_id": result.get("job_id"),
                "task_data": task_data,
            }
        return {
            "success": False,
            "error": f"HTTP {response.status_code}: {response.text}",
            "task_data": task_data,
        }
    except (httpx.HTTPError, ValueError) as e:
        return {"success": False, "error": str(e), "task_data": task_data}


def get_system_status():
    """Fetch server status."""
    return diagnostic_http.get_json(API_BASE, "status")


def get_recent_jobs():
    """Fetch recent jobs."""
    return diagnostic_http.recent_jobs(API_BASE, 10)


def test_concurrent_submission():
    """Test concurrent submissions."""
    print("\n🚀 === CONCURRENT SUBMISSION TEST ===")

    # Create a mix of tasks
    tasks = []
    for i in range(15):
        task_type = random.choice(["inference", "training", "processing"])
        priority = random.choice([0, 1, 2, 3, 4])
        tasks.append(create_realistic_task(task_type, i, priority))

    # Submit concurrently
    submitted_jobs = []
    failed_jobs = []

    with ThreadPoolExecutor(max_workers=5) as executor:
        # Submitting all jobs concurrently
        future_to_task = {executor.submit(submit_job, task): task for task in tasks}

        for future in as_completed(future_to_task):
            result = future.result()
            if result["success"]:
                submitted_jobs.append(result)
                task = result["task_data"]
                print(
                    f"  ✅ {task['task_type']:<11} | Priority: {task['priority']}"
                    f" | Memory: {task['memory_estimate']:>4}MB | Job: {result['job_id'][:20]}..."
                )
            else:
                failed_jobs.append(result)
                task = result["task_data"]
                print(
                    f"  ❌ {task['task_type']:<11} | Priority: {task['priority']}"
                    f" | Error: {result['error'][:50]}..."
                )

    print(f"\n📊 Results: {len(submitted_jobs)} submitted, {len(failed_jobs)} failed")
    return submitted_jobs, failed_jobs


def monitor_execution(duration=30):
    """Monitor job execution."""
    print(f"\n👁️ === MONITORING JOBS ({duration}s) ===")

    start_time = time.time()
    while time.time() - start_time < duration:
        status = get_system_status()
        recent_jobs = get_recent_jobs()

        if status:
            print(
                f"  📊 [{int(time.time() - start_time):>2}s] "
                f"Queue: {status.get('total_queued_tasks', 0):>2} | "
                f"Running: {status.get('running_tasks', 0):>2} | "
                f"Workers: {status.get('active_workers', 0)}/{status.get('total_workers', 0)} | "
                f"Recent jobs: {len(recent_jobs):>2}"
            )

            # Summarize jobs by priority
            queue_stats = status.get("queue_stats", {})
            if queue_stats:
                priority_summary = []
                for priority, stats in queue_stats.items():
                    if (
                        stats.get("pending_count", 0) > 0
                        or stats.get("running_count", 0) > 0
                    ):
                        priority_summary.append(
                            f"P{priority}: {stats.get('pending_count', 0)}"
                            f"+{stats.get('running_count', 0)}"
                        )

                if priority_summary:
                    print(f"    🎯 Active queues: {', '.join(priority_summary)}")

        time.sleep(2)


def analyze_results():
    """Analyze the execution results."""
    print("\n📈 === RESULTS ===")

    recent_jobs = get_recent_jobs()
    if not recent_jobs:
        print("  ⚠️ No recent job data")
        return

    # Count jobs by status
    status_counts = {}
    task_type_counts = {}
    priority_counts = {}

    for job in recent_jobs:
        status = job.get("status", "unknown")
        task_type = (
            job.get("task_id", "").split("_")[1]
            if "_" in job.get("task_id", "")
            else "unknown"
        )
        priority = job.get("priority", "unknown")

        status_counts[status] = status_counts.get(status, 0) + 1
        task_type_counts[task_type] = task_type_counts.get(task_type, 0) + 1
        priority_counts[priority] = priority_counts.get(priority, 0) + 1

    print(f"  📋 Total jobs: {len(recent_jobs)}")
    print(f"  📊 By status: {dict(status_counts)}")
    print(f"  🔧 By type: {dict(task_type_counts)}")
    print(f"  ⚡ By priority: {dict(priority_counts)}")


def main():
    """Run the workload test."""
    print("🎯 GPU UTILIZER WORKLOAD TEST")
    print("=" * 50)

    # Check server availability
    print("🔍 Check server availability...")
    status = get_system_status()
    if not status:
        print(
            "❌ Server unavailable. Check that GPU Utilizer is running on localhost:8000"
        )
        return

    print(
        f"✅ Server available | Workers: {status.get('active_workers')}/{status.get('total_workers')}"
        f" | Queue: {status.get('total_queued_tasks')}"
    )

    # Test 1. Submit jobs concurrently
    submitted_jobs, _ = test_concurrent_submission()

    if not submitted_jobs:
        print("❌ All submissions failed!")
        return

    # Test 2. Monitor job execution
    monitor_execution(duration=20)

    # Test 3. Analyze results
    analyze_results()

    print("\n🎉 TEST COMPLETE!")
    print("   💡 Open the dashboard at http://localhost:8000")


if __name__ == "__main__":
    main()
