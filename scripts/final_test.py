#!/usr/bin/env python3
"""Exercise job failures, priority handling and dashboard reporting."""

import random
import time

try:
    from . import diagnostic_http
except ImportError:  # Running python scripts/<name>.py directly.
    import diagnostic_http

API_BASE = "http://localhost:8000"


def create_test_tasks():
    """Build a set of test jobs."""
    tasks = []

    # 1. Regular jobs
    for i in range(5):
        tasks.append(
            {
                "task_id": f"normal_inference_{i}_{int(time.time() * 1000)}",
                "task_type": "inference",
                "model": f"resnet{random.choice([18, 50, 101])}",
                "priority": random.choice([1, 2, 3]),
                "timeout": 60,
                "max_retries": 2,
                "memory_estimate": random.randint(1024, 2048),
                "batch_size": random.randint(1, 4),
                "framework": "pytorch",
            }
        )

    # 2. A job that always fails
    tasks.append(
        {
            "task_id": f"guaranteed_fail_{int(time.time() * 1000)}",
            "task_type": "inference",
            "model": "guaranteed_fail_model",  # Trigger the built-in failure path
            "priority": 1,
            "timeout": 60,
            "max_retries": 0,  # Skip retries for this job
            "memory_estimate": 1024,
            "batch_size": 1,
            "framework": "pytorch",
        }
    )

    # 3. Jobs of different types
    for task_type in ["training", "processing"]:
        tasks.append(
            {
                "task_id": f"{task_type}_task_{int(time.time() * 1000)}",
                "task_type": task_type,
                "model": f"{task_type}_model",
                "priority": random.choice([2, 3]),
                "timeout": 60,
                "max_retries": 1,
                "memory_estimate": random.randint(2048, 4096),
                "batch_size": random.randint(4, 8),
                "framework": "pytorch",
            }
        )

    return tasks


def submit_job(task_data):
    """Submit a job."""
    payload = {
        "task": task_data,
        "input_data": f"Test data for {task_data['task_type']} task: {task_data['task_id']}",
        "client_id": "final_test",
        "client_version": "1.0",
    }

    return diagnostic_http.submit(API_BASE, payload) | {"task": task_data}


def get_system_status():
    """Fetch server status."""
    return diagnostic_http.get_json(API_BASE, "status")


def get_recent_jobs():
    """Fetch recent jobs."""
    return diagnostic_http.recent_jobs(API_BASE, 20)


def test_error_handling():
    """Test 1. Check error handling."""
    print("🔥 === TEST 1. ERROR HANDLING ===")

    tasks = create_test_tasks()
    submitted_jobs = []

    print(f"📤 Submitting {len(tasks)} jobs, including one forced failure...")

    for i, task in enumerate(tasks):
        result = submit_job(task)
        if result["success"]:
            submitted_jobs.append(result)
            status_icon = "💥" if "guaranteed_fail" in task["task_id"] else "✅"
            print(f"  {status_icon} {i + 1}/{len(tasks)} - {task['task_id'][:30]}...")
        else:
            print(f"  ❌ {i + 1}/{len(tasks)} - Error: {result['error'][:50]}...")

        time.sleep(0.2)  # Pause between submissions

    print(f"📊 Submitted {len(submitted_jobs)} jobs")
    return submitted_jobs


def test_priority_handling():
    """Test 2. Check priority handling."""
    print("\n⚡ === TEST 2. PRIORITIES ===")

    # Build tasks with different priorities
    priority_tasks = []
    for priority in [0, 1, 2, 3, 4]:  # REALTIME → BEST_EFFORT
        task = {
            "task_id": f"priority_{priority}_{int(time.time() * 1000)}",
            "task_type": "inference",
            "model": f"test_priority_{priority}",
            "priority": priority,
            "timeout": 30,
            "max_retries": 1,
            "memory_estimate": 1024,
            "batch_size": 1,
            "framework": "test",
        }

        result = submit_job(task)
        if result["success"]:
            priority_tasks.append(result)
            priority_names = {
                0: "REALTIME",
                1: "INTERACTIVE",
                2: "BATCH",
                3: "BACKGROUND",
                4: "BEST_EFFORT",
            }
            print(
                f"  ✅ Priority {priority} ({priority_names[priority]}): {result['job_id'][:20]}..."
            )

    print(f"📊 Priority jobs: {len(priority_tasks)}")
    return priority_tasks


def monitor_execution(duration=25):
    """Monitor execution."""
    print(f"\n👁️ === MONITORING JOBS ({duration}s) ===")

    start_time = time.time()
    last_stats = None

    while time.time() - start_time < duration:
        status = get_system_status()

        if status:
            queue_stats = status.get("queue_stats", {})

            # Show statistics
            total_queue = status.get("total_queued_tasks", 0)
            total_running = status.get("running_tasks", 0)

            print(
                f"  📊 [{int(time.time() - start_time):>2}s] Queue: {total_queue:>2}"
                f" | Running: {total_running:>2}"
            )

            # Show active priority levels
            active_priorities = []
            total_failed = 0

            for priority, stats in queue_stats.items():
                pending = stats.get("pending_count", 0)
                running = stats.get("running_count", 0)
                failed = stats.get("failed_count", 0)

                total_failed += failed

                if pending > 0 or running > 0:
                    active_priorities.append(f"P{priority}({pending}+{running})")

            if active_priorities:
                print(f"    🎯 Active: {', '.join(active_priorities)}")

            if total_failed > 0:
                print(f"    ❌ Total Failed: {total_failed}")

            # Check for changes to the failure count
            if last_stats:
                current_failed = sum(
                    stats.get("failed_count", 0) for stats in queue_stats.values()
                )
                last_failed = sum(
                    stats.get("failed_count", 0) for stats in last_stats.values()
                )

                if current_failed > last_failed:
                    print(f"    🚨 New failures: +{current_failed - last_failed}")

            last_stats = queue_stats.copy()

        time.sleep(3)


def analyze_final_results():
    """Analyze the final results."""
    print("\n📈 === FINAL ANALYSIS ===")

    jobs = get_recent_jobs()

    if not jobs:
        print("  ⚠️ No job data")
        return None

    # Select jobs created by the test
    test_jobs = [
        job
        for job in jobs
        if any(
            prefix in job.get("task_id", "")
            for prefix in [
                "normal_",
                "guaranteed_fail_",
                "priority_",
                "training_task_",
                "processing_task_",
            ]
        )
    ]

    print(f"  🎯 Test jobs found: {len(test_jobs)}")

    # Count jobs by status
    status_counts = {"completed": 0, "failed": 0, "pending": 0, "running": 0}
    failed_jobs = []

    for job in test_jobs:
        status = job.get("status", "unknown")
        if status in status_counts:
            status_counts[status] += 1

        if status == "failed":
            failed_jobs.append(job)

    print(f"  ✅ Completed: {status_counts['completed']}")
    print(f"  ❌ Failed: {status_counts['failed']}")
    print(f"  ⏳ Pending: {status_counts['pending']}")
    print(f"  🔄 Running: {status_counts['running']}")

    # Show failed jobs
    if failed_jobs:
        print("\n  🔍 FAILED JOBS:")
        for i, job in enumerate(failed_jobs[:3], 1):  # First three jobs
            print(f"    {i}. Task: {job.get('task_id', 'Unknown')}")
            print(f"       Error: {job.get('error_message', 'No message')[:80]}...")
            print(f"       Worker: {job.get('worker_id', 'Unknown')}")

    return status_counts


def main():
    """Run the end-to-end checks."""
    print("🏁 GPU UTILIZER END-TO-END CHECK")
    print("=" * 60)
    print("🎯 Check the following:")
    print("   ✅ Error handling and failed jobs")
    print("   ✅ Job priorities")
    print("   ✅ Dashboard refresh without flicker")
    print("   ✅ Failed jobs in Recent Jobs")
    print()

    # Check the server
    status = get_system_status()
    if not status:
        print("❌ Server unavailable!")
        return

    print(f"✅ Server ready | Workers: {status.get('total_workers', 0)}")

    # Test 1. Check error handling
    error_jobs = test_error_handling()

    # Test 2. Check priorities
    priority_jobs = test_priority_handling()

    # Monitor execution
    monitor_execution(duration=20)

    # Analyze results
    final_stats = analyze_final_results()

    print("\n🎉 === TEST RESULTS ===")
    print(f"   📊 Total jobs tested: {len(error_jobs) + len(priority_jobs)}")
    print(f"   ✅ Completed: {final_stats['completed']}")
    print(f"   ❌ Failed: {final_stats['failed']}")
    print(
        f"   ⏳ Pending or running: {final_stats['pending'] + final_stats['running']}"
    )

    if final_stats["failed"] > 0:
        print("\n🎯 Failed jobs were recorded!")
    else:
        print("\n⚠️ No failures found yet. The jobs may need more time")

    print("\n🌐 Open the dashboard at http://localhost:8000")
    print("   💡 Recent Jobs should include both completed and failed jobs")
    print("   💡 The dashboard should refresh without flickering")


if __name__ == "__main__":
    main()
