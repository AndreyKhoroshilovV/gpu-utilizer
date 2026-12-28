#!/usr/bin/env python3
"""Test error handling in GPU Utilizer."""

import random
import time

try:
    from . import diagnostic_http
except ImportError:  # Running python scripts/<name>.py directly.
    import diagnostic_http

API_BASE = "http://localhost:8000"


def create_error_prone_task(task_type, index):
    """Build a job for the error-handling test."""
    return {
        "task_id": f"error_test_{task_type}_{index}_{int(time.time() * 1000)}",
        "task_type": task_type,
        "model": f"error_test_{task_type}",
        "version": "latest",
        "framework": "pytorch",
        "priority": random.choice([1, 2, 3]),  # Vary job priority
        "timeout": 60,
        "max_retries": 1,  # Allow one retry to keep the test short
        "memory_estimate": random.randint(1024, 3072),
        "batch_size": random.randint(1, 8),
        "requires_model_cache": True,
        "allow_batching": False,
        "data_format": "tensor",
        "user_id": "error_tester",
        "project_id": "error_handling_test",
        "tags": {"test_type": "error_simulation", "expected": "some_failures"},
    }


def submit_error_test_job(task_data):
    """Submit a job for the error-handling test."""
    payload = {
        "task": task_data,
        "input_data": f"Error test data for {task_data['task_type']} task",
        "client_id": "error_handling_test",
        "client_version": "1.0",
    }

    return diagnostic_http.submit(API_BASE, payload) | {"task": task_data}


def get_system_status():
    """Fetch server status."""
    return diagnostic_http.get_json(API_BASE, "status")


def get_recent_jobs():
    """Fetch recent jobs."""
    return diagnostic_http.recent_jobs(API_BASE, 30)


def analyze_job_results():
    """Analyze job results."""
    print("\n📊 === RESULTS ===")

    jobs = get_recent_jobs()
    if not jobs:
        print("  ⚠️ No job data")
        return {"total": 0, "completed": 0, "failed": 0, "pending": 0}

    # Only count jobs from this test
    test_jobs = [job for job in jobs if "error_test" in job.get("task_id", "")]

    status_counts = {"completed": 0, "failed": 0, "pending": 0, "running": 0}
    failed_details = []

    for job in test_jobs:
        status = job.get("status", "unknown")
        if status in status_counts:
            status_counts[status] += 1

        if status == "failed":
            error_msg = job.get("error_message", "No error message")
            failed_details.append(
                {
                    "job_id": job.get("job_id", "Unknown")[:20] + "...",
                    "task_id": job.get("task_id", "Unknown"),
                    "error": error_msg[:80] + ("..." if len(error_msg) > 80 else ""),
                }
            )

    print(f"  🎯 Test jobs found: {len(test_jobs)}")
    print(f"  ✅ Completed: {status_counts['completed']}")
    print(f"  ❌ Failed: {status_counts['failed']}")
    print(f"  ⏳ Queued: {status_counts['pending']}")
    print(f"  🔄 Running: {status_counts['running']}")

    if failed_details:
        print("\n🔍 Error details:")
        for i, fail in enumerate(failed_details[:5], 1):  # Show the first five
            print(f"  {i}. Job: {fail['job_id']}")
            print(f"     Task: {fail['task_id']}")
            print(f"     Error: {fail['error']}")
            print()

    return status_counts


def test_error_generation():
    """Check for failures under load."""
    print("🔥 ERROR HANDLING TEST")
    print("=" * 50)

    # Check the server
    status = get_system_status()
    if not status:
        print("❌ Server unavailable!")
        return None

    print(f"✅ Server ready | Workers: {status.get('total_workers', 0)}")

    # Submit a mixed workload and inspect failures
    print("\n📤 Submitting jobs for the error-handling test...")
    print("   💡 Assumed error rates: inference 5%, training 3%, processing 4%")

    submitted_jobs = []
    total_tasks = 50  # Use a larger sample to observe failures

    # Group requests by task type
    task_distribution = {
        "inference": 25,  # 25 inference jobs
        "training": 15,  # 15 training jobs
        "processing": 10,  # 10 processing jobs
    }

    for task_type, count in task_distribution.items():
        print(f"\n  📋 Submitting {count} jobs of type '{task_type}':")
        for i in range(count):
            task = create_error_prone_task(task_type, i)
            result = submit_error_test_job(task)

            if result["success"]:
                submitted_jobs.append(result)
                print(f"    ✅ {i + 1:>2}/{count} - {result['job_id'][:25]}...")
            else:
                print(
                    f"    ❌ {i + 1:>2}/{count} - Submission failed: {result['error'][:50]}..."
                )

            # Pause briefly to limit submission pressure
            if i % 10 == 9:
                time.sleep(0.5)

    print(f"\n📈 Submitted {len(submitted_jobs)} jobs")
    print(f"📊 Estimated failures at the assumed rate: ~{total_tasks * 0.04:.1f} jobs")

    return len(submitted_jobs)


def monitor_error_processing(duration=45):
    """Monitor processing and count failed jobs."""
    print(f"\n👁️ === MONITORING JOBS ({duration}s) ===")

    start_time = time.time()
    last_analysis = None

    while time.time() - start_time < duration:
        status = get_system_status()

        if status:
            queue_stats = status.get("queue_stats", {})
            total_queued = status.get("total_queued_tasks", 0)
            total_running = status.get("running_tasks", 0)

            # Show nonempty queues
            active_queues = []
            for priority, stats in queue_stats.items():
                pending = stats.get("pending_count", 0)
                running = stats.get("running_count", 0)
                failed = stats.get("failed_count", 0)

                if pending > 0 or running > 0 or failed > 0:
                    active_queues.append(f"P{priority}({pending}+{running}, {failed}F)")

            print(
                f"  📊 [{int(time.time() - start_time):>2}s] "
                f"Queue: {total_queued:>2} | Running: {total_running:>2}"
            )

            if active_queues:
                print(f"    📋 Active: {', '.join(active_queues)}")

            # Review results every 15 seconds
            if (
                int(time.time() - start_time) % 15 == 0
                and int(time.time() - start_time) > 0
            ):
                current_analysis = analyze_job_results()
                if (
                    isinstance(last_analysis, dict)
                    and isinstance(current_analysis, dict)
                    and current_analysis.get("failed", 0)
                    > last_analysis.get("failed", 0)
                ):
                    new_failures = current_analysis.get(
                        "failed", 0
                    ) - last_analysis.get("failed", 0)
                    print(f"    🚨 New failures: +{new_failures}")
                last_analysis = current_analysis

        time.sleep(3)


def main():
    """Run the error-handling checks."""
    print("🧪 ERROR HANDLING TEST")
    print("=" * 60)
    print("🎯 Check how failed tasks are recorded")
    print()

    # Step 1. Submit the workload
    submitted_count = test_error_generation()

    if submitted_count == 0:
        print("❌ Could not submit any test jobs!")
        return

    # Step 2. Monitor job execution
    monitor_error_processing(duration=30)

    # Step 3. Analyze results
    print("\n🎯 === FINAL ANALYSIS ===")
    final_stats = analyze_job_results()

    success_rate = (
        final_stats["completed"]
        / max(final_stats["completed"] + final_stats["failed"], 1)
    ) * 100
    error_rate = (
        final_stats["failed"] / max(final_stats["completed"] + final_stats["failed"], 1)
    ) * 100

    print("\n📈 TEST RESULTS:")
    print(f"   ✅ Success rate: {success_rate:.1f}%")
    print(f"   ❌ Failure rate: {error_rate:.1f}%")
    print("   🎯 Assumed failure rate: ~4%")

    if final_stats["failed"] > 0:
        print("\n🎉 The run recorded failed tasks!")
        print("   💡 Open the dashboard at http://localhost:8000")
        print("   📊 Recent Jobs should include jobs marked 'Failed'")
    else:
        print("\n⚠️ This run recorded no failures")
        print("   💡 Try a task that explicitly requests a failure")


if __name__ == "__main__":
    main()
