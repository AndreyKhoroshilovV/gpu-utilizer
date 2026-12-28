#!/usr/bin/env python3
"""Inspect failed jobs stored in Redis."""

import time

import httpx

try:
    from . import diagnostic_http
except ImportError:  # Running python scripts/<name>.py directly.
    import diagnostic_http

API_BASE = "http://localhost:8000"


def create_guaranteed_fail_task():
    """Build a task that triggers a forced failure."""
    return {
        "task_id": f"guaranteed_fail_{int(time.time() * 1000)}",
        "task_type": "inference",
        "model": "guaranteed_fail_model",
        "version": "fail",
        "framework": "fail",
        "priority": 1,
        "timeout": 60,
        "max_retries": 0,  # Report failure without retrying
        "memory_estimate": 1024,
        "batch_size": 1,
        "requires_model_cache": False,
        "allow_batching": False,
        "data_format": "fail",
        "user_id": "debug_user",
        "project_id": "debug_fail",
        "tags": {"debug": "guaranteed_fail", "will_fail": "true"},
    }


def submit_job(task_data):
    """Submit a job."""
    payload = {
        "task": task_data,
        "input_data": "This task is designed to fail for debugging",
        "client_id": "debug_failed_jobs",
        "client_version": "1.0",
    }

    return diagnostic_http.submit(API_BASE, payload) | {"task": task_data}


def get_recent_jobs():
    """Fetch recent jobs through the API."""
    try:
        response = httpx.get(f"{API_BASE}/jobs?limit=50", timeout=5)
        if response.status_code == 200:
            return response.json().get("jobs", [])
        print(f"❌ API error: {response.status_code}")
        return []
    except (httpx.HTTPError, ValueError) as e:
        print(f"❌ API error: {e}")
        return []


def get_queue_stats():
    """Fetch queue statistics."""
    try:
        response = httpx.get(f"{API_BASE}/status", timeout=5)
        if response.status_code == 200:
            return response.json().get("queue_stats", {})
        return {}
    except (httpx.HTTPError, ValueError):
        return {}


def analyze_jobs(jobs):
    """Summarize job states."""
    print("\n🔍 === JOB ANALYSIS ===")

    if not jobs:
        print("  ⚠️ No jobs")
        return

    # Select jobs from this diagnostic run
    debug_jobs = [job for job in jobs if "guaranteed_fail" in job.get("task_id", "")]
    all_jobs = jobs

    print(f"  📊 Total jobs: {len(all_jobs)}")
    print(f"  🧪 Diagnostic jobs: {len(debug_jobs)}")

    # Count jobs by status
    status_counts = {}
    for job in all_jobs:
        status = job.get("status", "unknown")
        status_counts[status] = status_counts.get(status, 0) + 1

    print(f"  📈 By status: {dict(status_counts)}")

    # Show details for the diagnostic jobs
    if debug_jobs:
        print("\n  🧪 DIAGNOSTIC JOBS:")
        for i, job in enumerate(debug_jobs[:5], 1):  # First five jobs
            print(f"    {i}. Job ID: {job.get('job_id', 'Unknown')[:30]}...")
            print(f"       Task ID: {job.get('task_id', 'Unknown')}")
            print(f"       Status: {job.get('status', 'Unknown')}")
            print(f"       Worker: {job.get('worker_id', 'Unknown')}")
            if job.get("error_message"):
                print(f"       Error: {job.get('error_message', '')[:80]}...")
            print()


def main():
    """Run the failed-job diagnostic."""
    print("🐛 DEBUG FAILED JOBS")
    print("=" * 50)

    # Step 1. Read the initial state
    print("📊 Initial state:")
    jobs_before = get_recent_jobs()
    stats_before = get_queue_stats()

    print(f"  📋 Jobs on the server: {len(jobs_before)}")
    for priority, stats in stats_before.items():
        failed = stats.get("failed_count", 0)
        if failed > 0:
            print(f"  ❌ Priority {priority}: {failed} failed")

    # Step 2. Submit a job that will fail
    print("\n🔥 Submitting a job with forced failure...")

    fail_task = create_guaranteed_fail_task()
    result = submit_job(fail_task)

    if not result["success"]:
        print(f"❌ Could not submit the job: {result['error']}")
        return

    job_id = result["job_id"]
    task_id = fail_task["task_id"]

    print("✅ Submitted job:")
    print(f"   Job ID: {job_id}")
    print(f"   Task ID: {task_id}")
    print(f"   Max retries: {fail_task['max_retries']} (fail immediately)")

    # Step 3. Wait for the worker to report failure
    print("\n⏳ Waiting 15 seconds for the job to fail...")

    for i in range(15):
        print(f"  ⏱️ {i + 1}/15", end="\r")
        time.sleep(1)

    print("\n")

    # Step 4. Check the result
    print("🔍 Checking the result:")

    jobs_after = get_recent_jobs()
    stats_after = get_queue_stats()

    print(f"  📋 Jobs on the server: {len(jobs_after)}")

    # Look up the submitted job
    our_job = None
    for job in jobs_after:
        if task_id in job.get("task_id", "") or job_id in job.get("job_id", ""):
            our_job = job
            break

    if our_job:
        print("  ✅ Found the submitted job!")
        print(f"     Status: {our_job.get('status', 'Unknown')}")
        print(f"     Error: {our_job.get('error_message', 'No error message')}")
    else:
        print("  ❌ Job missing from Recent Jobs!")
        print(f"     Expected task ID: {task_id}")
        print(f"     Expected job ID: {job_id}")

    # Check failure counters
    print("\n📊 Failure statistics:")
    for priority, stats in stats_after.items():
        failed_before = stats_before.get(priority, {}).get("failed_count", 0)
        failed_after = stats.get("failed_count", 0)

        if failed_after > failed_before:
            print(
                f"  ✅ Priority {priority}: {failed_before} → {failed_after}"
                f" (+{failed_after - failed_before})"
            )

    # Analyze all jobs
    analyze_jobs(jobs_after)

    print("\n🎯 FINDINGS:")
    if our_job and our_job.get("status") == "failed":
        print("  ✅ The failed job appears in Recent Jobs")
    elif our_job:
        print(f"  ⚠️ Job found with status {our_job.get('status')} (expected 'failed')")
    else:
        print("  ❌ The failed job is missing from Recent Jobs")
        print("     Open the dashboard at http://localhost:8000")


if __name__ == "__main__":
    main()
