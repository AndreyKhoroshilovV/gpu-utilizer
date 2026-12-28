#!/usr/bin/env python3
"""Check worker recovery after zombie worker cleanup."""

import time

try:
    from . import diagnostic_http
except ImportError:  # Running python scripts/<name>.py directly.
    import diagnostic_http

API_BASE = "http://localhost:8000"


def get_system_status():
    """Fetch server status."""
    return diagnostic_http.get_json(API_BASE, "status")


def get_worker_status(status):
    """Group workers by status."""
    workers = status.get("workers", [])
    status_counts = {}

    for worker in workers:
        worker_status = worker.get("status", "unknown")
        status_counts[worker_status] = status_counts.get(worker_status, 0) + 1

    return status_counts, workers


def check_workers_recovery():
    """Check worker recovery."""
    print("🔍 === WORKER RECOVERY CHECK ===")

    status = get_system_status()
    if not status:
        print("❌ Server unavailable!")
        return None

    status_counts, workers = get_worker_status(status)

    print("📊 Worker status:")
    print(f"   Total Workers: {len(workers)}")
    for worker_status, count in status_counts.items():
        status_icon = {
            "idle": "✅",
            "busy": "🔄",
            "failed": "❌",
            "zombie": "🧟‍♂️",
        }.get(worker_status.lower(), "❓")

        print(f"   {status_icon} {worker_status.upper()}: {count}")

    # Inspect worker details
    print("\n📋 Worker details:")
    for worker in workers:
        worker_id = worker.get("worker_id", "Unknown")
        worker_status = worker.get("status", "unknown")
        current_task = worker.get("current_task", "None")
        last_heartbeat = worker.get("last_heartbeat", "Never")

        status_icon = {
            "idle": "✅",
            "busy": "🔄",
            "failed": "❌",
            "zombie": "🧟‍♂️",
        }.get(worker_status.lower(), "❓")

        print(f"   {status_icon} {worker_id}: {worker_status.upper()}")
        if current_task != "None":
            print(f"      Current Task: {current_task}")
        print(f"      Last Heartbeat: {last_heartbeat}")

    # Recommendations
    zombie_count = status_counts.get("zombie", 0)
    failed_count = status_counts.get("failed", 0)
    idle_count = status_counts.get("idle", 0)

    print("\n🎯 ANALYSIS:")
    if zombie_count > 0:
        print(f"   🧟‍♂️ {zombie_count} workers in the ZOMBIE state")
        print("      → Worker recovery is still pending after cleanup")
        print("      → Restart the server or wait for automatic recovery")

    if failed_count > 0:
        print(f"   ❌ {failed_count} workers in the FAILED state")
        print("      → Failed workers need a restart")

    if idle_count == len(workers):
        print("   ✅ All workers are idle!")
    elif idle_count > 0:
        print(f"   ✅ {idle_count} workers available for new jobs")
    else:
        print("   ⚠️ No workers available for new jobs")

    return status_counts


def create_simple_task():
    """Build a short test job."""
    return {
        "task_id": f"recovery_test_{int(time.time() * 1000)}",
        "task_type": "inference",
        "model": "simple_test",
        "priority": 1,
        "timeout": 30,  # Use a short timeout to keep the test quick
        "max_retries": 0,
        "memory_estimate": 512,
        "batch_size": 1,
        "framework": "test",
    }


def submit_job(task_data):
    """Submit a job."""
    payload = {
        "task": task_data,
        "input_data": "Simple test for worker recovery",
        "client_id": "worker_recovery_test",
        "client_version": "1.0",
    }

    return diagnostic_http.submit(API_BASE, payload)


def test_worker_functionality():
    """Check whether a worker can run a job."""
    print("\n🧪 === WORKER EXECUTION TEST ===")

    # Build a simple task
    task = create_simple_task()
    result = submit_job(task)

    if not result["success"]:
        print(f"❌ Could not submit the test job: {result['error']}")
        return False

    job_id = result["job_id"]
    print(f"✅ Submitted test job: {job_id[:20]}...")

    # Wait for completion
    print("⏳ Waiting 10 seconds for completion...")
    for i in range(10):
        print(f"   {i + 1}/10", end="\r")
        time.sleep(1)

    print("\n")

    jobs = diagnostic_http.recent_jobs(API_BASE, limit=10)
    job = next((row for row in jobs if row.get("job_id") == job_id), None)
    if job is None:
        print("❓ Test job missing from recent jobs")
        return False

    status = job.get("status", "unknown")
    if status == "completed":
        print("✅ Test job completed successfully!")
        return True
    if status == "failed":
        error = job.get("error_message", "No error message")
        print(f"❌ Test job failed: {error}")
    else:
        print(f"⏳ Test job still in progress (status: {status})")
    return False


def main():
    """Run the scaling checks."""
    print("🔧 WORKER RECOVERY TEST")
    print("=" * 50)
    print("🎯 Inspect worker status after cleanup")
    print()

    # Step 1. Check worker status
    worker_status = check_workers_recovery()

    # Step 2. Run a job if any workers are available
    idle_count = worker_status.get("idle", 0)

    if idle_count > 0:
        print(f"\n💪 Found {idle_count} idle workers!")
        if test_worker_functionality():
            print("\n🎉 SYSTEM OPERATIONAL!")
            print("   ✅ Workers recovered")
            print("   ✅ Jobs completed successfully")
        else:
            print("\n⚠️ Workers are present but the test job did not complete")
            print("   💡 Check the task execution logs")
    else:
        print("\n🚨 NO WORKERS AVAILABLE!")
        print("   🔧 Next steps:")
        print("      1. Restart the server")
        print("      2. Alternatively, wait for automatic recovery")
        print("      3. Check the server logs")

    print("\n📊 Monitor status at http://localhost:8000")


if __name__ == "__main__":
    main()
