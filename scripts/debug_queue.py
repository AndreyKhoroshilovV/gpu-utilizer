#!/usr/bin/env python3
"""Debug script to test queue behavior."""

import time

import httpx

API_BASE = "http://localhost:8000"


def get_status():
    """Get system status."""
    try:
        response = httpx.get(f"{API_BASE}/status", timeout=5)
        if response.status_code == 200:
            return response.json()
        print(f"❌ Status request failed: {response.status_code}")
        return None
    except (httpx.HTTPError, ValueError) as e:
        print(f"❌ Status request error: {e}")
        return None


def submit_test_job():
    """Submit a simple test job."""
    task_data = {
        "task_id": f"debug_test_{int(time.time() * 1000)}",
        "task_type": "custom",
        "model": "test-model",
        "version": "latest",
        "priority": 2,  # BATCH priority
        "timeout": 30,
        "batch_size": 1,
    }

    payload = {
        "task": task_data,
        "input_data": "test data",
        "client_id": "debug_script",
    }

    try:
        response = httpx.post(f"{API_BASE}/jobs", json=payload, timeout=10)
        if response.status_code == 200:
            result = response.json()
            print(f"✅ Submitted job: {result.get('job_id')}")
            return result.get("job_id")
        print(f"❌ Job submission failed: {response.status_code}")
        print(f"Response: {response.text}")
        return None
    except (httpx.HTTPError, ValueError) as e:
        print(f"❌ Job submission error: {e}")
        return None


def main():
    """Submit a sample and inspect the queue before and after submission."""
    print("🔍 Debug Queue Test Script")
    print("=" * 40)

    # Get initial status
    print("\n📊 Initial Status:")
    initial_status = get_status()
    if initial_status:
        print(f"Queue size: {initial_status.get('total_queued_tasks', 0)}")
        print(f"Running tasks: {initial_status.get('running_tasks', 0)}")

        # Show per-priority stats
        queue_stats = initial_status.get("queue_stats", {})
        for priority, stats in queue_stats.items():
            pending = stats.get("pending_count", 0)
            running = stats.get("running_count", 0)
            if pending > 0 or running > 0:
                print(f"  {priority}: pending={pending}, running={running}")

    # Check recent jobs BEFORE submission
    print("\n📋 Recent jobs BEFORE submission:")
    try:
        response = httpx.get(f"{API_BASE}/jobs?limit=5", timeout=5)
        if response.status_code == 200:
            data = response.json()
            jobs = data.get("jobs", [])
            print(f"Found {len(jobs)} recent jobs")
            for job in jobs[:3]:
                print(
                    f"  - {job.get('job_id', 'unknown')}: {job.get('status', 'unknown')}"
                )
        else:
            print(f"❌ Recent jobs request failed: {response.status_code}")
            print(f"Response text: {response.text}")
    except (httpx.HTTPError, ValueError) as e:
        print(f"❌ Recent jobs error: {e}")

    # Submit a test job
    print("\n📤 Submitting test job...")
    job_id = submit_test_job()

    if job_id:
        # Wait a moment and check status again
        print("\n⏱️  Waiting 2 seconds...")
        time.sleep(2)

        print("\n📊 Status after submission:")
        after_status = get_status()
        if after_status:
            print(f"Queue size: {after_status.get('total_queued_tasks', 0)}")
            print(f"Running tasks: {after_status.get('running_tasks', 0)}")

            # Show per-priority stats
            queue_stats = after_status.get("queue_stats", {})
            for priority, stats in queue_stats.items():
                pending = stats.get("pending_count", 0)
                running = stats.get("running_count", 0)
                if pending > 0 or running > 0:
                    print(f"  {priority}: pending={pending}, running={running}")

        # Check recent jobs AFTER submission
        print("\n📋 Recent jobs AFTER submission:")
        try:
            response = httpx.get(f"{API_BASE}/jobs?limit=5", timeout=5)
            if response.status_code == 200:
                data = response.json()
                jobs = data.get("jobs", [])
                print(f"Found {len(jobs)} recent jobs")
                for job in jobs[:5]:  # Show more jobs
                    job_id_short = job.get("job_id", "unknown")
                    if len(job_id_short) > 20:
                        job_id_short = job_id_short[:20] + "..."
                    print(
                        f"  - {job_id_short}: {job.get('status', 'unknown')}"
                        f" (task: {job.get('task_id', 'unknown')})"
                    )
            else:
                print(f"❌ Recent jobs request failed: {response.status_code}")
                print(f"Response text: {response.text}")
        except (httpx.HTTPError, ValueError) as e:
            print(f"❌ Recent jobs error: {e}")

    print("\n✅ Debug script completed!")


if __name__ == "__main__":
    main()
