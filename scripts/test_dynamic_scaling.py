#!/usr/bin/env python3
"""Test dynamic worker scaling."""

import time
from typing import Any, Dict

try:
    from . import diagnostic_http
except ImportError:  # Running python scripts/<name>.py directly.
    import diagnostic_http

API_BASE = "http://localhost:8000"


def get_scaling_info() -> Dict[str, Any]:
    """Fetch scaling information."""
    return diagnostic_http.get_json(API_BASE, "scaling") or {}


def get_system_status() -> Dict[str, Any]:
    """Fetch server status."""
    return diagnostic_http.get_json(API_BASE, "status") or {}


def submit_task(task_id_suffix: str, timeout: int = 60) -> Dict[str, Any]:
    """Submit a job."""
    task = {
        "task_id": f"scale_test_{task_id_suffix}_{int(time.time() * 1000)}",
        "task_type": "inference",
        "model": "scaling_test",
        "priority": 2,  # BATCH priority
        "timeout": timeout,
        "max_retries": 0,
        "memory_estimate": 512,
        "batch_size": 1,
        "framework": "test",
    }

    payload = {
        "task": task,
        "input_data": f"Dynamic scaling test {task_id_suffix}",
        "client_id": "scaling_test",
        "client_version": "1.0",
    }

    return diagnostic_http.submit(API_BASE, payload)


def print_scaling_status(
    scaling_info: Dict[str, Any], system_status: Dict[str, Any]
) -> None:
    """Print current scaling status."""
    if not scaling_info:
        print("❌ Could not fetch scaling information")
        return

    auto_scaling = scaling_info.get("auto_scaling_enabled", False)
    current_workers = scaling_info.get("current_workers", 0)
    idle_workers = scaling_info.get("idle_workers", 0)
    busy_workers = scaling_info.get("busy_workers", 0)
    min_workers = scaling_info.get("min_workers", 0)
    max_workers = scaling_info.get("max_workers", 4)
    scale_up_threshold = scaling_info.get("scale_up_threshold", 2)
    scale_down_threshold = scaling_info.get("scale_down_threshold", 5)

    queue_size = 0
    if system_status:
        queue_stats = system_status.get("queue_stats", {})
        for stats in queue_stats.values():
            if isinstance(stats, dict):
                queue_size += stats.get("pending", 0)

    print("🔧 === AUTOSCALING STATUS ===")
    print(f"📊 Autoscaling: {'✅ Enabled' if auto_scaling else '❌ Disabled'}")
    print(
        f"👥 Workers: {current_workers} total | {idle_workers} idle | {busy_workers} busy"
    )
    print(f"⚙️ Limits: {min_workers} min → {max_workers} max")
    print(f"📈 Scale-up threshold: {scale_up_threshold} queued jobs")
    print(f"📉 Scale-down threshold: {scale_down_threshold} minutes idle")
    print(f"📋 Queue: {queue_size} jobs")

    # Idle times for workers
    idle_times = scaling_info.get("worker_idle_times", {})
    if idle_times:
        print("⏱️ Worker idle times:")
        for worker_id, idle_minutes in idle_times.items():
            status = "🟢" if idle_minutes < scale_down_threshold else "🟡"
            print(f"   {status} {worker_id}: {idle_minutes} min")

    print()


def test_scale_up() -> bool:
    """Test automatic scale-up."""
    print("🔼 === SCALE-UP TEST ===")

    # Read the initial state
    initial_scaling = get_scaling_info()
    initial_status = get_system_status()

    if not initial_scaling.get("auto_scaling_enabled", False):
        print("❌ Autoscaling disabled!")
        return False

    initial_workers = initial_scaling.get("current_workers", 0)
    scale_up_threshold = initial_scaling.get("scale_up_threshold", 2)
    max_workers = initial_scaling.get("max_workers", 4)

    print("📊 Initial state:")
    print_scaling_status(initial_scaling, initial_status)

    if initial_workers >= max_workers:
        print(f"⚠️ Worker count already at maximum ({max_workers})")
        return True

    # Submit enough jobs to exceed the threshold
    tasks_to_submit = scale_up_threshold + 2  # +2 extra jobs for headroom
    print(
        f"📤 Submitting {tasks_to_submit} jobs to exceed the threshold of {scale_up_threshold}..."
    )

    submitted_jobs = []
    for i in range(tasks_to_submit):
        result = submit_task(f"scaleup_{i}", timeout=30)  # Short jobs
        if result["success"]:
            submitted_jobs.append(result["job_id"])
            print(f"   ✅ Job {i + 1}/{tasks_to_submit}: {result['job_id'][:20]}...")
        else:
            print(f"   ❌ Job {i + 1}/{tasks_to_submit}: {result['error']}")
        time.sleep(0.5)  # Pause between submissions

    print(f"✅ Submitted {len(submitted_jobs)} jobs")

    # Wait for the pool to grow
    print("⏳ Waiting up to 30 seconds for scale-up...")

    for attempt in range(30):  # Monitor for 30 seconds
        time.sleep(1)
        current_scaling = get_scaling_info()
        current_workers = current_scaling.get("current_workers", 0)

        if current_workers > initial_workers:
            print("🎉 Scale-up succeeded!")
            print(f"   Workers: {initial_workers} → {current_workers}")
            print_scaling_status(current_scaling, get_system_status())
            return True

        if attempt % 5 == 0:  # Every five seconds
            print(f"   {attempt + 1}/30: {current_workers} workers")

    print("❌ No scale-up within 30 seconds")
    final_scaling = get_scaling_info()
    print_scaling_status(final_scaling, get_system_status())
    return False


def test_scale_down() -> bool:
    """Test automatic scale-down."""
    print("🔽 === SCALE-DOWN TEST ===")

    # Read the current state
    current_scaling = get_scaling_info()
    current_status = get_system_status()

    if not current_scaling.get("auto_scaling_enabled", False):
        print("❌ Autoscaling disabled!")
        return False

    current_workers = current_scaling.get("current_workers", 0)
    min_workers = current_scaling.get("min_workers", 0)
    scale_down_threshold = current_scaling.get("scale_down_threshold", 5)

    print("📊 Current state:")
    print_scaling_status(current_scaling, current_status)

    if current_workers <= min_workers:
        print(f"⚠️ Worker count already at minimum ({min_workers})")
        return True

    print(f"⏳ Waiting for scale-down after {scale_down_threshold} idle minutes...")
    print(f"💡 This can take up to {scale_down_threshold + 1} minutes")

    # Monitor through the idle period and a grace period
    monitor_seconds = (scale_down_threshold + 1) * 60  # +1 minute of extra time

    for attempt in range(0, monitor_seconds, 10):  # Every ten seconds
        time.sleep(10)
        minutes_passed = attempt // 60

        current_scaling = get_scaling_info()
        new_workers = current_scaling.get("current_workers", 0)

        print(
            f"   {minutes_passed + 1}/{scale_down_threshold + 1} min: {new_workers} workers"
        )

        if new_workers < current_workers:
            print("🎉 Scale-down succeeded!")
            print(f"   Workers: {current_workers} → {new_workers}")
            print_scaling_status(current_scaling, get_system_status())
            return True

    print(f"❌ No scale-down within {scale_down_threshold + 1} minutes")
    final_scaling = get_scaling_info()
    print_scaling_status(final_scaling, get_system_status())
    return False


def test_scaling_limits() -> bool:
    """Check worker count limits."""
    print("⚖️ === WORKER LIMIT TEST ===")

    scaling_info = get_scaling_info()

    if not scaling_info.get("auto_scaling_enabled", False):
        print("❌ Autoscaling disabled!")
        return False

    current_workers = scaling_info.get("current_workers", 0)
    min_workers = scaling_info.get("min_workers", 0)
    max_workers = scaling_info.get("max_workers", 4)

    print(
        f"📊 Limits: {min_workers} min ≤ {current_workers} current ≤ {max_workers} max"
    )

    # Check the limits
    within_limits = min_workers <= current_workers <= max_workers

    if within_limits:
        print("✅ Worker count within limits")
        return True
    print("❌ Worker count outside limits!")
    print(f"   Current workers: {current_workers}")
    print(f"   Expected: {min_workers} ≤ workers ≤ {max_workers}")
    return False


def main():
    """Run the scaling checks."""
    print("🚀 DYNAMIC WORKER SCALING TEST")
    print("=" * 60)
    print("🎯 Check whether the pool adds and removes workers automatically")
    print()

    # Check API availability
    scaling_info = get_scaling_info()
    if not scaling_info:
        print("❌ API unavailable or scaling unsupported!")
        return

    # Initial status
    print("📊 INITIAL STATUS:")
    initial_status = get_system_status()
    print_scaling_status(scaling_info, initial_status)

    if not scaling_info.get("auto_scaling_enabled", False):
        print("⚠️ Autoscaling disabled!")
        print("💡 Set auto_scaling=True when creating WorkerPool to enable it")
        return

    # Test 1. Check limits
    test_1_result = test_scaling_limits()

    # Test 2. Scale up
    test_2_result = test_scale_up()

    # Test 3. Scale down after a successful scale-up
    if test_2_result:
        print("⏭️ Skipping the slow scale-down test")
        print("💡 Run test_scale_down() separately")

    # Summarize the results
    print("\n" + "=" * 60)
    print("📋 RESULTS:")
    print(f"   ⚖️ Worker count within limits: {'✅' if test_1_result else '❌'}")
    print(f"   🔼 Automatic scale-up: {'✅' if test_2_result else '❌'}")
    print("   🔽 Automatic scale-down: ⏭️ (skipped)")

    # Final status
    print("\n📊 FINAL STATUS:")
    final_scaling = get_scaling_info()
    final_status = get_system_status()
    print_scaling_status(final_scaling, final_status)

    overall_success = test_1_result and test_2_result

    if overall_success:
        print("🎉 DYNAMIC SCALING CHECKS PASSED!")
        print("   ✅ The pool added workers under load")
        print("   ✅ The worker count stayed within limits")
        print("   💡 Scale-down requires a separate idle-period check")
    else:
        print("⚠️ Scaling checks failed")
        print("🔧 Check the WorkerPool and Scheduler settings")

    print(f"\n📊 Monitor at {API_BASE}")


if __name__ == "__main__":
    main()
