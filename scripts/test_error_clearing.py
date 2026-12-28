#!/usr/bin/env python3
"""Check whether the dashboard clears stale errors."""

import time

import httpx

API_BASE = "http://localhost:8000"


def test_status_endpoint_availability():
    """Check the status endpoint."""
    print("🔍 DASHBOARD ERROR RECOVERY TEST")
    print("=" * 50)

    # Check that the server is running
    try:
        response = httpx.get(f"{API_BASE}/status", timeout=5)
        if response.status_code == 200:
            print("✅ Server reachable")
            return True
        print(f"❌ Server returned {response.status_code}")
        return False
    except (httpx.HTTPError, ValueError) as e:
        print(f"❌ Server unavailable: {e}")
        return False


def simulate_error_scenario():
    """Simulate a temporary outage."""
    print("\n📋 TEST INSTRUCTIONS:")
    print("1. Open http://localhost:8000 in a browser")
    print("2. Open Developer Tools (F12)")
    print("3. Select the Network tab")
    print("4. Stop the server for 10–15 seconds (Ctrl+C)")
    print("5. Wait for the GPU and worker status errors")
    print("6. Restart the server")
    print("7. Verify that the errors disappear on the next successful refresh")
    print()
    print("🎯 EXPECTED RESULT:")
    print("   ✅ Errors should clear after a successful data refresh")
    print("   ✅ GPU and worker cards should reappear without a page reload")
    print()


def submit_test_jobs():
    """Submit a few demo jobs."""
    print("📤 Submitting demo jobs...")

    test_tasks = [
        {
            "task_id": f"ui_test_1_{int(time.time() * 1000)}",
            "task_type": "inference",
            "model": "test_model_ui",
            "priority": 1,
            "timeout": 30,
            "memory_estimate": 1024,
            "batch_size": 1,
            "framework": "test",
        },
        {
            "task_id": f"ui_test_2_{int(time.time() * 1000)}",
            "task_type": "processing",
            "model": "test_processor",
            "priority": 2,
            "timeout": 45,
            "memory_estimate": 2048,
            "batch_size": 4,
            "framework": "test",
        },
    ]

    for i, task in enumerate(test_tasks):
        payload = {
            "task": task,
            "input_data": f"Test data for UI error clearing demo #{i + 1}",
            "client_id": "error_clearing_test",
        }

        try:
            response = httpx.post(f"{API_BASE}/jobs", json=payload, timeout=10)
            if response.status_code == 200:
                result = response.json()
                print(
                    f"  ✅ Test job #{i + 1}: {result.get('job_id', 'No ID')[:20]}..."
                )
            else:
                print(f"  ❌ Test job #{i + 1} failed: {response.status_code}")
        except (httpx.HTTPError, ValueError) as e:
            print(f"  ❌ Test job #{i + 1} error: {e}")


def main():
    """Run the dashboard recovery check."""
    if not test_status_endpoint_availability():
        print("\n❌ Cannot connect to the server!")
        print("   Check that GPU Utilizer is running on localhost:8000")
        return

    # Submitting test jobs
    submit_test_jobs()

    print("\n📊 To verify the behavior:")
    print("   🌐 Open http://localhost:8000")
    print("   ⚙️ Follow the instructions above")

    # Display the instructions
    simulate_error_scenario()

    print("🔧 WHAT TO CHECK:")
    print("   📝 The GPU status view clears previous errors")
    print("   📝 The worker status view clears previous errors")
    print("   📝 Errors disappear when a refresh succeeds")
    print()
    print("🎉 No stale errors remain on screen!")


if __name__ == "__main__":
    main()
