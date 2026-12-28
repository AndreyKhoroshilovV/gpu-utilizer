#!/usr/bin/env python3
"""System test for GPU Utilizer."""

import asyncio
import sys
import time
from pathlib import Path

import grpc
import httpx

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gpu_utilizer import (
    GPUTask,
    GPUUtilizer,
    Priority,
)
from gpu_utilizer.utils.gpu_utils import (
    check_cuda_availability,
    get_gpu_info,
)


async def test_system():
    """Test the entire GPU Utilizer system."""
    print("🚀 GPU Utilizer System Test")
    print("=" * 50)

    # Check CUDA availability
    cuda_info = check_cuda_availability()
    print(f"CUDA Available: {cuda_info['cuda_available']}")
    print(f"GPU Count: {cuda_info['gpu_count']}")
    print(f"Driver Version: {cuda_info['driver_version']}")
    print()

    # Get GPU info
    gpu_info = get_gpu_info()
    for info in gpu_info:
        print(f"GPU {info['gpu_id']}: {info['name']}")
        print(f"  Memory: {info['memory_used']}/{info['memory_total']} MB")
        print(f"  Utilization: {info['utilization']:.1f}%")
        print(f"  Temperature: {info['temperature']}°C")
    print()

    # Test client connection
    client = GPUUtilizer()

    try:
        # Health check
        print("🔍 Testing health check...")
        healthy = await client.health_check()
        if healthy:
            print("✅ System is healthy")
        else:
            print("❌ System is unhealthy")
            return

        # Get system status
        print("\n📊 Getting system status...")
        status = await client.get_status()
        print(f"✅ Workers: {status.active_workers}/{status.total_workers}")
        print(f"✅ Queued tasks: {status.total_queued_tasks}")
        print(f"✅ GPU utilization: {status.gpu_utilization:.1f}%")
        print(f"✅ GPU memory: {status.gpu_memory_used}/{status.gpu_memory_total} MB")

        # Test different task types
        await test_inference(client)
        await test_training(client)
        await test_processing(client)
        await test_batch_processing(client)
        await test_priority_handling(client)

        print("\n🎉 All tests completed successfully!")

    except (
        grpc.RpcError,
        httpx.HTTPError,
        RuntimeError,
        TimeoutError,
        ValueError,
    ) as e:
        print(f"❌ Test failed: {e}")
    finally:
        await client.close()


async def test_inference(client: GPUUtilizer):
    """Test inference tasks."""
    print("\n🧠 Testing inference tasks...")

    tasks = [
        ("resnet50", {"image": "cat.jpg"}),
        ("yolo-v8", {"image": "street.jpg"}),
        ("bert-base", {"text": "Hello world"}),
    ]

    for model, data in tasks:
        task = GPUTask(
            task_type="inference",
            model=model,
            priority=Priority.INTERACTIVE,
            timeout=30,
            memory_estimate=1024,
        )

        start_time = time.time()
        result = await client.submit_and_wait(task, data, timeout=60)
        elapsed = time.time() - start_time

        if result.status.value == "completed":
            print(f"✅ {model} inference: {elapsed:.2f}s")
        else:
            print(f"❌ {model} inference failed: {result.error_message}")


async def test_training(client: GPUUtilizer):
    """Test training tasks."""
    print("\n🎓 Testing training tasks...")

    task = GPUTask(
        task_type="training",
        model="small-bert",
        priority=Priority.BATCH,
        timeout=120,
        memory_estimate=2048,
        batch_size=8,
    )

    start_time = time.time()
    result = await client.submit_and_wait(
        task, {"dataset": "small_corpus.txt"}, timeout=180
    )
    elapsed = time.time() - start_time

    if result.status.value == "completed":
        print(f"✅ Training completed: {elapsed:.2f}s")
    else:
        print(f"❌ Training failed: {result.error_message}")


async def test_processing(client: GPUUtilizer):
    """Test processing tasks."""
    print("\n⚙️ Testing processing tasks...")

    task = GPUTask(
        task_type="processing",
        model="data-processor",
        priority=Priority.BATCH,
        timeout=60,
        memory_estimate=1024,
        batch_size=32,
    )

    start_time = time.time()
    result = await client.submit_and_wait(
        task, {"data": "large_dataset.csv"}, timeout=120
    )
    elapsed = time.time() - start_time

    if result.status.value == "completed":
        print(f"✅ Processing completed: {elapsed:.2f}s")
    else:
        print(f"❌ Processing failed: {result.error_message}")


async def test_batch_processing(client: GPUUtilizer):
    """Test batch task submission."""
    print("\n📦 Testing batch processing...")

    # Create multiple tasks
    tasks = []
    input_data = []

    for i in range(5):
        task = GPUTask(
            task_type="inference",
            model="mobilenet-v3",
            priority=Priority.INTERACTIVE,
            timeout=30,
            memory_estimate=512,
            batch_size=1,
        )
        tasks.append(task)
        input_data.append({"image": f"batch_image_{i}.jpg"})

    # Submit batch
    start_time = time.time()
    job_ids = await client.submit_batch(tasks, input_data)
    print(f"✅ Submitted {len(job_ids)} tasks")

    # Wait for all results
    completed = 0
    failed = 0

    for job_id in job_ids:
        try:
            result = await client.wait_for_result(job_id, timeout=60)
            if result.status.value == "completed":
                completed += 1
            else:
                failed += 1
        except (grpc.RpcError, httpx.HTTPError, RuntimeError, TimeoutError, ValueError):
            failed += 1

    elapsed = time.time() - start_time
    print(f"✅ Batch completed: {completed} success, {failed} failed in {elapsed:.2f}s")


async def test_priority_handling(client: GPUUtilizer):
    """Test priority handling."""
    print("\n🎯 Testing priority handling...")

    # Submit low priority task first
    low_task = GPUTask(
        task_type="training",
        model="slow-model",
        priority=Priority.BEST_EFFORT,
        timeout=180,
        memory_estimate=4096,
    )

    low_job = await client.submit(low_task, {"dataset": "large_training_set.txt"})
    print("✅ Submitted low priority task")

    # Wait a bit, then submit high priority task
    await asyncio.sleep(1)

    high_task = GPUTask(
        task_type="inference",
        model="urgent-model",
        priority=Priority.REALTIME,
        timeout=10,
        memory_estimate=512,
    )

    start_time = time.time()
    high_result = await client.submit_and_wait(high_task, {"urgent": True}, timeout=30)
    high_elapsed = time.time() - start_time

    if high_result.status.value == "completed":
        print(f"✅ High priority task completed quickly: {high_elapsed:.2f}s")
    else:
        print(f"❌ High priority task failed: {high_result.error_message}")

    # Cancel low priority task
    cancelled = await client.cancel_job(low_job)
    if cancelled:
        print("✅ Successfully cancelled low priority task")
    else:
        print("⚠️ Low priority task was already completed or not found")


if __name__ == "__main__":
    print("Starting GPU Utilizer system test...")
    print("Make sure the server is running: python -m gpu_utilizer.cli serve")
    print()

    try:
        asyncio.run(test_system())
    except KeyboardInterrupt:
        print("\nTest interrupted by user")
    except (
        grpc.RpcError,
        httpx.HTTPError,
        RuntimeError,
        TimeoutError,
        ValueError,
    ) as e:
        print(f"\nTest failed with error: {e}")
        sys.exit(1)
