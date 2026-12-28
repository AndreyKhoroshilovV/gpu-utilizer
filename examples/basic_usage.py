#!/usr/bin/env python3
"""Basic usage examples for GPU Utilizer."""

import asyncio
import os
import sys

import grpc
import httpx

sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from gpu_utilizer.api.client import (
    GPUUtilizer,
    quick_inference_sync,
)
from gpu_utilizer.models.task import (
    GPUTask,
    Priority,
)


async def example_async_usage():
    """Example of async usage."""
    print("=== Async Usage Example ===")

    # Create client
    async with GPUUtilizer() as client:
        # Check system health
        if not await client.health_check():
            print("GPU Utilizer server is not healthy!")
            return

        print("✓ Server is healthy")

        # Get system status
        status = await client.get_status()
        print(
            f"✓ System status: {status.active_workers} workers"
            f", {status.total_queued_tasks} queued tasks"
        )

        # Create a simple inference task
        task = GPUTask(
            task_type="inference",
            model="resnet50",
            priority=Priority.INTERACTIVE,
            timeout=30,
            memory_estimate=2048,  # 2GB
            batch_size=1,
        )

        # Submit task
        job_id = await client.submit(task, input_data={"image": "example.jpg"})
        print(f"✓ Submitted task, job_id: {job_id}")

        # Wait for result
        try:
            result = await client.wait_for_result(job_id, timeout=60)
            print("✓ Task completed successfully")
            print(f"  Status: {result.status}")
            print(f"  Execution time: {result.execution_time:.2f}s")
            print(f"  GPU memory used: {result.gpu_memory_used}MB")
            print(f"  Result: {result.result_data}")
        except (
            grpc.RpcError,
            httpx.HTTPError,
            RuntimeError,
            TimeoutError,
            ValueError,
        ) as e:
            print(f"✗ Task failed: {e}")


def example_sync_usage():
    """Example of synchronous usage."""
    print("\n=== Sync Usage Example ===")

    # Create client
    with GPUUtilizer() as client:
        # Check system health
        if not client.health_check_sync():
            print("GPU Utilizer server is not healthy!")
            return

        print("✓ Server is healthy")

        # Create a training task
        task = GPUTask(
            task_type="training",
            model="bert-base",
            priority=Priority.BATCH,
            timeout=300,  # 5 minutes
            memory_estimate=4096,  # 4GB
            batch_size=16,
        )

        # Submit and wait for completion
        try:
            result = client.submit_and_wait_sync(
                task, input_data={"dataset": "train.jsonl", "epochs": 1}, timeout=360
            )
            print("✓ Training completed successfully")
            print(f"  Status: {result.status}")
            print(f"  Execution time: {result.execution_time:.2f}s")
            print(f"  Result: {result.result_data}")
        except (
            grpc.RpcError,
            httpx.HTTPError,
            RuntimeError,
            TimeoutError,
            ValueError,
        ) as e:
            print(f"✗ Training failed: {e}")


async def example_batch_submission():
    """Example of batch task submission."""
    print("\n=== Batch Submission Example ===")

    async with GPUUtilizer() as client:
        # Create multiple inference tasks
        tasks = []
        input_data = []

        for i in range(5):
            task = GPUTask(
                task_type="inference",
                model="yolo-v8",
                priority=Priority.INTERACTIVE,
                timeout=30,
                memory_estimate=1024,  # 1GB
                batch_size=1,
            )
            tasks.append(task)
            input_data.append({"image": f"batch_image_{i}.jpg"})

        # Submit all tasks
        job_ids = await client.submit_batch(tasks, input_data)
        print(f"✓ Submitted {len(job_ids)} tasks")

        # A single gRPC stream returns results for the group.
        results = await client.wait_for_results(job_ids, timeout=60)
        for result in results:
            print(f"  Task {result.job_id}: {result.status}")

        print(f"✓ Completed {len(results)} out of {len(job_ids)} tasks")


def example_quick_inference():
    """Example of quick inference helper."""
    print("\n=== Quick Inference Example ===")

    try:
        result = quick_inference_sync(
            model="mobilenet-v3",
            input_data={"image": "test.jpg"},
            priority=Priority.REALTIME,
            timeout=10,
        )

        print("✓ Quick inference completed")
        print(f"  Status: {result.status}")
        print(f"  Execution time: {result.execution_time:.2f}s")
        print(f"  Result: {result.result_data}")

    except (
        grpc.RpcError,
        httpx.HTTPError,
        RuntimeError,
        TimeoutError,
        ValueError,
    ) as e:
        print(f"✗ Quick inference failed: {e}")


async def example_priority_management():
    """Example of priority and queue management."""
    print("\n=== Priority Management Example ===")

    async with GPUUtilizer() as client:
        # Submit high priority task
        high_priority_task = GPUTask(
            task_type="inference",
            model="emergency-model",
            priority=Priority.REALTIME,
            timeout=5,
            memory_estimate=512,
        )

        # Submit low priority task
        low_priority_task = GPUTask(
            task_type="training",
            model="background-model",
            priority=Priority.BEST_EFFORT,
            timeout=600,
            memory_estimate=8192,
        )

        # Submit both tasks
        high_job = await client.submit(high_priority_task, {"urgent": True})
        low_job = await client.submit(low_priority_task, {"dataset": "large.csv"})

        print(f"✓ Submitted high priority job: {high_job}")
        print(f"✓ Submitted low priority job: {low_job}")

        # The high priority task should complete first
        high_result = await client.wait_for_result(high_job, timeout=30)
        print(f"✓ High priority task completed in {high_result.execution_time:.2f}s")

        # Cancel the low priority task if needed
        cancelled = await client.cancel_job(low_job)
        if cancelled:
            print("✓ Cancelled low priority task")
        else:
            print("✓ Low priority task was already running/completed")


async def main():
    """Run all examples."""
    print("GPU Utilizer Usage Examples")
    print("=" * 40)

    try:
        await example_async_usage()
        example_sync_usage()
        await example_batch_submission()
        example_quick_inference()
        await example_priority_management()

        print("\n" + "=" * 40)
        print("All examples completed!")

    except (
        grpc.RpcError,
        httpx.HTTPError,
        RuntimeError,
        TimeoutError,
        ValueError,
    ) as e:
        print(f"\nExample failed: {e}")
        print("Make sure GPU Utilizer server is running:")
        print("  docker-compose up -d")
        print("  # or")
        print("  python -m gpu_utilizer.cli serve")


if __name__ == "__main__":
    asyncio.run(main())
