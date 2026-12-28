#!/usr/bin/env python3
"""Script to submit batch jobs to GPU Utilizer for testing."""

import argparse
import asyncio
import json
import os
import random
import time
from typing import TypedDict

import grpc
import httpx

from gpu_utilizer import GPUTask, GPUUtilizer


class JobTemplate(TypedDict):
    """Defaults for generating a batch of jobs of one type."""

    task_type: str
    framework: str
    priority: int
    timeout: int
    memory_estimate: int
    batch_size: int
    models: list[str]


JOB_TEMPLATES: dict[str, JobTemplate] = {
    "inference": {
        "task_type": "inference",
        "framework": "pytorch",
        "priority": 2,
        "timeout": 60,
        "memory_estimate": 1024,
        "batch_size": 1,
        "models": ["llama-2-7b", "bert-base", "resnet50", "gpt-3.5-turbo"],
    },
    "training": {
        "task_type": "training",
        "framework": "pytorch",
        "priority": 3,
        "timeout": 300,
        "memory_estimate": 4096,
        "batch_size": 8,
        "models": ["custom-model", "fine-tune-bert", "train-resnet"],
    },
    "preprocessing": {
        "task_type": "preprocessing",
        "framework": "huggingface",
        "priority": 4,
        "timeout": 120,
        "memory_estimate": 2048,
        "batch_size": 16,
        "models": ["tokenizer", "data-prep", "feature-extract"],
    },
}


class BatchJobSubmitter:
    """Submit and monitor a batch of SDK jobs."""

    def __init__(self, base_url: str | None = None):
        self.client = GPUUtilizer(
            base_url, client_id="batch_submitter", api_key=os.getenv("API_KEY")
        )

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        await self.client.close()

    async def submit_job(self, task_data: dict, input_data: str = "test input") -> dict:
        """Submit a single job."""
        try:
            job_id = await self.client.submit(
                GPUTask.model_validate(task_data), input_data
            )
            return {"success": True, "job_id": job_id, "status": "submitted"}
        except (
            grpc.RpcError,
            httpx.HTTPError,
            ValueError,
            RuntimeError,
            TimeoutError,
        ) as e:
            return {"success": False, "error": str(e)}

    def generate_task(self, job_type: str, index: int) -> dict:
        """Generate a task based on template."""
        template = JOB_TEMPLATES[job_type].copy()

        # Random variations
        model = random.choice(template["models"])
        priority = (
            random.choice([1, 2, 3])
            if job_type == "inference"
            else template["priority"]
        )
        batch_size = random.randint(1, template["batch_size"])
        memory = template["memory_estimate"] + random.randint(-512, 512)

        return {
            "task_id": f"{job_type}_{index}_{int(time.time() * 1000)}",
            "task_type": template["task_type"],
            "model": model,
            "version": "latest",
            "framework": template["framework"],
            "priority": priority,
            "timeout": template["timeout"],
            "max_retries": 3,
            "memory_estimate": max(512, memory),
            "compute_capability": "auto",
            "cuda_version": "auto",
            "batch_size": batch_size,
            "requires_model_cache": True,
            "allow_batching": True,
            "input_url": f"s3://test-bucket/input_{index}.dat",
            "output_url": f"s3://test-bucket/output_{index}.dat",
            "data_format": "tensor",
            "user_id": f"user_{random.randint(1, 10)}",
            "team_id": f"team_{random.randint(1, 3)}",
            "project_id": f"project_{random.randint(1, 5)}",
            "tags": {
                "experiment": f"batch_test_{int(time.time())}",
                "priority": str(priority),
                "batch_id": f"batch_{index // 10}",
            },
        }

    async def submit_batch(
        self,
        job_types: list[str],
        count_per_type: int = 10,
        delay_between_jobs: float = 0.1,
        concurrent_limit: int = 5,
    ) -> dict:
        """Submit a batch of jobs with rate limiting."""

        print("🚀 Starting batch job submission...")
        print(f"📊 Types: {job_types}")
        print(f"🔢 Count per type: {count_per_type}")
        print(f"⏱️ Delay between jobs: {delay_between_jobs}s")
        print(f"🔀 Concurrent limit: {concurrent_limit}")
        print("-" * 50)

        # Generate all tasks
        tasks_to_submit = []
        for job_type in job_types:
            for i in range(count_per_type):
                task_data = self.generate_task(job_type, i)
                input_data = f"Test input data for {job_type} task #{i}"
                tasks_to_submit.append((task_data, input_data))

        # Submit with semaphore for concurrency control
        semaphore = asyncio.Semaphore(concurrent_limit)
        results = {"submitted": [], "failed": []}

        async def submit_with_limit(task_data, input_data):
            async with semaphore:
                result = await self.submit_job(task_data, input_data)
                if delay_between_jobs > 0:
                    await asyncio.sleep(delay_between_jobs)
                return result, task_data["task_id"]

        # Submit all tasks
        submission_tasks = [
            submit_with_limit(task_data, input_data)
            for task_data, input_data in tasks_to_submit
        ]

        print(f"📤 Submitting {len(submission_tasks)} jobs...")

        completed_tasks = await asyncio.gather(
            *submission_tasks, return_exceptions=True
        )

        # Process results
        for result in completed_tasks:
            if isinstance(result, Exception):
                results["failed"].append({"task_id": "unknown", "error": str(result)})
            elif isinstance(result, BaseException):
                raise result
            else:
                submit_result, task_id = result
                if submit_result["success"]:
                    results["submitted"].append(
                        {
                            "task_id": task_id,
                            "job_id": submit_result["job_id"],
                            "status": submit_result["status"],
                        }
                    )
                    print(f"✅ {task_id} → {submit_result['job_id']}")
                else:
                    results["failed"].append(
                        {
                            "task_id": task_id,
                            "error": submit_result["error"],
                            "status_code": submit_result.get("status_code"),
                        }
                    )
                    print(f"❌ {task_id} → {submit_result['error']}")

        print("-" * 50)
        print(
            f"📈 Results: {len(results['submitted'])} succeeded, {len(results['failed'])} failed"
        )

        return results


async def main():
    """Submit a configured batch and optionally export the results."""
    parser = argparse.ArgumentParser(description="Submit batch jobs to GPU Utilizer")
    parser.add_argument(
        "--types",
        nargs="+",
        choices=["inference", "training", "preprocessing"],
        default=["inference", "preprocessing"],
        help="Job types to submit",
    )
    parser.add_argument("--count", type=int, default=10, help="Number of jobs per type")
    parser.add_argument(
        "--delay",
        type=float,
        default=0.1,
        help="Delay between job submissions (seconds)",
    )
    parser.add_argument(
        "--concurrent", type=int, default=5, help="Maximum concurrent submissions"
    )
    parser.add_argument(
        "--url", help="GPU_UTIL_URL override, e.g. grpc://127.0.0.1:50051"
    )

    args = parser.parse_args()

    async with BatchJobSubmitter(args.url) as submitter:
        results = await submitter.submit_batch(
            job_types=args.types,
            count_per_type=args.count,
            delay_between_jobs=args.delay,
            concurrent_limit=args.concurrent,
        )

        # Save results
        timestamp = int(time.time())
        results_file = f"batch_results_{timestamp}.json"
        with open(results_file, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)

        print(f"💾 Results saved to {results_file}")

        # Show failed jobs if any
        if results["failed"]:
            print("\n❌ Failed jobs:")
            for failed in results["failed"][:5]:  # Show first 5
                print(f"  - {failed['task_id']}: {failed['error']}")
            if len(results["failed"]) > 5:
                print(f"  ... and {len(results['failed']) - 5} more")


if __name__ == "__main__":
    asyncio.run(main())
