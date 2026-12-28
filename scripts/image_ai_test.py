#!/usr/bin/env python3
"""Exercise image-processing task submissions."""

import random
import time

try:
    from . import diagnostic_http
except ImportError:  # Running python scripts/<name>.py directly.
    import diagnostic_http

API_BASE = "http://localhost:8000"


def create_real_esrgan_task():
    """Build a Real-ESRGAN upscaling task."""
    return {
        "task_id": f"real_esrgan_4x_{int(time.time() * 1000)}",
        "task_type": "processing",
        "model": "Real-ESRGAN_x4plus",
        "version": "v0.2.5",
        "framework": "pytorch",
        "priority": 2,  # BATCH priority for work that can wait
        "timeout": 180,
        "max_retries": 2,
        "memory_estimate": 5120,  # 5 GiB for Real-ESRGAN
        "batch_size": 1,  # Upscale one image at a time
        "requires_model_cache": True,
        "allow_batching": False,
        "data_format": "image",
        "user_id": "photo_editor",
        "project_id": "image_enhancement",
        "tags": {
            "model_family": "esrgan",
            "upscale_factor": "4x",
            "output_format": "png",
            "use_case": "photo_restoration",
        },
    }


def create_stable_diffusion_task():
    """Build a Stable Diffusion image generation task."""
    prompts = [
        "A beautiful landscape with mountains and lake at sunset",
        "Portrait of a robot in cyberpunk style",
        "Abstract art with colorful geometric shapes",
        "Cat wearing a space suit floating in space",
    ]

    return {
        "task_id": f"stable_diffusion_{int(time.time() * 1000)}",
        "task_type": "inference",
        "model": "stable-diffusion-v2-1",
        "version": "latest",
        "framework": "diffusers",
        "priority": 1,  # INTERACTIVE priority for user-facing requests
        "timeout": 120,
        "max_retries": 1,
        "memory_estimate": 8192,  # 8 GiB for Stable Diffusion
        "batch_size": 1,
        "requires_model_cache": True,
        "allow_batching": False,
        "data_format": "text_to_image",
        "user_id": "ai_artist",
        "project_id": "generative_art",
        "tags": {
            "model_family": "diffusion",
            "steps": "50",
            "guidance_scale": "7.5",
            "prompt": random.choice(prompts)[:50],
        },
    }


def create_yolo_detection_task():
    """Build a YOLO object detection task."""
    return {
        "task_id": f"yolo_v8_detect_{int(time.time() * 1000)}",
        "task_type": "inference",
        "model": "yolov8n",  # Use the nano variant for fast detection
        "version": "latest",
        "framework": "ultralytics",
        "priority": 0,  # REALTIME priority for low-latency detection
        "timeout": 30,
        "max_retries": 3,
        "memory_estimate": 2048,  # 2 GiB for YOLO nano
        "batch_size": 4,  # Detection supports batching
        "requires_model_cache": True,
        "allow_batching": True,
        "data_format": "image",
        "user_id": "security_system",
        "project_id": "object_detection",
        "tags": {
            "model_family": "yolo",
            "detection_classes": "80",
            "input_size": "640x640",
            "use_case": "realtime_detection",
        },
    }


def create_face_restoration_task():
    """Build a face restoration task."""
    return {
        "task_id": f"gfpgan_restore_{int(time.time() * 1000)}",
        "task_type": "processing",
        "model": "GFPGANv1.4",
        "version": "latest",
        "framework": "pytorch",
        "priority": 2,  # BATCH
        "timeout": 90,
        "max_retries": 2,
        "memory_estimate": 4096,  # 4 GiB for GFPGAN
        "batch_size": 1,
        "requires_model_cache": True,
        "allow_batching": False,
        "data_format": "image",
        "user_id": "photo_restorer",
        "project_id": "face_enhancement",
        "tags": {
            "model_family": "gfpgan",
            "restoration_type": "face",
            "output_quality": "high",
            "use_case": "photo_restoration",
        },
    }


def create_style_transfer_task():
    """Build a style transfer task."""
    styles = ["van_gogh", "picasso", "monet", "kandinsky"]

    return {
        "task_id": f"style_transfer_{int(time.time() * 1000)}",
        "task_type": "processing",
        "model": "neural_style_transfer",
        "version": "v2.0",
        "framework": "pytorch",
        "priority": 1,  # INTERACTIVE
        "timeout": 60,
        "max_retries": 2,
        "memory_estimate": 3072,  # 3 GiB for style transfer
        "batch_size": 1,
        "requires_model_cache": True,
        "allow_batching": False,
        "data_format": "image",
        "user_id": "digital_artist",
        "project_id": "style_transfer",
        "tags": {
            "model_family": "style_transfer",
            "style": random.choice(styles),
            "strength": "0.8",
            "use_case": "artistic_filter",
        },
    }


def submit_ai_job(task_data):
    """Submit an image-processing job."""
    # Choose inputs for each task type
    prompt = task_data["tags"].get("prompt", "AI generated image")
    input_descriptions = {
        "real_esrgan": "Low resolution photo (512x512) for 4x upscaling to 2048x2048",
        "stable_diffusion": f"Text prompt: '{prompt}'",
        "yolo": "Batch of 4 images for object detection (cars, people, animals)",
        "gfpgan": "Old damaged portrait photo for face restoration",
        "style_transfer": f"Photo with {task_data['tags'].get('style', 'artistic')} style transfer",
    }

    # Infer the task type from task_id
    task_type = None
    for ai_type in input_descriptions:
        if ai_type in task_data["task_id"]:
            task_type = ai_type
            break

    input_data = {
        "description": input_descriptions.get(task_type, "AI image processing task"),
        "task_type": task_data["task_type"],
        "expected_output": "High quality processed image",
        "input_format": task_data["data_format"],
        "model_info": {
            "name": task_data["model"],
            "framework": task_data["framework"],
            "memory_req": f"{task_data['memory_estimate']}MB",
        },
    }

    payload = {
        "task": task_data,
        "input_data": input_data,
        "client_id": "image_ai_test",
        "client_version": "1.0",
    }

    return diagnostic_http.submit(API_BASE, payload) | {"task": task_data}


def get_system_status():
    """Fetch server status."""
    return diagnostic_http.get_json(API_BASE, "status")


def test_image_upscaling_suite():
    """Test the upscaling models."""
    print("\n🔍 === IMAGE UPSCALING SUITE ===")

    submitted = []

    # Real-ESRGAN
    print("  📤 Real-ESRGAN 4x upscaling...")
    task = create_real_esrgan_task()
    result = submit_ai_job(task)
    if result["success"]:
        submitted.append(result)
        print(
            f"    ✅ {task['model']}"
            f" | Memory: {task['memory_estimate']}MB | Job: {result['job_id'][:20]}..."
        )
    else:
        print(f"    ❌ Error: {result['error'][:50]}...")

    return submitted


def test_generative_ai():
    """Test generative models."""
    print("\n🎨 === GENERATIVE AI MODELS ===")

    submitted = []

    # Stable Diffusion
    for i in range(2):  # Two distinct prompts
        print(f"  📤 Stable Diffusion generation #{i + 1}...")
        task = create_stable_diffusion_task()
        result = submit_ai_job(task)
        if result["success"]:
            submitted.append(result)
            prompt = task["tags"]["prompt"][:30]
            print(f"    ✅ Prompt: '{prompt}...' | Memory: {task['memory_estimate']}MB")
        else:
            print(f"    ❌ Error: {result['error'][:50]}...")

        time.sleep(1)  # Pause between jobs

    return submitted


def test_computer_vision():
    """Test computer vision models."""
    print("\n👁️ === COMPUTER VISION ===")

    submitted = []

    # YOLO detection
    for i in range(3):  # Three detection jobs
        print(f"  📤 YOLO v8 object detection #{i + 1}...")
        task = create_yolo_detection_task()
        result = submit_ai_job(task)
        if result["success"]:
            submitted.append(result)
            print(
                f"    ✅ {task['model']}"
                f" | Batch: {task['batch_size']} | Priority: {task['priority']} (REALTIME)"
            )
        else:
            print(f"    ❌ Error: {result['error'][:50]}...")

    return submitted


def test_image_restoration():
    """Test image restoration."""
    print("\n🔧 === IMAGE RESTORATION ===")

    submitted = []

    # Face restoration
    print("  📤 GFPGAN face restoration...")
    task = create_face_restoration_task()
    result = submit_ai_job(task)
    if result["success"]:
        submitted.append(result)
        print(f"    ✅ {task['model']} | Memory: {task['memory_estimate']}MB")
    else:
        print(f"    ❌ Error: {result['error'][:50]}...")

    # Style transfer
    print("  📤 Neural style transfer...")
    task = create_style_transfer_task()
    result = submit_ai_job(task)
    if result["success"]:
        submitted.append(result)
        style = task["tags"]["style"]
        print(f"    ✅ Style: {style} | Memory: {task['memory_estimate']}MB")
    else:
        print(f"    ❌ Error: {result['error'][:50]}...")

    return submitted


def monitor_ai_workload(duration=60):
    """Monitor GPU memory during the image workload."""
    print(f"\n📊 === AI WORKLOAD MONITORING ({duration}s) ===")

    start_time = time.time()
    while time.time() - start_time < duration:
        status = get_system_status()

        if status:
            workers = status.get("workers", [])
            queue_stats = status.get("queue_stats", {})

            # Summarize the load by priority
            priority_loads = {}
            for priority, stats in queue_stats.items():
                total_load = stats.get("pending_count", 0) + stats.get(
                    "running_count", 0
                )
                if total_load > 0:
                    priority_names = {
                        0: "REALTIME",
                        1: "INTERACTIVE",
                        2: "BATCH",
                        3: "BACKGROUND",
                        4: "BEST_EFFORT",
                    }
                    priority_loads[
                        priority_names.get(int(priority), f"P{priority}")
                    ] = total_load

            print(
                f"  🧠 [{int(time.time() - start_time):>2}s] "
                f"Queue: {status.get('total_queued_tasks', 0):>2} | "
                f"Running: {status.get('running_tasks', 0):>2} | "
                f"Workers: {len([w for w in workers if w.get('status') == 'busy'])}/{len(workers)}"
            )

            if priority_loads:
                loads_str = ", ".join(
                    [f"{name}: {load}" for name, load in priority_loads.items()]
                )
                print(f"    ⚡ Priority loads: {loads_str}")

            # Show the active task types
            running_ai = []
            for worker in workers:
                if worker.get("status") == "busy" and worker.get("current_task"):
                    task_id = worker.get("current_task", "")
                    if any(
                        ai_type in task_id
                        for ai_type in [
                            "esrgan",
                            "diffusion",
                            "yolo",
                            "gfpgan",
                            "style",
                        ]
                    ):
                        ai_type = next(
                            (
                                t
                                for t in [
                                    "esrgan",
                                    "diffusion",
                                    "yolo",
                                    "gfpgan",
                                    "style",
                                ]
                                if t in task_id
                            ),
                            "unknown",
                        )
                        running_ai.append(ai_type)

            if running_ai:
                print(f"    🎨 Active AI: {', '.join(running_ai)}")

        time.sleep(4)


def main():
    """Run the image workload."""
    print("🎨 IMAGE MODEL WORKLOAD")
    print("=" * 65)
    print("🚀 Upscaling, image generation and object detection!")
    print()

    # Check the server
    status = get_system_status()
    if not status:
        print("❌ GPU Utilizer server unavailable!")
        return

    workers_count = len(status.get("workers", []))
    print(
        f"✅ Server ready | GPU workers: {workers_count} | Estimated memory: ~{workers_count * 8} GiB"
    )

    all_jobs = []

    # Run all image workload scenarios
    all_jobs.extend(test_image_upscaling_suite())
    all_jobs.extend(test_generative_ai())
    all_jobs.extend(test_computer_vision())
    all_jobs.extend(test_image_restoration())

    success_count = len(all_jobs)
    total_memory = sum(job["task"]["memory_estimate"] for job in all_jobs)

    print(f"\n📈 Submitted {success_count} image jobs!")
    print(f"   💾 Estimated total memory: ~{total_memory / 1024:.1f} GiB")
    print("   🎯 Types: upscaling, generation, detection and restoration")

    # Monitor the image workload
    monitor_ai_workload(duration=45)

    print("\n🎉 IMAGE WORKLOAD COMPLETE!")
    print("   🌐 Results: http://localhost:8000")
    print("   💡 Check GPU utilization in the dashboard!")


if __name__ == "__main__":
    main()
