#!/usr/bin/env python3
"""Generate synthetic API traffic. Use scripts.gpu_benchmark for model benchmarks."""

import base64
import io
import time

from PIL import Image

try:
    from . import diagnostic_http
except ImportError:  # Running python scripts/<name>.py directly.
    import diagnostic_http

API_BASE = "http://localhost:8000"


def create_pytorch_inference_task(model_name="resnet50"):
    """Build a PyTorch inference task."""
    return {
        "task_id": f"pytorch_{model_name}_{int(time.time() * 1000)}",
        "task_type": "inference",
        "model": model_name,
        "version": "latest",
        "framework": "pytorch",
        "priority": 1,  # INTERACTIVE
        "timeout": 60,
        "max_retries": 2,
        "memory_estimate": 2048,  # 2 GiB for ResNet
        "batch_size": 4,
        "requires_model_cache": True,
        "allow_batching": True,
        "data_format": "tensor",
        "user_id": "pytorch_tester",
        "project_id": "computer_vision",
        "tags": {
            "model_type": "classification",
            "real_test": "true",
            "framework": "pytorch",
        },
    }


def create_upscaler_task(upscaler_type="esrgan"):
    """Build an image upscaling task."""
    return {
        "task_id": f"upscale_{upscaler_type}_{int(time.time() * 1000)}",
        "task_type": "processing",
        "model": f"{upscaler_type}_4x",
        "version": "latest",
        "framework": "pytorch",
        "priority": 2,  # BATCH
        "timeout": 120,
        "max_retries": 1,
        "memory_estimate": 4096,  # 4 GiB for upscaling
        "batch_size": 1,  # Upscale one image at a time
        "requires_model_cache": True,
        "allow_batching": False,
        "data_format": "image",
        "user_id": "upscaler_user",
        "project_id": "image_enhancement",
        "tags": {
            "model_type": "super_resolution",
            "scale_factor": "4x",
            "real_test": "true",
        },
    }


def create_training_task(model_type="cnn"):
    """Build a model training task."""
    return {
        "task_id": f"train_{model_type}_{int(time.time() * 1000)}",
        "task_type": "training",
        "model": f"{model_type}_custom",
        "version": "v1.0",
        "framework": "pytorch",
        "priority": 3,  # BACKGROUND
        "timeout": 300,  # Allow five minutes for training
        "max_retries": 1,
        "memory_estimate": 6144,  # 6 GiB for training
        "batch_size": 32,
        "requires_model_cache": False,
        "allow_batching": False,
        "data_format": "dataset",
        "user_id": "ml_researcher",
        "project_id": "model_training",
        "tags": {
            "model_type": "neural_network",
            "task": "classification",
            "epochs": "10",
            "real_test": "true",
        },
    }


def create_nlp_task(model_name="bert"):
    """Build an NLP task."""
    return {
        "task_id": f"nlp_{model_name}_{int(time.time() * 1000)}",
        "task_type": "inference",
        "model": f"{model_name}_base",
        "version": "latest",
        "framework": "transformers",
        "priority": 1,  # INTERACTIVE
        "timeout": 45,
        "max_retries": 2,
        "memory_estimate": 3072,  # 3 GiB for BERT
        "batch_size": 8,
        "requires_model_cache": True,
        "allow_batching": True,
        "data_format": "text",
        "user_id": "nlp_engineer",
        "project_id": "text_analysis",
        "tags": {
            "model_type": "transformer",
            "task": "text_classification",
            "real_test": "true",
        },
    }


def create_test_image():
    """Create a test image."""
    # Create a 224 by 224 RGB image
    img = Image.new("RGB", (224, 224), color="blue")

    # Encode as base64
    buffer = io.BytesIO()
    img.save(buffer, format="JPEG")
    img_base64 = base64.b64encode(buffer.getvalue()).decode()

    return img_base64


def submit_pytorch_job(task_data, input_description):
    """Submit a PyTorch job."""
    # Choose representative inputs for each task type
    input_data = {
        "description": input_description,
        "data_type": task_data.get("data_format", "tensor"),
        "batch_info": {
            "batch_size": task_data["batch_size"],
            "input_shape": "[3, 224, 224]" if "image" in input_description else "[512]",
        },
    }

    # Attach a test image for vision tasks
    if (
        task_data["data_format"] in ["image", "tensor"]
        and "image" in input_description.lower()
    ):
        input_data["sample_image"] = (
            create_test_image()[:100] + "..."
        )  # Truncate the log entry

    payload = {
        "task": task_data,
        "input_data": input_data,
        "client_id": "pytorch_real_test",
        "client_version": "1.0",
    }

    return diagnostic_http.submit(API_BASE, payload, timeout=15) | {"task": task_data}


def get_system_status():
    """Fetch server status."""
    return diagnostic_http.get_json(API_BASE, "status")


def test_computer_vision_pipeline():
    """Test the computer vision pipeline."""
    print("\n🖼️ === COMPUTER VISION PIPELINE ===")

    # Vision model variants
    cv_tasks = [
        ("resnet50", "ImageNet classification with 1000 classes"),
        ("efficientnet_b0", "Efficient image classification"),
        ("mobilenet_v2", "Mobile-optimized classification"),
        ("vgg16", "Classic CNN architecture"),
    ]

    submitted = []

    for model, description in cv_tasks:
        task = create_pytorch_inference_task(model)
        print(f"  📤 Submitting {model} classification...")

        result = submit_pytorch_job(task, f"Computer vision: {description}")
        if result["success"]:
            submitted.append(result)
            print(
                f"    ✅ Job ID: {result['job_id'][:25]}... | Memory: {task['memory_estimate']}MB"
            )
        else:
            print(f"    ❌ Error: {result['error'][:50]}...")

    return submitted


def test_image_upscaling():
    """Test image upscaling."""
    print("\n🔍 === IMAGE UPSCALING ===")

    # Upscaling model variants
    upscaling_tasks = [
        ("esrgan", "Enhanced Super-Resolution GAN 4x upscaling"),
        ("srcnn", "Super-Resolution CNN 2x upscaling"),
        ("edsr", "Enhanced Deep Residual Networks 4x"),
        ("rcan", "Residual Channel Attention Networks 4x"),
    ]

    submitted = []

    for upscaler, description in upscaling_tasks:
        task = create_upscaler_task(upscaler)
        print(f"  📤 Submitting {upscaler} upscaler...")

        result = submit_pytorch_job(task, f"Image upscaling: {description}")
        if result["success"]:
            submitted.append(result)
            print(
                f"    ✅ Job ID: {result['job_id'][:25]}... | Memory: {task['memory_estimate']}MB"
            )
        else:
            print(f"    ❌ Error: {result['error'][:50]}...")

    return submitted


def test_model_training():
    """Test model training."""
    print("\n🎓 === MODEL TRAINING ===")

    training_tasks = [
        ("cnn", "Convolutional Neural Network training on CIFAR-10"),
        ("resnet_custom", "Custom ResNet training with transfer learning"),
        ("autoencoder", "Variational Autoencoder training"),
    ]

    submitted = []

    for model_type, description in training_tasks:
        task = create_training_task(model_type)
        print(f"  📤 Submitting {model_type} training...")

        result = submit_pytorch_job(task, f"Model training: {description}")
        if result["success"]:
            submitted.append(result)
            print(
                f"    ✅ Job ID: {result['job_id'][:25]}... | Memory: {task['memory_estimate']}MB"
            )
        else:
            print(f"    ❌ Error: {result['error'][:50]}...")

    return submitted


def test_nlp_models():
    """Test NLP models."""
    print("\n📝 === NLP MODELS ===")

    nlp_tasks = [
        ("bert", "BERT text classification and sentiment analysis"),
        ("gpt2", "GPT-2 text generation and completion"),
        ("roberta", "RoBERTa masked language modeling"),
    ]

    submitted = []

    for model, description in nlp_tasks:
        task = create_nlp_task(model)
        print(f"  📤 Submitting {model} NLP...")

        result = submit_pytorch_job(task, f"NLP processing: {description}")
        if result["success"]:
            submitted.append(result)
            print(
                f"    ✅ Job ID: {result['job_id'][:25]}... | Memory: {task['memory_estimate']}MB"
            )
        else:
            print(f"    ❌ Error: {result['error'][:50]}...")

    return submitted


def monitor_ml_workload(duration=45):
    """Monitor the ML workload."""
    print(f"\n📊 === MONITORING ML WORKLOAD ({duration}s) ===")

    start_time = time.time()
    while time.time() - start_time < duration:
        status = get_system_status()

        if status:
            # Show details for ML jobs
            workers = status.get("workers", [])
            active_tasks = sum(1 for w in workers if w.get("status") == "busy")

            print(
                f"  🔥 [{int(time.time() - start_time):>2}s] "
                f"Queue: {status.get('total_queued_tasks', 0):>2} | "
                f"Running: {status.get('running_tasks', 0):>2} | "
                f"Active Workers: {active_tasks}/{len(workers)}"
            )

            # List the models currently running
            running_models = []
            for worker in workers:
                if worker.get("status") == "busy" and worker.get("current_task"):
                    task_id = worker.get("current_task", "")
                    if (
                        "pytorch" in task_id
                        or "train" in task_id
                        or "upscale" in task_id
                    ):
                        model_type = (
                            task_id.split("_")[1] if "_" in task_id else "unknown"
                        )
                        running_models.append(model_type)

            if running_models:
                print(f"    🧠 Active models: {', '.join(running_models)}")

        time.sleep(3)


def main():
    """Submit sample requests with different model names."""
    print("SYNTHETIC API WORKLOAD")
    print("=" * 60)
    print(
        "To benchmark pretrained weights, run python -m scripts.gpu_benchmark --download"
    )
    print()

    # Check the server
    status = get_system_status()
    if not status:
        print("❌ GPU Utilizer server unavailable!")
        print("   Run gpu-util serve")
        return

    print(
        f"✅ Server ready | GPU workers: {status.get('total_workers', 0)}"
        f" | Queue: {status.get('total_queued_tasks', 0)}"
    )

    all_jobs = []

    # Run all scenarios
    all_jobs.extend(test_computer_vision_pipeline())
    all_jobs.extend(test_image_upscaling())
    all_jobs.extend(test_model_training())
    all_jobs.extend(test_nlp_models())

    print(f"\n📈 Submitted {len(all_jobs)} ML jobs!")

    # Monitor execution
    monitor_ml_workload(duration=30)

    print("\n🎯 TEST COMPLETE!")
    print("   🌐 Check the results at http://localhost:8000")
    print("   Inspect the queue and GPU utilization in the dashboard.")


if __name__ == "__main__":
    main()
