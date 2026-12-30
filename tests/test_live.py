"""Opt-in live SDK -> gRPC/HTTP -> Redis -> child integration."""

import asyncio
import hashlib
import hmac
import io
import json
import os
import shutil
import socket
import subprocess
import sys
from pathlib import Path
from uuid import uuid4

import pytest
import uvicorn
from fastapi import Response
from redis.asyncio import Redis

from examples.image_tasks import classify
from examples.jobs import reverse, square, sum_range
from examples.queue_demo import main as demo
from gpu_utilizer import GPUUtilizer
from gpu_utilizer.api.server import create_app
from gpu_utilizer.config.settings import Settings
from gpu_utilizer.workers.standalone_worker import StandaloneWorker
from scripts.bench_weights import FILES

REDIS = os.getenv("GPU_UTILIZER_TEST_REDIS_URL", "")
pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(not REDIS, reason="set GPU_UTILIZER_TEST_REDIS_URL"),
]


@pytest.fixture(name="notifications")
def notifications_fixture():
    """Collect signed webhook requests on the test loopback server."""
    return asyncio.Queue()


@pytest.fixture(name="web")
async def web_fixture(tmp_path, monkeypatch, request, notifications):
    """Start live HTTP and RPC endpoints on ephemeral ports."""
    use_gpu = bool(request.node.get_closest_marker("gpu"))
    namespace = "gpu_utilizer:live:" + uuid4().hex
    if use_gpu:
        cache = tmp_path / "hub" / "checkpoints"
        cache.mkdir(parents=True)
        source = Path(os.getenv("GPU_BENCH_WEIGHTS", ".bench-cache")) / "resnet18.pth"
        assert hashlib.sha256(source.read_bytes()).hexdigest() == FILES[source.name][1]
        shutil.copyfile(source, cache / "resnet18-f37072fd.pth")
        monkeypatch.setenv("TORCH_HOME", str(tmp_path))
    else:
        monkeypatch.setattr("gpu_utilizer.workers.gpu_worker.PYNVML_AVAILABLE", False)
        monkeypatch.setattr(
            "gpu_utilizer.core.agent_registry._device_keys",
            lambda ids: [f"cpu-{index}" for index in ids],
        )
    settings = Settings(
        redis_url=REDIS,
        namespace=namespace,
        admin_api_key="local-test",
        grpc_port=0,
        gpu_ids=[0],
        max_workers=1,
        auto_scaling=False,
        workers=1,
        api_only=getattr(request, "param", None) == "api-only",
        model_warmup=(
            {"resnet18": "latest"}
            if getattr(request, "param", None) == "preload"
            else {}
        ),
        artifact_root=str(tmp_path / "artifacts"),
        handler_modules=["examples.jobs", "examples.image_tasks"],
    )
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    url = f"http://127.0.0.1:{sock.getsockname()[1]}"
    monkeypatch.setenv("GPU_UTIL_URL", url)
    monkeypatch.setenv("API_KEY", settings.admin_api_key)
    if getattr(request, "param", None) in {"grpc", "http"}:
        settings.webhook_urls = [url + "/test-completion"]
        settings.webhook_secret = "test-signing-key"
    app = create_app(settings)

    @app.middleware("http")
    async def accept_test_callback(request, call_next):
        if request.method == "POST" and request.url.path == "/test-completion":
            await notifications.put((request.headers, await request.body()))
            return Response(status_code=204)
        return await call_next(request)

    server = uvicorn.Server(uvicorn.Config(app, log_config=None, ws="none"))
    run = asyncio.create_task(server.serve(sockets=[sock]))
    try:
        for _ in range(4500 if use_gpu else 500):
            if server.started or run.done():
                break
            await asyncio.sleep(0.02)
        assert server.started
        if getattr(request, "param", None) not in {"http", "cold"}:
            monkeypatch.setenv(
                "GPU_UTIL_URL", f"grpc://127.0.0.1:{app.state.server.grpc_port}"
            )
        yield settings
    finally:
        server.should_exit = True
        await asyncio.wait_for(run, timeout=30)
        sock.close()
        async with Redis.from_url(REDIS) as client:
            owned = [key async for key in client.scan_iter(match=namespace + ":*")]
            if owned:
                await client.unlink(*owned)


@pytest.mark.parametrize("web", ["grpc", "http"], indirect=True)
async def test_live_sdk_example(web, notifications):
    """Run SDK workflows, webhook delivery and device drain on each transport."""
    await asyncio.wait_for(asyncio.to_thread(demo), 30)
    async with GPUUtilizer() as client:
        pipeline = (square >> sum_range >> square).using(client)
        job = await pipeline.adelay(3, callback_url=web.webhook_urls[0])
        assert await job.aget(12) == sum(range(9)) ** 2
        headers, body = await asyncio.wait_for(notifications.get(), 8)
        assert headers["idempotency-key"] == job.job_id
        signature = hmac.new(web.webhook_secret.encode(), body, hashlib.sha256)
        assert headers["x-gpu-signature"] == "sha256=" + signature.hexdigest()
        assert json.loads(body)["status"] == "completed"
        binary = await (reverse >> reverse).using(client).adelay(b"pipeline")
        assert await binary.aget(12) == b"pipeline"
        assert [e["status"] async for e in binary.events(3)] == ["completed"]
        assert (await client.get_runtime())["max_workers"] == 1
        assert await client.get_agents()
        assert (await client.get_scaling())["current_workers"] == 1
        assert (await client.get_memory())["workers"]
        assert await client.set_auto_scaling(False) is False
        assert await client.set_workers(1) == 1
        assert await client.drain_gpu(0, timeout=12)
        queued = await square.using(client).adelay(9)
        assert (await client.get_scaling())["current_workers"] == 0
        assert await client.get_result(queued.job_id) is None
        assert await client.resume_gpu(0)
        assert await queued.aget(20) == 81


@pytest.mark.parametrize("web", ["api-only"], indirect=True)
async def test_live_cli_separate_agent(web, monkeypatch):
    """Submit through the CLI to an independent execution agent."""
    settings = web.model_copy(update={"api_only": False})
    monkeypatch.setattr(
        "gpu_utilizer.workers.standalone_worker.get_settings", lambda: settings
    )
    agent = StandaloneWorker("standalone-test")
    running = asyncio.create_task(agent.start())
    try:
        await asyncio.wait_for(agent.ready.wait(), 20)
        command = [
            sys.executable,
            "-B",
            "-m",
            "gpu_utilizer.cli",
            "inference",
            "--handler",
            "echo",
            "--data",
            '{"message":"hello"}',
        ]
        cli = await asyncio.to_thread(
            subprocess.run, command, capture_output=True, timeout=20, text=True
        )
        assert cli.returncode == 0, cli.stderr
        result = json.loads(cli.stdout)
        assert result["status"] == "completed"
        assert result["result_data"]["echo"] == {"message": "hello"}
        assert result["worker_id"].startswith("standalone-test_")
    finally:
        agent.shutdown.set()
        await asyncio.wait_for(running, 30)


@pytest.mark.gpu
@pytest.mark.skipif(
    os.getenv("GPU_UTILIZER_TEST_CUDA") != "1", reason="opt-in CUDA test"
)
@pytest.mark.parametrize("web", ["grpc-cold"], indirect=True)
async def test_live_resnet_matches_direct_eager_on_distinct_pngs(web):
    """Compare two SDK results to the same-device, single-image FP32 reference."""
    import torch
    from PIL import Image
    from torchvision.models import ResNet18_Weights, resnet18

    root = Path(os.getenv("GPU_BENCH_WEIGHTS", ".bench-cache"))
    net = resnet18(weights=None)
    net.load_state_dict(
        torch.load(root / "resnet18.pth", map_location="cpu", weights_only=True)
    )
    net.eval().cuda()
    weights = ResNet18_Weights.IMAGENET1K_V1
    controls = []
    async with GPUUtilizer() as client:
        for index, name in enumerate(("dashboard.png", "dashboard-mobile.png")):
            blob = (Path(__file__).parents[1] / "docs" / name).read_bytes()
            with torch.inference_mode(), Image.open(io.BytesIO(blob)) as image:
                x = weights.transforms()(image.convert("RGB")).unsqueeze(0).cuda()
                scores = net(x).softmax(1)
                assert torch.isfinite(scores).all()
                probability, category = scores.max(1)
                control = {
                    "label": weights.meta["categories"][category.item()],
                    "probability": probability.item(),
                }
            controls.append(control)
            job = await classify.using(client).adelay(
                input_url=await client.upload(blob)
            )
            result = await client.wait_for_result(job.job_id, timeout=90)
            assert result.job_id == job.job_id and result.model_cache_hit == bool(index)
            assert result.result_data == control
    assert controls[0] != controls[1]


@pytest.mark.gpu
@pytest.mark.skipif(
    os.getenv("GPU_UTILIZER_TEST_CUDA") != "1", reason="opt-in CUDA test"
)
@pytest.mark.parametrize("web", ["cold", "preload"], indirect=True)
async def test_live_gpu_image_classification(web):
    """Check CUDA inference, caching and drain with and without preloading."""
    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (240, 240), color=(20, 120, 35)).save(buf, format="PNG")
    async with GPUUtilizer() as client:
        url = await client.upload(buf.getvalue())
        first = await classify.using(client).adelay(input_url=url)
        first_result = await client.wait_for_result(first.job_id, timeout=90)
        assert first_result.model_cache_hit == bool(web.model_warmup)
        value = first_result.result_data
        assert value is not None
        assert value["label"] and 0 < value["probability"] <= 1
        second = await classify.using(client).adelay(input_url=url)
        r = await client.wait_for_result(second.job_id, timeout=10)
        assert r.result_data == value and r.model_cache_hit
        assert r.gpu_memory_used is not None and r.gpu_memory_used > 0
        assert r.peak_memory_mb is not None and r.peak_memory_mb > 0
        status = await client.get_status()
        assert status.gpu_count == 1 and status.gpus[0].telemetry_available
        assert status.metrics["model_loads"] == 1 and status.metrics[
            "model_cache_hits"
        ] == 1 + int(bool(web.model_warmup))
        assert await client.drain_gpu(0, timeout=20)
        assert (await client.get_scaling())["current_workers"] == 0
