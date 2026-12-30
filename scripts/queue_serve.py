"""Export an ONNX repository for Triton or start a loopback Ray Serve replica.

Run separately from scripts.queue_comparison. The client never starts or
stops an inference service. Both commands require local ResNet18 weights.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import secrets
import shutil
import time
from importlib import import_module
from pathlib import Path
from typing import Any

from .bench_weights import FILES
from .queue_http import HEADER, INPUT, MODEL, OUTPUT, decode, encode, tensor


def _weights(path: Path) -> str:
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != FILES["resnet18.pth"][1]:
        raise ValueError("Expected the official ResNet18 checkpoint")
    return digest


def _load(path: Path, cpu: bool) -> Any:
    import torch
    from torchvision.models import resnet18

    torch.set_num_threads(1)
    model = resnet18(weights=None)
    model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
    model.eval().half()
    return model.float() if cpu else model


def export(path: Path, repository: Path, cpu: bool) -> None:
    """Create one version with one instance and no server-side dynamic batching."""
    if (repository / MODEL).exists():
        raise FileExistsError(f"Refusing to overwrite {repository / MODEL}")
    import torch

    digest = _weights(path)
    model = _load(path, cpu)
    destination = repository / MODEL / "1"
    destination.mkdir(parents=True, exist_ok=False)
    sample = torch.zeros((1, 3, 224, 224), dtype=next(model.parameters()).dtype)
    torch.onnx.export(
        model,
        (sample,),
        str(destination / "model.onnx"),
        input_names=[INPUT],
        output_names=[OUTPUT],
        dynamic_axes={INPUT: {0: "batch"}, OUTPUT: {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )
    shutil.copyfile(
        Path(__file__).with_name("queue_triton_model.py"), destination / "model.py"
    )
    dtype = "TYPE_FP32" if cpu else "TYPE_FP16"
    kind = "KIND_CPU" if cpu else "KIND_GPU gpus: [0]"
    config = f'''name: "{MODEL}"
backend: "python"
max_batch_size: 16
input [{{ name: "{INPUT}" data_type: {dtype} dims: [3, 224, 224] }}]
output [{{ name: "{OUTPUT}" data_type: {dtype} dims: [1000] }}]
instance_group [{{ count: 1 kind: {kind} }}]
parameters {{ key: "weights_sha256" value: {{ string_value: "{digest}" }} }}
'''
    (destination.parent / "config.pbtxt").write_text(config, encoding="utf-8")


class ResNet:
    """A single Ray replica implementing the subset of V2 used by this benchmark."""

    def __init__(self, path: str, cpu: bool):
        import torch

        self.digest = _weights(Path(path))
        self.cpu = cpu
        self.device = "cpu" if cpu else torch.cuda.get_device_name(0)
        self.model = _load(Path(path), cpu).to("cpu" if cpu else "cuda:0")

    async def __call__(self, request: Any) -> Any:
        import torch
        from starlette.responses import Response

        if request.method == "GET" and request.url.path == "/v2":
            return {
                "name": "ray_serve",
                "version": import_module("ray").__version__,
                "device": self.device,
                "cpu": self.cpu,
                "weights_sha256": self.digest,
            }
        if request.method != "POST" or request.url.path != f"/v2/models/{MODEL}/infer":
            return Response(status_code=404)
        dtype = "FP32" if self.cpu else "FP16"
        try:
            data = await request.body()
            header, raw = decode(data, int(request.headers[HEADER]))
            [spec] = header["inputs"]
            n = spec["shape"][0]
            if (
                not isinstance(n, int)
                or not 1 <= n <= 16
                or spec
                != tensor(
                    INPUT,
                    [n, 3, 224, 224],
                    dtype,
                    n * 3 * 224 * 224 * (4 if self.cpu else 2),
                )
                or len(raw) != spec["parameters"]["binary_data_size"]
            ):
                raise ValueError
            request_id = header["id"]
        except (ValueError, KeyError, TypeError, IndexError):
            return Response(status_code=400)
        with torch.inference_mode():
            target = next(self.model.parameters())
            batch = torch.frombuffer(bytearray(raw), dtype=target.dtype).view(
                n, 3, 224, 224
            )
            output = self.model(batch.to(target.device)).cpu().numpy().tobytes()
        payload, headers = encode(
            {
                "id": request_id,
                "model_name": MODEL,
                "outputs": [tensor(OUTPUT, [n, 1000], dtype, len(output))],
            },
            output,
        )
        return Response(payload, headers=headers)


def serve_ray(path: Path, cpu: bool, port: int, duration: int) -> None:
    """Run a new local cluster with a single replica, then stop only that cluster."""
    os.environ["RAY_USAGE_STATS_ENABLED"] = "0"
    os.environ["RAY_AUTH_TOKEN"] = secrets.token_urlsafe(32)
    ray = import_module("ray")
    serve = import_module("ray.serve")
    if ray.is_initialized():
        raise RuntimeError("Run this command outside an existing Ray cluster")
    ray.init(
        address="local",
        _node_ip_address="127.0.0.1",
        num_cpus=2,
        num_gpus=0 if cpu else 1,
        include_dashboard=False,
        object_store_memory=128 * 1024**2,
        _temp_dir=os.environ.get("RAY_TMPDIR"),
    )
    try:
        serve.start(http_options={"host": "127.0.0.1", "port": port})
        deployment = serve.deployment(
            num_replicas=1,
            max_ongoing_requests=1,
            ray_actor_options={"num_cpus": 1, "num_gpus": 0 if cpu else 1},
        )(ResNet)
        serve.run(deployment.bind(str(path), cpu))
        print(f"Ray Serve ready on http://127.0.0.1:{port}", flush=True)
        time.sleep(duration)
    finally:
        try:
            serve.shutdown()
        finally:
            ray.shutdown()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=Path(".bench-cache"))
    parser.add_argument("--cpu", action="store_true")
    commands = parser.add_subparsers(dest="engine", required=True)
    commands.add_parser("triton").add_argument("--repository", type=Path, required=True)
    service = commands.add_parser("ray")
    service.add_argument("--port", type=int, default=8000)
    service.add_argument(
        "--duration", type=int, default=300, help="Serving time in seconds"
    )
    args = parser.parse_args()
    path = args.weights.resolve() / "resnet18.pth"
    if args.engine == "triton":
        export(path, args.repository, args.cpu)
    else:
        if not 1 <= args.port <= 65535 or args.duration <= 0:
            parser.error("Provide a valid port and a positive duration")
        _weights(path)
        serve_ray(path, args.cpu, args.port, args.duration)


if __name__ == "__main__":
    main()
