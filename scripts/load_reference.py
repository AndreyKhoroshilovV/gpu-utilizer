"""Batch-one reference paths for the same images, audio and seeded inputs."""

from __future__ import annotations

import argparse
import json
import math
import time
from typing import Any
from urllib.parse import quote

import httpx

from .load_handlers import infer, load_model, prepare


def verify(expected: dict, actual: dict) -> float:
    """Check shape and RMS agreement and return the absolute RMS difference."""
    if expected["model"] != actual["model"] or expected["shape"] != actual["shape"]:
        raise ValueError("Reference output model or shape differs")
    a, b = expected["rms"], actual["rms"]
    if (
        not math.isfinite(a)
        or not math.isfinite(b)
        or not math.isclose(a, b, rel_tol=0.02, abs_tol=0.001)
    ):
        raise ValueError(
            f"Different output RMS for {expected['model']}: {a} versus {b}"
        )
    return float(abs(a - b))


def triton(
    client: httpx.Client, args: argparse.Namespace, name: str, tensor: Any
) -> dict:
    """Triton HTTP V2 binary tensors, one FP16 input and one FP16/FP32 output."""
    import numpy as np

    raw = tensor.numpy().tobytes()
    request = {
        "inputs": [
            {
                "name": args.triton_input,
                "shape": list(tensor.shape),
                "datatype": "FP16",
                "parameters": {"binary_data_size": len(raw)},
            }
        ],
        "outputs": [{"name": args.triton_output, "parameters": {"binary_data": True}}],
    }
    descriptor = json.dumps(request).encode()
    model = quote(args.triton_model or name, safe="")
    reply = client.post(
        f"/v2/models/{model}/infer",
        content=descriptor + raw,
        headers={
            "Content-Type": "application/octet-stream",
            "Inference-Header-Content-Length": str(len(descriptor)),
        },
    )
    reply.raise_for_status()
    size = int(reply.headers["Inference-Header-Content-Length"])
    output = json.loads(reply.content[:size])["outputs"][0]
    if output["name"] != args.triton_output or output["shape"][0] != 1:
        raise ValueError("Unexpected Triton output name or batch width")
    dtype = {"FP16": "<f2", "FP32": "<f4"}[output["datatype"]]
    data = np.frombuffer(reply.content[size:], dtype=dtype)
    if data.size != math.prod(output["shape"]):
        raise ValueError("Invalid Triton binary output shape")
    return {
        "model": name,
        "shape": output["shape"][1:],
        "rms": float(np.sqrt(np.square(data.astype("float32")).mean())),
    }


def reference(
    args: argparse.Namespace, samples: list[tuple[str, Any, dict]], remote: bool = False
) -> dict:
    """Time one full client-side pass, excluding imports and model warmup."""
    nets = (
        {} if remote else {name: load_model(name, args.gpu) for name in set(args.model)}
    )
    client = (
        httpx.Client(base_url=args.triton_url, timeout=args.timeout, trust_env=False)
        if remote
        else None
    )
    try:

        def run(name: str, data: Any) -> dict:
            x = prepare(name, data).unsqueeze(0)
            if client:
                return triton(client, args, name, x)
            row: dict = infer(name, nets[name], x.to(f"cuda:{args.gpu}"))[0]
            return row

        seen: set[str] = set()
        for name, data, expected in samples:
            if name not in seen:
                verify(expected, run(name, data))
                seen.add(name)
        start = time.perf_counter()
        errors = [verify(expected, run(name, data)) for name, data, expected in samples]
        elapsed = time.perf_counter() - start
        return {
            "batch_size": 1,
            "jobs": len(samples),
            "seconds": round(elapsed, 4),
            "jobs_per_s": round(len(samples) / elapsed, 2),
            "max_abs_rms_diff": max(errors),
        }
    finally:
        if client:
            client.close()
