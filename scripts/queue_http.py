"""Binary HTTP clients for the ResNet18 comparison. No server dependencies."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import httpx

HEADER = "Inference-Header-Content-Length"
MODEL = "resnet18"
INPUT = "INPUT"
OUTPUT = "OUTPUT"
ENGINES = ("triton", "ray_serve")


def endpoint(value: str) -> str:
    """Keep credentials, query strings and path overrides out of requests."""
    url = urlsplit(value)
    if (
        url.scheme not in ("http", "https")
        or not url.hostname
        or url.username is not None
        or url.path not in ("", "/")
        or url.query
        or url.fragment
        or url.port == 0
    ):
        raise ValueError("Expected a serving origin with no credentials or path")
    return value.rstrip("/")


def encode(body: dict, data: bytes) -> tuple[bytes, dict[str, str]]:
    """Frame one tensor using the V2 binary data extension."""
    header = json.dumps(body, separators=(",", ":")).encode()
    return header + data, {
        HEADER: str(len(header)),
        "Content-Type": "application/octet-stream",
    }


def decode(data: bytes, length: int) -> tuple[dict, bytes]:
    if not 0 < length < len(data) or length > 65536:
        raise ValueError("Invalid inference header length")
    header = json.loads(data[:length])
    if not isinstance(header, dict):
        raise ValueError("Invalid inference header")
    return header, data[length:]


def tensor(name: str, shape: list[int], dtype: str, size: int) -> dict:
    return dict(
        name=name, shape=shape, datatype=dtype, parameters={"binary_data_size": size}
    )


def validated_output(
    response: httpx.Response, request_id: str, size: int
) -> tuple[str, bytes]:
    """Reject stale, truncated, misrouted or incorrectly shaped output."""
    response.raise_for_status()
    header, data = decode(response.content, int(response.headers[HEADER]))
    if header.get("id") != request_id or header.get("model_name") != MODEL:
        raise ValueError("Mismatched inference response ID or model")
    [output] = header["outputs"]
    dtype = output["datatype"]
    if (
        dtype not in ("FP16", "FP32")
        or output["name"] != OUTPUT
        or output["shape"] != [size, 1000]
        or output["parameters"]["binary_data_size"] != len(data)
        or len(data) != size * 1000 * (2 if dtype == "FP16" else 4)
    ):
        raise ValueError("Unexpected ResNet18 output tensor")
    return dtype, data


class ServingClient:
    """Send one request at a time over a persistent connection, including decode."""

    def __init__(self, client: httpx.Client, root: Path, cpu: bool):
        self.client = client
        self.root = root
        self.cpu = cpu
        self.count = 0

    def describe(self, engine: str, digest: str) -> dict:
        meta = self.client.get("/v2").raise_for_status().json()
        name = "triton" if engine == "triton" else "ray_serve"
        if meta["name"] != name or not re.fullmatch(
            r"[a-zA-Z0-9.+_-]{1,48}", meta["version"]
        ):
            raise ValueError("Unexpected inference server")
        info = {"name": name, "version": meta["version"]}
        if name == "ray_serve":
            if meta["weights_sha256"] != digest or meta["cpu"] != self.cpu:
                raise ValueError(
                    "Ray Serve weights or device do not match the benchmark"
                )
            if not re.fullmatch(r"[a-zA-Z0-9 .()_-]{1,96}", meta["device"]):
                raise ValueError("Invalid Ray Serve device")
            info["device"] = meta["device"]
        else:
            self.client.get(f"/v2/models/{MODEL}/ready").raise_for_status()
            config = (
                self.client.get(f"/v2/models/{MODEL}/config").raise_for_status().json()
            )
            [instance] = config["instance_group"]
            kind = "KIND_CPU" if self.cpu else "KIND_GPU"
            if (
                instance["kind"] != kind
                or instance["count"] != 1
                or (not self.cpu and len(instance["gpus"]) != 1)
                or config["parameters"]["weights_sha256"]["string_value"] != digest
            ):
                raise ValueError("Triton weights, replica count or device do not match")
            if config["backend"] != "python":
                raise ValueError("Expected the exported Triton Python backend")
            info["device"] = kind
            info["backend"] = "python"
        return info

    async def execute(
        self, groups: list[list[int]], dynamic: bool
    ) -> list[list[dict[str, Any]]]:
        import torch

        from .load_handlers import prepare

        results = []
        for group in groups:
            batch = torch.stack(
                [
                    prepare("resnet18", (self.root / f"{idx}.jpg").read_bytes())
                    for idx in group
                ]
            )
            if self.cpu:
                batch = batch.float()
            raw = batch.numpy().tobytes()
            self.count += 1
            request_id = str(self.count)
            body, headers = encode(
                {
                    "id": request_id,
                    "inputs": [
                        tensor(
                            INPUT,
                            list(batch.shape),
                            "FP32" if self.cpu else "FP16",
                            len(raw),
                        )
                    ],
                    "outputs": [{"name": OUTPUT, "parameters": {"binary_data": True}}],
                },
                raw,
            )
            response = self.client.post(
                f"/v2/models/{MODEL}/infer", content=body, headers=headers
            )
            dtype, data = validated_output(response, request_id, len(group))
            logits = torch.frombuffer(
                bytearray(data),
                dtype=torch.float16 if dtype == "FP16" else torch.float32,
            ).view(len(group), 1000)
            scores, labels = logits.float().softmax(1).max(1)
            results.append(
                [
                    {"id": idx, "label": label, "score": score, "width": len(group)}
                    for idx, label, score in zip(
                        group, labels.tolist(), scores.tolist(), strict=True
                    )
                ]
            )
        return results
