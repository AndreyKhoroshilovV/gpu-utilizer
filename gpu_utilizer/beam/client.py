"""Build a public Pod specification and invoke the isolated Beam SDK."""

import json
import os
import re
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

from .. import __version__
from ..models.task import QueueName

_IMAGE = f"ghcr.io/andreykhoroshilovv/gpu-utilizer:{__version__}-pytorch"
_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,255}")


class BeamPod(BaseModel):
    """One GPU and one Redis consumer. Plan generation is entirely offline."""

    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)
    name: str = Field(default="gpu-utilizer", pattern=r"^[a-z0-9][a-z0-9-]{0,62}$")
    gpu: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9-]{0,31}$")
    queues: tuple[QueueName, ...] = Field(min_length=1)
    image: str = Field(
        default=_IMAGE,
        pattern=r"^[a-z0-9][a-z0-9._/-]*(:[A-Za-z0-9_.-]+|@sha256:[0-9a-f]{64})$",
    )
    cpu: int = Field(default=4, ge=1, le=64)
    memory_mib: int = Field(default=16384, ge=512)
    duration: int = Field(default=3600, ge=60, le=86400)
    namespace: str = Field(default="gpu_utilizer:v2", pattern=r"^[a-zA-Z0-9_.:-]+$")
    handler_modules: tuple[str, ...] = ()

    @field_validator("gpu")
    @classmethod
    def nvidia(cls, value: str) -> str:
        # Only NVIDIA device types supported by the pinned SDK and our NVML agent.
        if value not in {
            "T4",
            "L4",
            "L40",
            "L40S",
            "A10",
            "A10G",
            "A100",
            "A100-40",
            "A100-80",
            "A16",
            "A30",
            "A40",
            "H100",
            "H200",
            "GH200",
            "B200",
            "B300",
            "A4000",
            "A5000",
            "A6000",
            "RTX4000Ada",
            "RTX4090",
            "RTX5090",
            "RTX6000",
            "RTX6000Ada",
            "RTXPro6000",
            "V100",
            "V100-32",
        }:
            raise ValueError("Select an explicit NVIDIA GPU type, e.g. L4 or H100")
        return value

    @field_validator("queues")
    @classmethod
    def literal_queues(cls, values: tuple[str, ...]) -> tuple[str, ...]:
        if any("${{" in value for value in values):
            raise ValueError("Beam queue names cannot contain template expressions")
        return values

    @field_validator("handler_modules")
    @classmethod
    def modules(cls, values: tuple[str, ...]) -> tuple[str, ...]:
        if any(not all(part.isidentifier() for part in v.split(".")) for v in values):
            raise ValueError("Provide importable Python module names")
        return values

    def plan(self) -> dict[str, Any]:
        """Only secret references cross this boundary. No local source is synced."""
        return {
            "name": self.name,
            "app": self.name,
            "image": self.image,
            "gpu": self.gpu,
            "gpu_count": 1,
            "cpu": self.cpu,
            "memory": self.memory_mib,
            "ports": [],
            "authorized": True,
            "secrets": ["REDIS_URL"],
            "env": {
                "QUEUES": json.dumps(self.queues),
                "HANDLER_MODULES": json.dumps(self.handler_modules),
                "NAMESPACE": self.namespace,
                "CPU_BUDGET": str(self.cpu),
                "MAX_WORKERS": str(min(4, self.cpu)),
                "WORKER_CPU_THREADS": str(max(1, self.cpu // min(4, self.cpu))),
            },
            # Beam's idle timeout and the agent's wall clock are independent.
            "keep_warm_seconds": self.duration + 60,
            "entrypoint": [
                "gpu-util",
                "beam",
                "agent",
                "--duration",
                str(self.duration),
            ],
        }


class BeamClient:
    """The Beam SDK and GPU Utilizer require different protobuf major versions."""

    def start(self, pod: BeamPod, *, apply: bool = False) -> dict:
        if apply is not True:
            return pod.plan()
        return self._call("start", pod.plan())

    def status(self, task_id: str) -> dict:
        if not _ID.fullmatch(task_id):
            raise ValueError("Invalid Beam task ID")
        return self._call("status", {"task_id": task_id})

    def stop(self, container_id: str, *, confirm: bool = False) -> dict:
        if confirm is not True or not _ID.fullmatch(container_id):
            raise ValueError(
                "Provide an exact Beam container ID and confirm termination"
            )
        return self._call("stop", {"container_id": container_id})

    def _call(self, action: str, payload: dict) -> dict:
        uv = shutil.which("uv")
        if not uv:
            raise RuntimeError("Install uv to run the isolated Beam SDK")
        if not os.getenv("BEAM_TOKEN"):
            raise RuntimeError("Set BEAM_TOKEN for the selected Beam workspace")
        bridge = Path(__file__).with_name("_sdk.py").resolve()
        cmd = [
            uv,
            "run",
            "--isolated",
            "--no-project",
            "--no-config",
            "--python",
            "3.11",
            "--with",
            "beam-client==0.2.246",
            "--with",
            "beta9==0.1.304",
            "python",
            "-I",
            "-X",
            "utf8",
            str(bridge),
            action,
        ]
        # The SDK normally syncs the working directory. Never run it in a checkout.
        with TemporaryDirectory(prefix="gpu-beam-") as directory:
            env = {
                k: v
                for k, v in os.environ.items()
                if k.upper()
                in {
                    "BEAM_TOKEN",
                    "PATH",
                    "HOME",
                    "USERPROFILE",
                    "SYSTEMROOT",
                    "APPDATA",
                    "LOCALAPPDATA",
                    "TEMP",
                    "TMP",
                    "TMPDIR",
                    "SSL_CERT_FILE",
                    "LANG",
                }
            }
            env["CONFIG_PATH"] = str(Path(directory) / "context.ini")
            try:
                result = subprocess.run(
                    cmd,
                    cwd=directory,
                    env=env,
                    input=json.dumps(payload),
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    capture_output=True,
                    timeout=600 if action == "start" else 60,
                    check=True,
                )
                response = json.loads(result.stdout)
                if not isinstance(response, dict):
                    raise ValueError("Incomplete Beam response")
                if action == "status":
                    if response.get("task_id") != payload[
                        "task_id"
                    ] or not response.get("status"):
                        raise ValueError("Mismatched Beam task")
                elif action == "stop":
                    if (
                        response.get("container_id") != payload["container_id"]
                        or response.get("termination_requested") is not True
                    ):
                        raise ValueError("Unconfirmed Beam termination")
                elif not isinstance(
                    response.get("container_id"), str
                ) or not _ID.fullmatch(response["container_id"]):
                    raise ValueError("Missing Beam container ID")
                return response
            except (subprocess.SubprocessError, OSError, ValueError):
                # The SDK may log credentials or lose a reply after creating a Pod.
                raise RuntimeError(
                    f"Beam {action} failed or returned an uncertain result. "
                    "Check the Beam dashboard before retrying."
                ) from None
