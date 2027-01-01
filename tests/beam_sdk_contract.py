"""Exercise the actual isolated Beam SDK with all network boundaries replaced."""

import json
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch


def main():
    root = Path(__file__).resolve().parents[1]
    request = runpy.run_path(str(root / "gpu_utilizer/beam/_sdk.py"))["request"]
    spec = json.load(sys.stdin)
    with patch("socket.socket.connect", side_effect=AssertionError("network")):
        from importlib import import_module

        beam = import_module("beam")
        base = import_module("beta9.abstractions.base")
        base.set_channel(Mock())
        stub = Mock()
        stub.create_pod.return_value = SimpleNamespace(
            ok=True, container_id="pod-1", task_id="task-1", app_id="app", error_msg=""
        )
        with (
            patch.object(
                beam.Pod, "prepare_runtime", autospec=True, return_value=True
            ) as prepare,
            patch.object(beam.Pod, "stub", stub),
            patch.object(
                beam.Pod,
                "print_invocation_snippet",
                return_value=SimpleNamespace(url=""),
            ),
        ):
            assert request("start", spec) == {
                "container_id": "pod-1",
                "task_id": "task-1",
            }
            pod = prepare.call_args.args[0]
            assert prepare.call_args.kwargs["ignore_patterns"] == ["*"]
            assert pod.parse_gpu(pod.gpu) == spec["gpu"]
            assert pod.image.base_image == spec["image"]
            assert pod.authorized and not pod.ports and pod.gpu_count == 1
            assert pod.entrypoint == spec["entrypoint"]
            assert [secret.name for secret in pod.secrets] == ["REDIS_URL"]
            stub.create_pod.assert_called_once()

        with patch("beta9.abstractions.pod.GatewayServiceStub") as gateway:
            api = gateway.return_value
            api.list_tasks.return_value = SimpleNamespace(
                ok=True, tasks=[SimpleNamespace(status="running")]
            )
            assert request("status", {"task_id": "task-1"})["status"] == "RUNNING"
            api.stop_container.return_value = SimpleNamespace(ok=True)
            assert request("stop", {"container_id": "pod-1"})["termination_requested"]
            assert api.stop_container.call_args.args[0].container_id == "pod-1"
    print("Beam SDK contract passed offline")


if __name__ == "__main__":
    main()
