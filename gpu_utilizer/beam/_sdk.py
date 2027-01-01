"""Standalone SDK bridge. Only the standard library and beam-client are available."""

import json
import sys
from contextlib import redirect_stdout
from importlib import import_module


def request(action: str, data: dict) -> dict:
    beam = import_module("beam")
    if action == "start":
        image = beam.Image(base_image=data["image"])
        pod = beam.Pod(**{**data, "image": image})
        instance = pod.create()
        if not instance.ok or not instance.container_id:
            raise RuntimeError("Beam did not acknowledge a Pod")
        return {"container_id": instance.container_id, "task_id": instance.task_id}
    if action == "status":
        instance = beam.PodInstance(container_id="", url="", task_id=data["task_id"])
        return {"task_id": instance.task_id, "status": instance.status().value}
    if action == "stop":
        instance = beam.PodInstance(container_id=data["container_id"], url="")
        if not instance.terminate():
            raise RuntimeError("Beam did not acknowledge termination")
        return {"container_id": instance.container_id, "termination_requested": True}
    raise ValueError("Unknown Beam action")


if __name__ == "__main__":
    with redirect_stdout(sys.stderr):
        reply = request(sys.argv[1], json.load(sys.stdin))
    print(json.dumps(reply))
