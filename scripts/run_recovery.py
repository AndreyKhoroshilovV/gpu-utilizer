"""Run both AOF modes in isolated local Docker containers. The default is a 120 s smoke."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import subprocess
import sys
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def output(*args):
    return subprocess.check_output(args, cwd=ROOT, text=True).strip()


def start(root, mode, run, resume, stop_after):
    volume = f"gpu-utilizer-{run['id']}-{mode}"
    command = [
        "docker",
        "run",
        "--pull=never",
        "--rm",
        "--init",
        "--network=none",
        "--stop-timeout=150",
        "--name",
        volume,
        "--mount",
        f"type=volume,source={volume},target=/witness",
        *(["--gpus=device=0"] if run["cuda"] else []),
        run["image"],
        "--output",
        "/witness/run",
        "--revision",
        run["commit"],
        "--seconds",
        str(run["seconds"]),
        "--mode",
        mode,
    ]
    if run["cuda"]:
        command.append("--cuda")
    # A serial GPU comparison can be interrupted before its second container
    # has even been launched. Never resume an unstarted, empty volume.
    started = root / (mode + ".started")
    if resume and started.exists():
        command.append("--resume")
    if stop_after:
        command.extend(["--stop-after", str(stop_after)])
    print(mode, "volume", volume, flush=True)
    with subprocess.Popen(
        command, stdout=subprocess.PIPE, text=True, encoding="utf-8"
    ) as child:
        started.touch()
        assert child.stdout
        report = None
        for line in child.stdout:
            if line.startswith("{"):
                report = json.loads(line)
            else:
                print(mode, line.rstrip(), flush=True)
        if child.wait() or not report:
            print(mode, "FAIL", flush=True)
            return False
    (root / f"{mode}.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(mode, report["status"], report["terminal"], "results", flush=True)
    return report["status"] in ("PASS", "PAUSED")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hours", type=int, choices=range(1, 25))
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--cuda",
        action="store_true",
        help="Exercise GPU 0 with CuPy, one AOF mode at a time (twice the duration)",
    )
    parser.add_argument("--stop-after", type=int, metavar="SECONDS")
    parser.add_argument(
        "--name", help="Local directory name under .bench-cache/recovery"
    )
    args = parser.parse_args()
    name = args.name or (
        ("night" if args.hours else "smoke") + ("-cuda" if args.cuda else "")
    )
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", name):
        parser.error("Use a simple run name")
    seconds = 3600 * args.hours if args.hours else 120
    if args.stop_after is not None and not 0 < args.stop_after < seconds:
        parser.error("Invalid stop-after")
    host = os.environ.get("DOCKER_HOST")
    if not host or os.environ.get("DOCKER_CONTEXT"):
        host = output(
            "docker", "context", "inspect", "--format", "{{.Endpoints.docker.Host}}"
        )
    if (
        not host.startswith(("npipe://", "unix://"))
        or output("docker", "info", "--format", "{{.OSType}}") != "linux"
    ):
        parser.error("Use a local Linux Docker engine")
    root = ROOT / ".bench-cache" / "recovery" / name
    manifest = root / "run.json"
    if args.resume:
        run = json.loads(manifest.read_text())
        if (
            run["seconds"] != seconds
            or run["cuda"] != args.cuda
            or not re.fullmatch("[0-9a-f]{32}", run["id"])
            or not re.fullmatch("sha256:[0-9a-f]{64}", run["image"])
        ):
            parser.error("Use the original device, run length and manifest")
    else:
        if root.exists():
            parser.error("Use --resume or supply a fresh --name")
        run = {
            "id": uuid.uuid4().hex,
            "commit": output("git", "rev-parse", "HEAD"),
            "seconds": seconds,
            "cuda": args.cuda,
        }
        root.mkdir(parents=True)
        image = root / "image"
        subprocess.run(
            [
                "docker",
                "build",
                "--build-arg",
                f"WITH_CUDA={int(args.cuda)}",
                "--iidfile",
                str(image),
                "-f",
                "Dockerfile.recovery",
                ".",
            ],
            cwd=ROOT,
            check=True,
        )
        run["image"] = image.read_text().strip()
        manifest.write_text(json.dumps(run, indent=2) + "\n")
    print("Run", root.relative_to(ROOT), "active seconds per mode", seconds, flush=True)
    with concurrent.futures.ThreadPoolExecutor(1 if args.cuda else 2) as pool:
        results = [
            pool.submit(start, root, m, run, args.resume, args.stop_after)
            for m in ("everysec", "always")
        ]
        return int(not all(item.result() for item in results))


if __name__ == "__main__":
    sys.exit(main())
