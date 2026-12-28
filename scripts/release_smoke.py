"""Verify an installed wheel with a generated project and a dedicated test Redis."""

import argparse
import asyncio
import os
import secrets
import shutil
import socket
import subprocess
import sys
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from uuid import uuid4

import httpx
import uvicorn

import gpu_utilizer
from gpu_utilizer.api.server import create_app
from gpu_utilizer.config.settings import Settings


def _client(project: Path, url: str, native: bool, key: str) -> str:
    args = ["client.py"]
    if native:
        # Expose only the generated project to the isolated interpreter.
        args = [
            "-I",
            "-c",
            "import os, sys; sys.path.insert(0, os.getcwd()); "
            "import native_probe; native_probe.client()",
        ]
    env = os.environ.copy()
    for name in (
        "ADMIN_API_KEY",
        "GPU_UTILIZER_TEST_REDIS_URL",
        "REDIS_URL",
        "PYTHONPATH",
    ):
        env.pop(name, None)
    env.update(
        GPU_UTIL_URL=url,
        API_KEY=key,
        ALLOW_UNAUTHENTICATED="false",
        no_proxy="127.0.0.1",
        no_grpc_proxy="127.0.0.1",
    )
    result = subprocess.run(
        [sys.executable, *args],
        cwd=project,
        env=env,
        check=True,
        stdout=subprocess.PIPE,
        text=True,
        timeout=75 if native else 45,
    )
    squares, _, evidence = result.stdout.strip().partition("\n")
    assert squares == "[1, 4, 9, 16]" and (native or not evidence)
    return evidence


async def _expect_unauthorized(
    client: httpx.AsyncClient, headers: dict[str, str] | None = None
) -> None:
    job = {
        "task": {"model": "numbers.square", "handler": "numbers.square"},
        "input_data": 3,
    }
    response = await client.post("/jobs", json=job, headers=headers)
    if response.status_code != 401:
        raise RuntimeError(
            f"Expected POST /jobs to reject credentials, got {response.status_code}"
        )


async def _check_api(
    project: Path, url: str, grpc_port: int, native: bool, admin_key: str
) -> None:
    admin = {"Authorization": f"Bearer {admin_key}"}
    async with httpx.AsyncClient(base_url=url, trust_env=False) as client:
        (await client.get("/health")).raise_for_status()
        await _expect_unauthorized(client)
        issued = await client.post(
            "/admin/keys",
            headers=admin,
            json={
                "name": "wheel-smoke",
                "scopes": ["jobs:submit", "jobs:read"],
                "ttl_seconds": 600,
            },
        )
        grant = issued.raise_for_status().json()
        user = {"Authorization": f"Bearer {grant['key']}"}
        try:
            for path in (
                "/",
                "/static/js/ru.js",
                "/static/js/i18n.js",
                "/static/js/app.js",
                "/docs",
                "/openapi.json",
            ):
                (await client.get(path, headers=user)).raise_for_status()
            if (await client.get("/admin/keys", headers=user)).status_code != 403:
                raise RuntimeError("Client key must be denied access to key management")
            for endpoint in (f"grpc://127.0.0.1:{grpc_port}", url):
                evidence = await asyncio.to_thread(
                    _client, project, endpoint, native, grant["key"]
                )
                if native:
                    import_module("native_probe").verify(endpoint, evidence)
        finally:
            (
                await client.delete(f"/admin/keys/{grant['id']}", headers=admin)
            ).raise_for_status()
        await _expect_unauthorized(client, user)


async def _exercise(project: Path, redis_url: str, native: bool) -> None:
    # BaseSettings accepts _env_file at runtime in addition to the model fields.
    source: dict[str, Any] = {"_env_file": project / ".env"}
    admin_key = secrets.token_urlsafe(32)
    settings = Settings(
        **source,
        # Override the starter's local-development flag for this server only.
        allow_unauthenticated=False,
        admin_api_key=admin_key,
        api_key=None,
        namespace=f"smoke:{uuid4().hex}",
        redis_url=redis_url,
        grpc_host="127.0.0.1",
        grpc_port=0,
        artifact_root=str(project / "artifacts"),
    )
    assert settings.handler_modules == ["tasks"]
    if native:
        settings.handler_modules.append("native_probe")
    app = create_app(settings)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        url = f"http://127.0.0.1:{sock.getsockname()[1]}"
        server = uvicorn.Server(
            uvicorn.Config(app, log_level="warning", access_log=False)
        )
        serving = asyncio.create_task(server.serve(sockets=[sock]))
        try:
            async with asyncio.timeout(60):
                while not server.started:
                    if serving.done():
                        await serving
                        raise RuntimeError("The installed server failed to start")
                    await asyncio.sleep(0.05)
            await _check_api(
                project, url, app.state.server.grpc_port, native, admin_key
            )
        finally:
            server.should_exit = True
            await asyncio.wait_for(serving, timeout=45)


def main() -> None:
    """Run with the clean environment's python -I outside the checkout."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--native",
        action="store_true",
        help="Verify compiled modules and GPU_UTILIZER_CINDERX=off or required "
        "in the service, client and spawned worker.",
    )
    args = parser.parse_args()
    redis_url = os.environ["GPU_UTILIZER_TEST_REDIS_URL"]
    package = Path(gpu_utilizer.__file__).resolve().parent
    assert package.is_relative_to(Path(sys.prefix).resolve()), package
    assert (package / "py.typed").is_file()
    with TemporaryDirectory() as tmp:
        project = Path(tmp)
        subprocess.run(
            [sys.executable, "-I", "-m", "gpu_utilizer.cli", "init"],
            cwd=project,
            check=True,
            stdout=subprocess.DEVNULL,
            timeout=30,
        )
        shutil.copyfile(project / ".env.example", project / ".env")
        if args.native:
            shutil.copyfile(
                Path(__file__).with_name("native_probe.py"), project / "native_probe.py"
            )
        # Mirror the import path of python -m gpu_utilizer.cli in this project.
        sys.path.insert(0, str(project))
        try:
            asyncio.run(_exercise(project, redis_url, args.native))
        finally:
            sys.path.remove(str(project))
    print("Installed wheel passed the dashboard, gRPC, HTTP and key revocation checks.")


if __name__ == "__main__":
    main()
