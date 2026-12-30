"""First-run commands that work from an installed wheel."""

from __future__ import annotations

import asyncio
import socket
import webbrowser
from contextlib import suppress
from itertools import count
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import click
import uvicorn
from redis.asyncio import Redis
from redis.exceptions import RedisError

from .config.settings import Settings, get_settings
from .core.queue_manager import QueueManager
from .models.task import GPUTask

_HOST = "127.0.0.1"
_STARTER = {
    "tasks.py": '''"""Replace this CPU example with your inference code."""

from gpu_utilizer import gpu_task


@gpu_task("numbers.square", max_batch_size=16, max_batch_wait_ms=5, memory_mb=0)
def square(ctx, values):
    """Return one result per input in the same order."""
    return [value * value for value in values]
''',
    "client.py": '''"""Submit an ordered group to the local gRPC server."""

from tasks import square

if __name__ == "__main__":
    group = square.map([1, 2, 3, 4])
    print(group.get(timeout=30))  # [1, 4, 9, 16]
''',
    ".env.example": """REDIS_URL=redis://127.0.0.1:6379
NAMESPACE=gpu_utilizer:starter:{project_id}
# Local development only. Remove this flag before configuring keys or SSO.
ALLOW_UNAUTHENTICATED=true
HOST=127.0.0.1
GRPC_HOST=127.0.0.1
HANDLER_MODULES='["tasks"]'
MAX_WORKERS=1
""",
    "docker-compose.yml": """services:
  redis:
    image: redis:7-alpine
    ports:
      - "127.0.0.1:6379:6379"
    command: ["redis-server", "--appendonly", "yes"]
    volumes:
      - redis_data:/data
    healthcheck:
      test: ["CMD", "redis-cli", "ping"]
      interval: 2s
      timeout: 2s
      retries: 15
volumes:
  redis_data:
""",
}


@click.command()
@click.argument(
    "directory", type=click.Path(file_okay=False, path_type=Path), default="."
)
def init(directory: Path) -> None:
    """Create a small working project in DIRECTORY (default: current directory)."""
    files = {directory / name: body for name, body in _STARTER.items()}
    files[directory / ".env.example"] = _STARTER[".env.example"].format(
        project_id=uuid4().hex
    )
    for path in files:
        if path.exists() or path.is_symlink():
            raise click.ClickException(
                f"{path} already exists. Choose a new directory."
            )
    try:
        directory.mkdir(parents=True, exist_ok=True)
        for path, body in files.items():
            with path.open("x", encoding="utf-8", newline="\n") as output:
                output.write(body)
    except OSError as exc:
        raise click.ClickException(f"Cannot create starter project: {exc}") from exc

    click.echo(f"Created the example in {directory.resolve()}")
    click.echo(
        "From that directory, copy .env.example to .env "
        "(merge settings if .env exists).\n"
        "Start Redis if needed: docker compose up -d --wait\n"
        "Start the server: python -m gpu_utilizer.cli serve\n"
        "In another terminal, run: python client.py\n"
        "Dashboard: http://127.0.0.1:8000/"
    )


async def _feed(queue: QueueManager) -> None:
    """Submit one wave at a time so pausing or draining won't flood Redis."""
    for start in count(1, 12):
        wave = [
            (
                GPUTask(
                    handler="demo.square",
                    model="cpu-demo",
                    memory_estimate=0,
                    max_batch_size=4,
                    max_retries=0,
                ),
                value,
            )
            for value in range(start, start + 12)
        ]
        ids, error = await queue.submit_batch(wave)
        if error:
            raise click.ClickException(error)
        async for _ in queue.watch_results(ids):
            pass
        await asyncio.sleep(1)


async def _dashboard(
    server: uvicorn.Server, queue: QueueManager, url: str, browser: bool
) -> None:
    try:
        while not server.started:
            await asyncio.sleep(0.05)
        click.echo(f"CPU demo running at {url} (Ctrl+C to stop)")
        if browser:
            with suppress(webbrowser.Error, OSError):
                await asyncio.to_thread(webbrowser.open, url)
        await _feed(queue)
    finally:
        server.should_exit = True


async def _cleanup(redis_url: str, namespace: str) -> None:
    """Remove only keys in this invocation's private namespace."""
    try:
        async with asyncio.timeout(3), Redis.from_url(redis_url) as redis:
            cursor = 0
            while True:
                cursor, keys = await redis.scan(
                    cursor, match=namespace + ":*", count=256
                )
                if keys:
                    await redis.unlink(*keys)
                if not cursor:
                    break
    except (TimeoutError, RedisError, OSError):
        click.echo(f"Could not remove temporary Redis keys under {namespace}", err=True)


async def _serve_demo(sock: socket.socket, artifacts: str, browser: bool) -> None:
    from .api.server import GPUUtilizerServer, create_app

    cfg = get_settings()
    namespace = f"gpu_utilizer:demo:{uuid4().hex}"
    port = sock.getsockname()[1]
    # Start with defaults so a host's .env cannot activate its handlers,
    # webhooks, model preload settings, or artifact cleanup in the demo.
    # GPUUtilizerServer validates the complete mapping before startup.
    settings = Settings.model_construct(
        redis_url=cfg.redis_url,
        **{
            name: value
            for name, value in cfg.model_dump().items()
            if name in {"api_key", "admin_api_key", "allow_unauthenticated"}
            or name.startswith(("oidc_", "teleport_", "auth_"))
        },
        namespace=namespace,
        host=_HOST,
        port=port,
        grpc_enabled=False,
        max_workers=1,
        min_workers=1,
        auto_scaling=False,
        handler_modules=["gpu_utilizer.demo_tasks"],
        optimization_file=None,
        artifact_root=artifacts,
        result_ttl=300,
        shutdown_grace=3,
    )
    service = GPUUtilizerServer(settings=settings)
    app = create_app(server_instance=service)
    # Own the service lifespan here so startup failures reach Click and we
    # can stop feeding jobs before tearing down the pool and Redis listener.
    server = uvicorn.Server(
        uvicorn.Config(app, lifespan="off", access_log=False, log_config=None)
    )
    try:
        async with asyncio.timeout(3), Redis.from_url(cfg.redis_url) as redis:
            await redis.ping()
    except (TimeoutError, RedisError, OSError, ValueError):
        raise click.ClickException(
            "Cannot reach Redis. Start Redis 7+ and check REDIS_URL."
        ) from None
    try:
        async with asyncio.timeout(30):
            await service.startup()
        assert service.queue_manager is not None
        producer = asyncio.create_task(
            _dashboard(
                server, service.queue_manager, f"http://{_HOST}:{port}/", browser
            )
        )
        try:
            await server.serve(sockets=[sock])
        finally:
            producer.cancel()
            with suppress(asyncio.CancelledError):
                await producer
    except (TimeoutError, RedisError) as exc:
        raise click.ClickException(
            "Demo unavailable. Check Redis, Lua support and worker startup."
        ) from exc
    finally:
        try:
            await service.shutdown()
        finally:
            await _cleanup(cfg.redis_url, namespace)


@click.command()
@click.option("--port", type=click.IntRange(1, 65535), default=8000, show_default=True)
@click.option(
    "--gpu",
    is_flag=True,
    help="Run a synthetic CUDA classifier and a read-only live dashboard in private Redis.",
)
@click.option(
    "--gpu-id",
    type=click.IntRange(0),
    default=0,
    help="Visible CUDA ordinal for --gpu.",
)
@click.option(
    "--waves", type=click.IntRange(1), help="Stop after this many GPU submission waves."
)
@click.option(
    "--no-browser", is_flag=True, help="Print the dashboard URL without opening it."
)
def demo(
    port: int, no_browser: bool, gpu: bool, gpu_id: int, waves: int | None
) -> None:
    """Run CPU batches on REDIS_URL or a self-contained --gpu demo."""
    if not gpu and (gpu_id or waves is not None):
        raise click.UsageError("--gpu-id and --waves require --gpu")
    with socket.socket() as sock, TemporaryDirectory(prefix="gpu-demo-") as directory:
        try:
            sock.bind((_HOST, port))
        except OSError as exc:
            raise click.ClickException(
                f"Cannot bind {_HOST}:{port}. Choose another --port."
            ) from exc
        if gpu:
            from .gpu_demo import serve_gpu

            try:
                asyncio.run(serve_gpu(sock, gpu_id, not no_browser, waves))
            except TimeoutError as exc:
                raise click.ClickException(
                    "GPU demo timed out during warmup or inference"
                ) from exc
        else:
            asyncio.run(_serve_demo(sock, directory, not no_browser))
