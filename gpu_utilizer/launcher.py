"""Run an explicitly named module locally or with a private gRPC worker."""

from __future__ import annotations

import asyncio
import inspect
import os
import secrets
import signal
import sys
import threading
from collections.abc import Generator
from contextlib import contextmanager, suppress
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory

import click
from pydantic_settings import (
    BaseSettings,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
)

from .config.settings import Settings
from .easy import gpu
from .local_tuning import choose_device, discover_devices


class _PrivateSettings(Settings):
    """Validate the temporary service using only explicit arguments and defaults."""

    model_config = SettingsConfigDict(env_file=None)

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        return (init_settings,)


@contextmanager
def _cleanup(action: str, exit_code: int = 0) -> Generator[None, None, None]:
    """Preserve the original failure and never print credentials in a cleanup error."""
    failed = bool(exit_code) or sys.exception() is not None
    try:
        yield
    except Exception as exc:
        message = f"Could not {action} ({type(exc).__name__})"
        if not failed:
            raise click.ClickException(message) from None
        click.echo(f"Warning: {message}", err=True)


def _target(target: str) -> tuple[str, str]:
    module, separator, entry = target.partition(":")
    if not separator:
        entry = "main"
    parts = module.split(".")
    if not all(name.isidentifier() for name in (*parts, entry)):
        raise click.BadParameter("Expected module or module:function")
    path = Path.cwd().joinpath(*parts)
    if not (path.with_suffix(".py").is_file() or (path / "__init__.py").is_file()):
        raise click.BadParameter(f"Cannot find {module} in the current directory")
    return module, entry


def _invoke(module: str, entry: str) -> None:
    try:
        try:
            target = import_module(module)
        except ModuleNotFoundError as exc:
            raise click.ClickException(
                f"Cannot import {exc.name} for {module}"
            ) from None
        if not target.__file__ or not Path(target.__file__).resolve().is_relative_to(
            Path.cwd()
        ):
            raise click.ClickException(
                f"{module} resolves outside the current directory"
            )
        main = getattr(target, entry, None)
        if not callable(main):
            raise click.ClickException(f"Expected a callable {module}:{entry}")
        try:
            inspect.signature(main).bind()
        except TypeError:
            raise click.ClickException(
                f"{module}:{entry} must be callable without arguments"
            ) from None
        result = main()
        if inspect.iscoroutine(result):
            asyncio.run(result)
    finally:
        gpu.shutdown()


async def _client(target: str, port: int, key: str) -> int:
    from .local_redis import private_env

    env = private_env()
    # gRPC prefers its own exclusion list over the generic no_proxy setting.
    bypass = (
        env.pop("NO_GRPC_PROXY", "")
        or env.get("no_grpc_proxy")
        or env.get("no_proxy")
        or env.get("NO_PROXY", "")
    )
    env["no_grpc_proxy"] = ",".join(filter(None, (bypass, "127.0.0.1")))
    env.update(GPU_UTIL_URL=f"grpc://127.0.0.1:{port}", API_KEY=key)
    # Keep the source checkout importable even when the target lives elsewhere.
    root = str(Path(__file__).resolve().parents[1])
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (root, env.get("PYTHONPATH"))))
    child = await asyncio.create_subprocess_exec(
        sys.executable, "-B", "-m", "gpu_utilizer.launcher", target, env=env
    )
    try:
        return await child.wait()
    finally:
        if child.returncode is None:
            with _cleanup("stop the private client"):
                with suppress(ProcessLookupError):
                    child.kill()
                await child.wait()


async def _private_server(module: str, target: str) -> int:
    from .api.access_keys import KeyRequest
    from .api.permissions import READ, SUBMIT, UPLOAD
    from .api.server import GPUUtilizerServer
    from .local_redis import temporary_redis

    device = choose_device(discover_devices(refresh=True), load={})
    if device is None:
        raise click.ClickException("No local execution device available")
    mask = device.uuid or "-1"
    mig = mask if mask.startswith("MIG-") else None
    async with temporary_redis() as url:
        with TemporaryDirectory(prefix="gpu-util-artifacts-") as directory:
            # Start from package defaults, independent of production .env files.
            settings = _PrivateSettings(
                host="127.0.0.1",
                grpc_host="127.0.0.1",
                grpc_port=0,
                admin_api_key=secrets.token_urlsafe(32),
                redis_url=url,
                namespace="local:" + secrets.token_hex(12),
                artifact_root=directory,
                handler_modules=[module],
                gpu_ids=[0 if mig else device.physical_id or 0],
                mig_uuid=mig,
                min_workers=1,
                max_workers=1,
                auto_scaling=False,
                shutdown_grace=5,
            )
            server = GPUUtilizerServer(settings=settings)
            await server.startup(local_device=mask)
            code = 0
            try:
                if not server.grpc_port:
                    raise click.ClickException("Private gRPC server did not start")
                keys = server.auth.keys
                grant = await keys.issue(
                    KeyRequest(
                        name="local-run",
                        scopes=[SUBMIT, READ, UPLOAD],
                        ttl_seconds=3600,
                    ),
                    "local-run",
                )
                try:
                    code = await _client(target, server.grpc_port, grant["key"])
                    return code
                finally:
                    with _cleanup("revoke the temporary key", code):
                        await keys.revoke(grant["id"])
            finally:
                with _cleanup("stop the private server", code):
                    await server.shutdown()


@contextmanager
def _terminate_server() -> Generator[None, None, None]:
    # asyncio.run handles Ctrl+C. Also unwind the same cleanup on SIGTERM.
    if threading.current_thread() is not threading.main_thread():
        yield
        return
    task = asyncio.current_task()
    assert task is not None
    loop = asyncio.get_running_loop()
    previous = signal.signal(
        signal.SIGTERM, lambda *_: loop.call_soon_threadsafe(task.cancel)
    )
    try:
        yield
    finally:
        signal.signal(signal.SIGTERM, previous)


async def _serve(module: str, target: str) -> int:
    with _terminate_server():
        return await _private_server(module, target)


@click.command()
@click.argument("target", metavar="MODULE[:FUNCTION]")
@click.option(
    "--server", is_flag=True, help="Start a temporary local Redis and gRPC worker."
)
def run(target: str, server: bool) -> None:
    """Run main() or another function in a trusted module under the current directory."""
    if server and "GPU_UTIL_URL" in os.environ:
        raise click.UsageError("Unset GPU_UTIL_URL before using --server")
    module, entry = _target(target)
    # Spawned workers inherit sys.path. Do not change the process directory.
    directory = str(Path.cwd())
    sys.path.insert(0, directory)
    try:
        if server:
            try:
                code = asyncio.run(_serve(module, target))
            except asyncio.CancelledError:
                raise click.Abort from None
            if code:
                raise click.exceptions.Exit(code if code > 0 else 128 - code)
        else:
            _invoke(module, entry)
    finally:
        with suppress(ValueError):
            sys.path.remove(directory)


if __name__ == "__main__":
    run()
