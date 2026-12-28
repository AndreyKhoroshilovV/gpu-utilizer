"""Inspect optional inference packages without importing them or probing CUDA."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from importlib.metadata import PackageNotFoundError, version

import click

_TEXT = ("torch", "transformers", "safetensors")
_PACKAGES = {
    "pytorch": ("torch",),
    "transformers": _TEXT,
    "diffusers": (*_TEXT, "diffusers", "accelerate", "pillow"),
    "onnx": ("numpy", "onnxruntime"),
    "onnx-gpu": ("numpy", "onnxruntime-gpu"),
}


def _version(package: str) -> str | None:
    try:
        return version(package)
    except PackageNotFoundError:
        return None


def dependency_report(profile: str) -> dict[str, str | None]:
    """Return installed distribution versions for one adapter, or None if absent."""
    if profile not in _PACKAGES:
        raise ValueError(f"Unknown adapter profile {profile!r}")
    packages = _PACKAGES[profile]
    # Both ONNX wheels provide the same Python module and the CPU provider.
    if profile == "onnx" and _version("onnxruntime-gpu"):
        packages = _PACKAGES["onnx-gpu"]
    return {package: _version(package) for package in packages}


def _installer() -> list[str]:
    if _version("pip"):
        return [sys.executable, "-m", "pip", "install"]
    if uv := shutil.which("uv"):
        return [uv, "pip", "install", "--python", sys.executable]
    raise click.ClickException("Install pip in this environment or put uv on PATH.")


@click.command()
@click.argument("profile", type=click.Choice(tuple(_PACKAGES)), required=False)
@click.option("--json", "as_json", is_flag=True, help="Print package versions as JSON.")
@click.option("--install", is_flag=True, help="Offer to install missing packages.")
@click.option("--yes", is_flag=True, help="Confirm installation without prompting.")
def deps(profile: str | None, as_json: bool, install: bool, yes: bool) -> None:
    """Inspect optional adapters. Select one profile to check or install it."""
    if install and (not profile or as_json):
        raise click.UsageError("--install requires a profile and cannot use --json.")
    if yes and not install:
        raise click.UsageError("--yes requires --install.")

    reports = {
        key: dependency_report(key) for key in ([profile] if profile else _PACKAGES)
    }
    if as_json:
        click.echo(json.dumps(reports))
    else:
        for key, packages in reports.items():
            status = ", ".join(f"{p} {v or 'missing'}" for p, v in packages.items())
            click.echo(f"{key}: {status}")
    if not profile:
        return
    missing = [key for key, value in reports[profile].items() if value is None]
    if not missing:
        return
    if not install:
        if not as_json:
            click.echo(f"To install, run gpu-util deps {profile} --install")
        raise click.exceptions.Exit(1)

    if profile == "onnx-gpu" and _version("onnxruntime"):
        raise click.ClickException(
            "onnxruntime and onnxruntime-gpu share files. Use a separate environment "
            "or remove onnxruntime before installing the GPU package."
        )
    command = _installer()
    click.echo(f"Install {', '.join(missing)} into {sys.executable}")
    if "torch" in missing:
        click.echo(
            "The default PyTorch wheel may be CPU-only. For CUDA, choose a build "
            "at https://pytorch.org/get-started/locally/ and install it first."
        )
    if not yes:
        click.confirm("Proceed?", default=False, abort=True)
    try:
        subprocess.run([*command, *missing], check=True)
    except (OSError, subprocess.CalledProcessError) as exc:
        raise click.ClickException(f"Package installation failed ({exc})") from exc
