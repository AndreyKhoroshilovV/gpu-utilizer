"""Verify the installed package before measuring it, even for equal version labels."""

from __future__ import annotations

import asyncio
import hashlib
import importlib.machinery
import platform
import sys
import zipfile
from importlib.metadata import version
from pathlib import Path


def revision(wheel: Path, expected_sha256: str, commit: str) -> dict:
    from redis.asyncio.connection import Connection

    import gpu_utilizer
    from gpu_utilizer.core import admission, queue_manager, scheduler

    if sys.prefix == sys.base_prefix:
        raise RuntimeError("Use a separate virtual environment for each build")
    with wheel.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if expected_sha256.lower() != actual:
        raise RuntimeError("Unexpected wheel digest")
    root = Path(str(gpu_utilizer.__file__)).resolve().parent
    if not root.is_relative_to(Path(sys.prefix).resolve()):
        raise RuntimeError("A source checkout shadows the installed distribution")
    with zipfile.ZipFile(wheel) as files:
        included = {
            f
            for f in files.namelist()
            if f.startswith("gpu_utilizer/") and not f.endswith("/")
        }
        loaded = {
            f.relative_to(root.parent).as_posix()
            for f in root.rglob("*")
            if f.is_file() and "__pycache__" not in f.parts
        }
        if (
            not included
            or loaded != included
            or any(files.read(f) != (root.parent / f).read_bytes() for f in included)
        ):
            raise RuntimeError("Installed modules differ from the expected revision")
    modules = [gpu_utilizer, scheduler, queue_manager, admission]
    native = [
        m.__name__
        for m in modules
        if str(m.__file__).endswith(tuple(importlib.machinery.EXTENSION_SUFFIXES))
    ]
    parser = type(Connection()._parser).__name__
    loop = type(asyncio.get_running_loop()).__module__
    return {
        "commit": commit,
        "wheel_sha256": actual,
        "checked_files": len(loaded),
        "interpreter": sys.executable,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "arch": platform.machine(),
        "modules": {m.__name__: m.__file__ for m in modules},
        "mypyc_modules": native,
        "parser": parser,
        "loop": loop,
        "hiredis": "hiredis" in parser.lower(),
        "uvloop": loop.startswith("uvloop"),
        "redis_py": version("redis"),
    }
