"""Build a platform-specific wheel with the service's mypyc extensions.

Run from the checkout with uv run --isolated --locked --no-dev --group mypyc
python -m scripts.build_native. No generated files enter the source package.
"""

from __future__ import annotations

import argparse
import sys
import sysconfig
from contextlib import chdir
from importlib import import_module
from importlib.util import find_spec
from pathlib import Path
from shutil import copytree, ignore_patterns
from tempfile import TemporaryDirectory
from typing import Any

from gpu_utilizer._native import MODULES

ROOT = Path(__file__).resolve().parents[1]


def _extensions(lib: Path) -> dict[str, str]:
    """Collect both per-module loaders and the shared mypyc implementation."""
    suffix = sysconfig.get_config_var("EXT_SUFFIX")
    if not suffix:
        raise RuntimeError("CPython does not define EXT_SUFFIX")
    files = {
        str(path): path.relative_to(lib).as_posix()
        for path in lib.rglob(f"*{suffix}")
        if path.is_file()
    }
    expected = {name.replace(".", "/") + suffix for name in MODULES}
    missing = expected.difference(files.values())
    if missing:
        raise RuntimeError(f"Missing native modules: {sorted(missing)}")
    if not any(path.endswith(f"__mypyc{suffix}") for path in files.values()):
        raise RuntimeError("Missing shared mypyc implementation")
    return files


def _compile(work: Path) -> dict[str, str]:
    """Use a private working directory for codegen, build_ext and all caches."""
    copytree(
        ROOT / "gpu_utilizer",
        work / "gpu_utilizer",
        ignore=ignore_patterns("__pycache__", "*.pyd", "*.so"),
    )
    paths = [name.replace(".", "/") + ".py" for name in MODULES]
    with chdir(work):
        extensions = import_module("mypyc.build").mypycify(
            [*paths, "--ignore-missing-imports", "--explicit-package-bases"],
            debug_level="0",
            multi_file=True,
        )
        import_module("setuptools").setup(
            name="gpu_utilizer_native",
            version="0",
            packages=[],
            ext_modules=extensions,
            script_args=["build_ext", "--build-lib", "lib"],
        )
    return _extensions(work / "lib")


def build(out_dir: Path) -> Path:
    """Let Hatchling package the ordinary files, metadata and additional extensions."""
    if sys.implementation.name != "cpython":
        raise RuntimeError("The native wheel requires CPython")
    try:
        from hatchling.builders.wheel import WheelBuilder

        for package in ("mypyc", "setuptools"):
            if find_spec(package) is None:
                raise ImportError(package)
    except ImportError as exc:
        raise RuntimeError(
            f"Missing build dependencies ({exc}). Use uv run --isolated --locked "
            "--no-dev --group mypyc python -m scripts.build_native"
        ) from exc

    out_dir = out_dir.resolve()
    with TemporaryDirectory(prefix="gpu-native-") as directory:
        files = _compile(Path(directory))

        class NativeWheel(WheelBuilder):
            def get_default_build_data(self) -> dict[str, Any]:
                data: dict[str, Any] = super().get_default_build_data()
                data.update(pure_python=False, infer_tag=True, force_include=files)
                return data

        builder = NativeWheel(str(ROOT))
        (artifact,) = builder.build(
            directory=str(out_dir), versions=["standard"], clean=False
        )
    return Path(artifact)


def main() -> None:
    """Build for the running interpreter and print the final wheel path."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=Path("dist/native"))
    args = parser.parse_args()
    try:
        wheel = build(args.out_dir)
    except (RuntimeError, OSError) as exc:
        parser.exit(1, f"Native build failed: {exc}\n")
    print(f"Built {wheel} with {len(MODULES)} native modules")


if __name__ == "__main__":
    main()
