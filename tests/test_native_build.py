"""Check native wheel assembly without requiring a compiler on every host."""

import sysconfig
from pathlib import Path
from types import SimpleNamespace

import pytest

from gpu_utilizer import _native
from scripts import build_native


def test_native_wheel_requires_every_module_and_the_shared_binary(tmp_path: Path):
    suffix = sysconfig.get_config_var("EXT_SUFFIX")
    modules = [name.replace(".", "/") + suffix for name in _native.MODULES]
    for path in modules:
        (tmp_path / path).parent.mkdir(exist_ok=True, parents=True)
        (tmp_path / path).touch()
    with pytest.raises(RuntimeError, match="shared mypyc"):
        build_native._extensions(tmp_path)
    shared = "example__mypyc" + suffix
    (tmp_path / shared).touch()
    (tmp_path / "build.log").touch()
    assert set(build_native._extensions(tmp_path).values()) == {*modules, shared}
    (tmp_path / modules[0]).unlink()
    with pytest.raises(RuntimeError, match="Missing native modules"):
        build_native._extensions(tmp_path)


def test_native_modules_inspect_loaded_files(monkeypatch):
    suffix = sysconfig.get_config_var("EXT_SUFFIX")
    one = _native.MODULES[0]

    def load(name):
        return SimpleNamespace(__file__=name + (suffix if name == one else ".py"))

    monkeypatch.setattr(_native, "import_module", load)
    assert _native.native_modules() == [one]
