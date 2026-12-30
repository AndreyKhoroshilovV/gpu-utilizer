"""Verify exact outputs through TaskContext across independent CPU processes."""

import multiprocessing
import os
import shutil
import struct
import traceback
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

from gpu_utilizer import GPUTask, gpu_model
from gpu_utilizer.handlers import TaskContext
from gpu_utilizer.memory import ModelManager, residency
from gpu_utilizer.memory.immutable import InferenceWeights, WeightSpec
from gpu_utilizer.memory.streaming import StreamedModel
from gpu_utilizer.memory.weight_store import HotMappings, WeightStore

pytestmark = pytest.mark.integration
_V2 = ("v2", "fp16", "r1")


@pytest.fixture
def root(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        monkeypatch.setenv(variable, "1")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "-1")
    with TemporaryDirectory(dir=tmp_path) as directory:
        yield Path(directory)


def _read(directory, variant, *, invalid=False, unavailable=False, barrier=None):
    import torch

    version, precision, revision = variant
    expected = ("audit", version, precision)
    calls = []

    def selected(ctx):
        assert ctx.task.tags["preserved"] == "yes"
        return ctx.task.model, ctx.task.version, ctx.task.precision

    def source(ctx):
        calls.append(selected(ctx))
        assert selected(ctx) == expected
        if unavailable:
            raise RuntimeError("trusted checkpoint unavailable")
        dtype = torch.float16 if ctx.task.precision == "fp16" else torch.float32
        pair = (11, 13) if revision == "r2" else (5, 7) if version == "v2" else (2, 3)
        return {
            "0.weight": torch.tensor([[pair[0]]], dtype=dtype),
            "1.weight": torch.full((1, 2 if invalid else 1), pair[1], dtype=dtype),
        }

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(residency, "_LOADERS", {})
        materialize = InferenceWeights.materialize

        def cpu(self, spec, owner, ctx, device, *args, **kwargs):
            return materialize(self, spec, owner, ctx, "cpu", *args, **kwargs)

        patch.setattr(InferenceWeights, "materialize", cpu)

        @gpu_model("audit", memory_mb=1, weights=source, weights_revision=revision)
        def build(ctx):
            assert selected(ctx) == expected
            return torch.nn.Sequential(
                *(torch.nn.Linear(1, 1, bias=False, device="meta") for _ in range(2))
            )

        manager = ModelManager(
            2, shared_budget_mb=1, shared_dir=str(directory), staging_mb=0
        )
        task = GPUTask(
            model="parent", version="v1", tags={"precision": "fp32", "preserved": "yes"}
        )
        ctx = TaskContext(task, "job", "cpu", [], _cache=manager)
        try:
            if barrier:
                barrier.wait(timeout=30)
            model = ctx.model("audit", version=version, precision=precision)
            assert selected(ctx) == ("parent", "v1", "fp32")
            host = manager.entries[expected].host
            assert host and host.shared_key
            assert host.shared_key[-4:] == (revision, *expected)
            dtype = torch.float16 if precision == "fp16" else torch.float32
            x = torch.tensor([[1], [-2], [3]], dtype=dtype)
            y = model(x)
            assert y.dtype == dtype and y.shape == x.shape and torch.isfinite(y).all()
            return {
                "values": y.flatten().tolist(),
                "provider_calls": calls,
                "action": manager.events[-1]["action"],
                "pid": os.getpid(),
                "file": manager.weights.store._path(host.shared_key).name,
            }
        finally:
            manager.weights.mappings.close()


def _child(pipe, directory, variant, barrier):
    try:
        pipe.send(_read(directory, variant, barrier=barrier))
    except Exception:
        pipe.send(traceback.format_exc())
    finally:
        pipe.close()


def _fresh(directory, variant=_V2, count=1):
    mp = multiprocessing.get_context("spawn")
    workers = []
    gate = mp.Barrier(count) if count > 1 else None
    try:
        for _ in range(count):
            reader, writer = mp.Pipe(duplex=False)
            process = mp.Process(target=_child, args=(writer, directory, variant, gate))
            process.start()
            writer.close()
            workers.append((process, reader))
        reports = []
        for process, reader in workers:
            assert reader.poll(60), "Timed out waiting for a CPU reader"
            report = reader.recv()
            process.join(10)
            assert process.exitcode == 0 and isinstance(report, dict), report
            assert report["pid"] != os.getpid()
            reports.append(report)
        return reports
    finally:
        for process, reader in workers:
            reader.close()
            if process.is_alive():
                process.terminate()
                process.join(5)


def _damage_copy(root):
    original, damaged = root / "original", root / "copy"
    first = _read(original, _V2)
    assert first["values"] == [35, -70, 105]
    assert first["provider_calls"] == [("audit", "v2", "fp16")]
    shutil.copytree(original, damaged)
    (path,) = damaged.rglob(first["file"])
    _damage_payload(path)
    return damaged


def _damage_payload(path):
    before = path.read_bytes()
    pair = struct.pack("<ee", 5, 7)
    assert before.count(pair) == 1
    offset = before.index(pair)
    with path.open("r+b") as output:
        output.seek(offset)
        output.write(struct.pack("<e", 17))
    assert path.read_bytes() == before.replace(pair, struct.pack("<ee", 17, 7))


def test_same_size_payload_corruption_in_fresh_process(root):
    damaged = _damage_copy(root)
    (result,) = _fresh(damaged)
    assert result["values"] == [35, -70, 105], result
    assert result["provider_calls"] == [("audit", "v2", "fp16")]


def test_damaged_payload_never_served_after_provider_failure(root):
    damaged = _damage_copy(root)
    with pytest.raises(RuntimeError, match="trusted checkpoint unavailable"):
        _read(damaged, _V2, unavailable=True)
    assert not list(damaged.rglob("*.pending"))
    recovered = _read(damaged, _V2)
    assert recovered["values"] == [35, -70, 105] and recovered["action"] == "load"
    clean = _read(damaged, _V2, unavailable=True)
    assert clean["values"] == recovered["values"] and not clean["provider_calls"]


def test_hot_lease_detects_in_place_change(root):
    key = ("hot", "v2", "fp16")
    store = WeightStore(root, 1024)
    hot = HotMappings()
    values = struct.pack("<ee", 5, 7)

    def load():
        return b"fp16", [memoryview(values)]

    try:
        with hot.borrow(store, key, load) as first:
            assert first.cached and not first.hit
        _damage_payload(store._path(key))
        assert hot.expire() is not None
        with hot.borrow(store, key, load) as after:
            assert struct.unpack("<ee", after.data) == (5, 7)
        with hot.borrow(store, key, load) as final:
            assert final.hit and bytes(final.data) == values
    finally:
        hot.close()


def test_swapped_valid_revision_file_is_rejected(root):
    original, damaged = root / "source", root / "copy"
    previous = _read(original, ("v1", "fp16", "r1"))
    current = _read(original, _V2)
    assert previous["values"] == [6, -12, 18]
    assert current["values"] == [35, -70, 105]
    shutil.copytree(original, damaged)
    (old,) = damaged.rglob(previous["file"])
    (new,) = damaged.rglob(current["file"])
    assert old != new and old.stat().st_size == new.stat().st_size
    shutil.copyfile(old, new)
    result = _read(damaged, _V2)
    assert result["values"] == [35, -70, 105], result
    assert result["provider_calls"] == [("audit", "v2", "fp16")]
    assert _read(damaged, ("v1", "fp16", "r1"))["values"] == [6, -12, 18]


def test_parallel_readers_repair_exactly_once(root):
    damaged = _damage_copy(root)
    results = _fresh(damaged, count=2)
    assert all(r["values"] == [35, -70, 105] for r in results), results
    assert sorted(r["action"] for r in results) == ["load", "restore"]
    assert sum(len(r["provider_calls"]) for r in results) == 1
    clean = _read(damaged, _V2)
    assert clean["values"] == [35, -70, 105] and not clean["provider_calls"]


def test_variant_override_round_trip_in_another_process(root):
    for version, precision, reference in (
        ("v1", "fp32", [6, -12, 18]),
        ("v2", "fp16", [35, -70, 105]),
        ("v2", "fp32", [35, -70, 105]),
    ):
        current = _read(root, (version, precision, "r1"))
        assert current["values"] == reference
        assert current["provider_calls"] == [("audit", version, precision)]
    assert len(list(root.rglob("*.weights"))) == 3
    (other,) = _fresh(root)
    assert other["values"] == [35, -70, 105]
    assert other["action"] == "restore" and not other["provider_calls"]


def test_latest_revision_pin_survives_failed_replacement(root):
    first, second = ("latest", "fp32", "r1"), ("latest", "fp32", "r2")
    old = _read(root, first)
    assert old["values"] == [6, -12, 18]
    (old_path,) = root.rglob("*.weights")
    preserved = old_path.read_bytes()
    with pytest.raises(RuntimeError, match="size mismatch"):
        _read(root, second, invalid=True)
    assert not list(root.rglob("*.pending"))
    assert list(root.rglob("*.weights")) == [old_path]
    assert old_path.read_bytes() == preserved
    (new,) = _fresh(root, second)
    assert new["file"] != old["file"] and new["values"] == [143, -286, 429]
    assert new["provider_calls"] == [("audit", "latest", "fp32")]
    for variant, expected in ((first, [6, -12, 18]), (second, [143, -286, 429])):
        hit = _read(root, variant)
        assert hit["values"] == expected
        assert hit["action"] == "restore" and not hit["provider_calls"]


@pytest.mark.parametrize("change", ["new-revision", "in-place"])
def test_streamed_attempt_cannot_mix_revisions_between_layers(root, change):
    import torch

    owner = ("audit", "latest", "fp32")
    manager = InferenceWeights(str(root), 1, 0)
    calls = []
    replacements = []

    def build(ctx):
        return torch.nn.Sequential(
            *(torch.nn.Linear(1, 1, bias=False, device="meta") for _ in range(2))
        )

    def segmented(revision, pair):
        def source(ctx):
            calls.append(revision)
            return {
                f"{i}.weight": torch.tensor([[value]], dtype=torch.float32)
                for i, value in enumerate(pair)
            }

        return StreamedModel(
            manager, WeightSpec(build, source, revision, 1, 1), owner, None, "cpu", True
        )

    def after_first_layer(*_):
        # A normal deployment publishes a different key, leaving the active
        # old file alone. Also test a write through another file descriptor.
        if change == "new-revision":
            replacements.append(segmented("r2", (11, 13)))
        else:
            (path,) = root.rglob("*.weights")
            before = path.read_bytes()
            pair = struct.pack("<ff", 2, 3)
            assert before.count(pair) == 1
            with path.open("r+b") as output:
                output.seek(before.index(pair) + 4)
                output.write(struct.pack("<f", 13))
            assert path.stat().st_size == len(before)

    try:
        original = segmented("r1", (2, 3))
        handle = original.executor._children[0][1].register_forward_hook(
            after_first_layer
        )
        x = torch.tensor([[1.0], [-2.0]])
        try:
            y = original(x)
        except (RuntimeError, ValueError, OSError) as exc:
            if change != "in-place":
                raise
            assert any(
                word in str(exc).lower()
                for word in (
                    "checksum",
                    "weight",
                    "modified",
                    "corrupt",
                    "integrity",
                    "changed",
                )
            ), str(exc)
        else:
            assert y.flatten().tolist() == [6, -12]
        finally:
            handle.remove()
        assert original.stats["groups"] == 2
        assert original(x).flatten().tolist() == [6, -12]
        if change == "new-revision":
            assert replacements[0](x).flatten().tolist() == [143, -286]
            assert calls == ["r1", "r2"]
        else:
            assert calls == ["r1", "r1"]
    finally:
        manager.mappings.close()
