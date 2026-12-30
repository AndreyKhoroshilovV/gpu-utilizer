"""Exercise weight staging, lease recovery and residency on CPU-only runners."""

import errno
import sys
from pathlib import Path
from types import SimpleNamespace

import msgpack
import pytest

from gpu_utilizer.memory import residency, weight_store, weight_tensors
from gpu_utilizer.memory.immutable import InferenceWeights
from gpu_utilizer.memory.residency import ModelManager, gpu_model
from gpu_utilizer.memory.weight_store import (
    HotMappings,
    InvalidWeightLayout,
    WeightStore,
)
from gpu_utilizer.memory.weight_tensors import WeightTransfer, pack_weights


@pytest.fixture
def torch():
    return pytest.importorskip("torch")


@pytest.fixture
def staging(torch, monkeypatch):
    """CPU tensor copies stay pending until a simulated DMA fence completes."""
    original_empty, original_copy = torch.empty, torch.Tensor.copy_
    stream = SimpleNamespace(
        queued=[], copied=[], pins=0, deny_pin=False, max_block=None, drains=0
    )

    def drain(through=None):
        stream.drains += 1
        while stream.queued and (through is None or stream.queued[0][0] <= through):
            _, dest, src = stream.queued.pop(0)
            original_copy(dest, src)

    class Event:
        def __init__(self, *, enable_timing=False):
            self.recorded = False
            self.timing = enable_timing

        def record(self, current):
            assert current is stream
            self.recorded = True
            self.through = len(stream.copied)

        def synchronize(self):
            if self.recorded:
                drain(self.through)

    def allocate(size, *, dtype, device, pin_memory=False):
        if pin_memory:
            stream.pins += 1
            if stream.deny_pin:
                raise MemoryError("pin denied")
        if torch.device(device).type == "cuda" and stream.max_block is not None:
            if isinstance(size, int) and size > stream.max_block:
                raise torch.cuda.OutOfMemoryError("fragmented device")
        return original_empty(size, dtype=dtype, device="cpu")

    def copy(dest, src, *, non_blocking=False):
        stream.copied.append((src.nbytes, non_blocking))
        if non_blocking:
            stream.queued.append((len(stream.copied), dest, src))
            return dest
        return original_copy(dest, src)

    stream.synchronize = drain
    monkeypatch.setattr(torch.cuda, "current_stream", lambda _: stream)
    monkeypatch.setattr(torch.cuda, "Event", Event)
    monkeypatch.setattr(torch, "empty", allocate)
    monkeypatch.setattr(torch.Tensor, "copy_", copy)
    return stream


def test_staging_alignment_slot_reuse_and_timing(torch, staging, monkeypatch):
    # Turn a MiB into two 32-byte pages so boundary crossings stay cheap.
    monkeypatch.setattr(weight_tensors, "MIB", 64)
    monkeypatch.setattr(weight_tensors, "_BLOCK", 64)
    source = {
        "head": torch.arange(31, dtype=torch.uint8),
        "complex": torch.tensor(1 + 2j, dtype=torch.complex128),
        "empty": torch.zeros(0, 3),
        "large": torch.arange(25, dtype=torch.int32),
        "tail": torch.tensor(True),
    }
    meta, parts = pack_weights(source)
    transfer = WeightTransfer(1)
    with transfer.time_copies() as timings:
        first = transfer.unpack(meta, memoryview(b"".join(parts)), "cuda:0")
    assert staging.copied == [(n, True) for n in (32, 16, 32, 32, 32, 4, 1)]
    assert len(timings) == len(staging.copied)
    assert all(e.recorded and e.timing for pair in timings for e in pair)
    assert first["complex"].data_ptr() == first["head"].data_ptr() + 32
    second = transfer.copy(source, "cuda:0")
    assert len(timings) == 7
    assert transfer.pinned_bytes == 64 and staging.pins == 2
    assert not staging.queued
    for key, tensor in source.items():
        assert torch.equal(tensor, first[key]) and torch.equal(tensor, second[key])


def test_pin_failure_and_fragmented_allocations_fall_back_once(torch, staging):
    staging.deny_pin = True
    staging.max_block = 16
    transfer = WeightTransfer(1)
    source = {"a": torch.arange(2), "b": torch.arange(3, dtype=torch.int32)}
    for _ in range(2):
        result = transfer.copy(source, "cuda:0")
        assert all(torch.equal(value, result[name]) for name, value in source.items())
    assert staging.copied == [(16, False), (12, False)] * 2
    assert staging.pins == 1 and not transfer.pinned_bytes


def test_failed_upload_drains_reads_before_next_use(torch, staging, monkeypatch):
    monkeypatch.setattr(weight_tensors, "_BLOCK", 8)
    staging.max_block = 8
    transfer = WeightTransfer(1)
    with pytest.raises(torch.cuda.OutOfMemoryError, match="fragmented"):
        transfer.copy({"first": torch.tensor(1), "large": torch.arange(2)}, "cuda:0")
    assert staging.copied == [(8, True)] and not staging.queued and staging.drains == 1
    assert transfer.copy({"ok": torch.tensor(2)}, "cuda:0")["ok"].item() == 2


@pytest.mark.parametrize(
    "layout", [[2, []], [1, [[7, "int8", []]]], [1, [["x", 7, []]]]]
)
def test_reject_unsupported_layout_before_upload(torch, layout):
    with pytest.raises(InvalidWeightLayout):
        WeightTransfer().unpack(msgpack.packb(layout), memoryview(b"x"), "cpu")


def test_bounded_weight_descriptors_and_sources(torch, monkeypatch):
    source = {"a": torch.tensor(1)}
    meta, _ = pack_weights(source)
    monkeypatch.setattr(weight_tensors, "_MAX_HEADER", len(meta) - 1)
    with pytest.raises(ValueError, match="metadata too large"):
        pack_weights(source)
    with pytest.raises(InvalidWeightLayout, match="metadata too large"):
        WeightTransfer().unpack(meta, memoryview(b""), "cpu")
    monkeypatch.setattr(weight_tensors, "_MAX_TENSORS", 0)
    with pytest.raises(ValueError, match="bounded"):
        pack_weights(source)


def test_unload_only_reuses_empty_module_trees(torch):
    weights = InferenceWeights(None, 0, 0)
    assert weights.pinned_bytes == 0
    key = ("encoder", "v1", "")
    custom = torch.nn.Linear(2, 1)
    custom.register_buffer("scratch", torch.ones(3), persistent=False)
    weights.unload(key, custom)
    assert key not in weights._empty and not custom.weight.is_meta
    for result in (lambda **_: custom, lambda **_: None):
        layer = torch.nn.Linear(1, 1)
        layer.to_empty = result
        weights.unload(key, layer)
        assert key not in weights._empty
    for version in range(10):
        weights.unload(("encoder", str(version), ""), torch.nn.Linear(1, 1))
    assert [k[1] for k in weights._empty] == [str(i) for i in range(2, 10)]
    assert all(module.weight.is_meta for module in weights._empty.values())


def test_assignment_reports_only_unsupported_assign_keyword_as_version_error(torch):
    def legacy(state, *, strict):
        raise AssertionError("assign must be requested")

    def invalid(state, **_):
        raise TypeError("incorrect tensor type")

    layer = torch.nn.Linear(1, 1)
    layer.load_state_dict = legacy
    with pytest.raises(TypeError, match="require PyTorch"):
        InferenceWeights._assign(layer, {}, "cpu")
    layer.load_state_dict = invalid
    with pytest.raises(TypeError, match="incorrect tensor type"):
        InferenceWeights._assign(layer, {}, "cpu")
    fresh = torch.nn.Module()
    fresh.register_buffer("aux", torch.ones(1), persistent=False)
    InferenceWeights._assign(fresh, {}, "meta")
    assert fresh.aux.is_meta and not fresh.training


@pytest.fixture
def registered(torch, monkeypatch):
    monkeypatch.setattr(residency, "_LOADERS", {})
    # Two small views retain one shared CPU allocation of just over one MiB.
    backing = torch.arange(300_000, dtype=torch.float32)

    def weights(ctx):
        return {f"{i}.weight": backing[i : i + 1].view(1, 1) for i in range(2)}

    def build(ctx):
        return torch.nn.Sequential(
            *(torch.nn.Linear(1, 1, bias=False, device="meta") for _ in range(2))
        )

    for name, window in (("plain", 0), ("window", 2)):
        gpu_model(
            name,
            memory_mb=4,
            weights=weights,
            weights_revision="r1",
            stream_window_mb=window,
        )(build)


def test_window_admission_restore_and_cache_opt_out(registered):
    class Context:
        task = SimpleNamespace(requires_model_cache=False)

    assert residency.model_size_mb("window") == 2
    with pytest.raises(ValueError, match="Duplicate"):
        gpu_model("window", memory_mb=1)(lambda _: None)
    with pytest.raises(ValueError, match="non-negative"):
        gpu_model("invalid", memory_mb=-1)
    with pytest.raises(ValueError, match="non-negative"):
        ModelManager().get("invalid", object, memory_mb=-1)
    for device, host, error in (
        (2, 0, "MODEL_CPU_CACHE_MB"),
        (1, 2, "exceeds"),
        (2, 1, "sufficient"),
    ):
        cache = ModelManager(device, cpu_budget_mb=host, shared_budget_mb=0)
        with pytest.raises(ValueError, match=error):
            cache.get("window")
        assert not cache.entries
    cache = ModelManager(2, cpu_budget_mb=2, shared_budget_mb=0)
    first = cache.get("window")
    assert cache.restore("window") is first and cache.cpu_used == 2
    assert cache.get("window", ctx=Context()) is not first
    assert cache.cpu_used == 0 and cache.evictions == 1


def test_lost_shared_cache_removes_only_idle_copies(registered, staging, tmp_path):
    cache = ModelManager(8, shared_budget_mb=1, shared_dir=str(tmp_path), staging_mb=0)
    try:
        cache.get("plain")
        cache.offload("plain")
        running = cache.get("plain", version="v2")
        cache.get("other", object)
        cache.weights.mappings.close()
        WeightStore(tmp_path, 0)
        names = {row["name"] for row in cache.snapshot()}
        assert names == {"other", "plain"}
        assert ("plain", "latest", "") not in cache.entries
        assert cache.entries["plain", "v2", ""].host is None
        assert cache.get("plain", version="v2") is running
    finally:
        cache.weights.mappings.close()


def test_cpu_limit_drops_oversized_mirror_without_losing_live_model(
    registered, staging
):
    cache = ModelManager(4, cpu_budget_mb=1, shared_budget_mb=0, staging_mb=0)
    model = cache.get("plain")
    assert cache.cpu_used == 0 and cache.used == 4
    with pytest.raises(MemoryError, match="host copy"):
        cache.offload("plain")
    assert cache.get("plain") is model
    assert cache.cool_down() == 4 and not cache.entries


def test_cooldown_and_failed_moves_leave_consistent_residency(monkeypatch):
    class Weights:
        def to(self, device):
            return self

    cache = ModelManager(8, cpu_budget_mb=2)
    cache.get("fixed", Weights, memory_mb=1, pin=True)
    with pytest.raises(ValueError, match="Pinned"):
        cache.offload("fixed")
    cache.get("older", Weights, memory_mb=3)
    newest = cache.get("newer", Weights, memory_mb=2)
    assert cache.cool_down() == 5 and cache.cpu_used == 2
    assert cache.restore("newer") is newest
    broken = cache.get(
        "broken", lambda: SimpleNamespace(to=lambda _: None), memory_mb=1
    )
    with pytest.raises(TypeError, match="return"):
        cache.offload("broken")
    assert all(entry.value is not broken for entry in cache.entries.values())
    # Graph scratch space alone can satisfy a trim without a model eviction.
    monkeypatch.setattr(cache.graphs, "used", lambda *_: 1)
    monkeypatch.setattr(cache.graphs, "release", lambda *, needed: 1)
    assert cache.make_room(1) == 1
    assert cache.get("newer") is newest
    assert cache.cuda_graph("not-cached", "v1", lambda x: x + 1, 2, enabled=True) == 3


def _raw():
    return b"m", [memoryview(b"bytes")]


def test_burst_leases_are_bounded_and_individually_releasable(tmp_path, monkeypatch):
    store = WeightStore(tmp_path, 4096)
    hot = HotMappings()
    monkeypatch.setattr(weight_store, "time", SimpleNamespace(monotonic=lambda: 0.0))
    for i in range(9):
        with store.acquire((str(i),), _raw):
            pass
    views = []
    try:
        for i in range(9):
            with hot.borrow(store, (str(i),), _raw) as item:
                views.append(item.data)
        with pytest.raises(ValueError, match="released"):
            bytes(views[0])
        hot.release(("8",))
        with pytest.raises(ValueError, match="released"):
            bytes(views[8])
        assert views[1] == b"bytes"
    finally:
        hot.close()


def test_unavailable_path_or_publication_keeps_original_weights(tmp_path, monkeypatch):
    store = WeightStore(tmp_path, 128)
    key = ("v1",)
    path = store._path(key)
    path.mkdir()
    assert not store.contains(key)
    with store.acquire(key, _raw) as item:
        assert not item.cached and item.data == b"bytes"
    path.rmdir()
    monkeypatch.setattr(weight_store, "_reserve_drop", lambda *_: False)
    with store.acquire(key, _raw) as item:
        assert not item.cached and item.data == b"bytes"
    assert not list(store.root.glob("*.pending"))
    monkeypatch.setattr(weight_store, "_MAX_HEADER", 0)
    with (
        pytest.raises(ValueError, match="metadata too large"),
        store.acquire(key, _raw),
    ):
        pass


def test_blocked_cleanup_cannot_hide_occupied_space(tmp_path, monkeypatch):
    store = WeightStore(tmp_path, 30)
    with store.acquire(("v1",), _raw) as cached:
        assert cached.cached
    original = Path.unlink
    pending = store._path(("old",)).with_suffix(".pending")
    pending.write_bytes(b"partial")

    def deny(path, *args, **kwargs):
        if path.exists():
            raise PermissionError("locked")
        return original(path, *args, **kwargs)

    with monkeypatch.context() as scoped:
        scoped.setattr(Path, "unlink", deny)
        WeightStore(tmp_path, 0)
        with store.acquire(("v2",), _raw) as item:
            assert not item.cached
    with store.acquire(("v2",), _raw) as item:
        assert item.cached
    assert not pending.exists()


def test_retry_accepts_repair_completed_by_another_manager(tmp_path, monkeypatch):
    store = WeightStore(tmp_path, 64)
    peer = WeightStore(tmp_path, 64)
    hot = HotMappings()
    key = ("v1",)
    with store.acquire(key, lambda: (b"bad", [memoryview(b"!")])):
        pass
    acquire = store.acquire
    seen = []

    def race(name, load, **kwargs):
        if rejected := kwargs.get("rejected"):
            # The invalid lease has been released. Let another writer win
            # the loader lock and replace it before this caller retries.
            with peer.acquire(name, _raw, rejected=rejected) as other:
                assert other.cached and not other.hit
        return acquire(name, load, **kwargs)

    def prepare(view):
        seen.append(view.metadata)
        if view.metadata == b"bad":
            raise InvalidWeightLayout("broken")

    monkeypatch.setattr(store, "acquire", race)
    try:
        with hot.borrow(
            store, key, lambda: pytest.fail("unexpected reload"), prepare=prepare
        ) as item:
            assert item.hit and item.data == b"bytes"
        assert seen == [b"bad", b"m"]
    finally:
        hot.close()


@pytest.mark.skipif(sys.platform != "win32", reason="Windows loader lock")
def test_loader_lock_retries_contention_but_not_io_failure(monkeypatch, tmp_path):
    from unittest.mock import Mock

    lock = Mock(
        side_effect=[
            PermissionError(errno.EACCES, "busy"),
            OSError(errno.EIO, "I/O failure"),
        ]
    )
    monkeypatch.setattr(
        weight_store, "msvcrt", SimpleNamespace(locking=lock, LK_NBLCK=2)
    )
    with pytest.raises(OSError, match="I/O failure"):
        WeightStore(tmp_path, 64)
    assert lock.call_count == 2


def test_incomplete_mapping_waits_for_last_reader_before_replacement(tmp_path):
    if sys.platform == "win32":
        pytest.skip("POSIX advisory read leases")
    import fcntl

    store = WeightStore(tmp_path, 64)
    key = ("v1",)
    path = store._path(key)
    path.write_bytes(b"partial")
    with path.open("rb") as reader:
        fcntl.flock(reader, fcntl.LOCK_SH)
        with store.acquire(key, _raw) as item:
            assert not item.cached
        assert reader.read() == b"partial"
    with store.acquire(key, _raw) as item:
        assert item.cached and not item.hit


def test_reader_reloads_if_eviction_wins_between_open_and_flock(tmp_path, monkeypatch):
    if sys.platform == "win32":
        pytest.skip("POSIX unlink during read")
    import fcntl

    store = WeightStore(tmp_path, 64)
    key = ("v1",)
    path = store._path(key)
    with store.acquire(key, lambda: (b"m", [memoryview(b"old")])) as item:
        assert item.cached

    flock = fcntl.flock

    def evict_before_lock(handle, operation):
        if operation & fcntl.LOCK_SH:
            monkeypatch.setattr(fcntl, "flock", flock)
            path.unlink()
        return flock(handle, operation)

    monkeypatch.setattr(fcntl, "flock", evict_before_lock)
    with store.acquire(key, _raw) as item:
        assert item.cached and not item.hit and item.data == b"bytes"
    with store.acquire(key, lambda: pytest.fail("unexpected reload")) as item:
        assert item.hit and item.data == b"bytes"
