"""Cold fills, node-wide limits and OS leases across independent workers."""

import multiprocessing
import os
import struct
import time
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import pytest

from gpu_utilizer.memory.weight_store import WeightStore

KEY = ("encoder", "v1", "fp16")
SIZE = 24 + 1 + 4


def _payload():
    return b"m", [memoryview(b"12"), memoryview(b"34")]


def _fail():
    raise AssertionError("Unexpected second read of the source weights")


def _hold_mapping(root, pipe):
    store = WeightStore(root, 2 * SIZE)
    pipe.send("ready")
    assert pipe.poll(15) and pipe.recv() == "acquire"
    with store.acquire(KEY, _payload) as view:
        pipe.send((view.hit, view.cached, bytes(view.data)))
        assert pipe.poll(15) and pipe.recv() == "release"
        assert view.data == b"1234"


def _die_before_publish(root, pipe):
    store = WeightStore(root, SIZE)

    def die(pending, _destination):
        assert pending.suffix == ".pending" and pending.stat().st_size == SIZE
        pipe.send("pending")
        # Leave both the per-key loader and the publication lock held.
        os._exit(47)

    with patch.object(Path, "replace", die), store.acquire(("incoming",), _payload):
        raise AssertionError("Child should have exited before publication")


@contextmanager
def _worker(root, target):
    mp = multiprocessing.get_context("spawn")
    channel, child_end = mp.Pipe()
    child = mp.Process(target=target, args=(root, child_end))
    child.start()
    child_end.close()
    try:
        yield child, channel
    finally:
        channel.close()
        if child.is_alive():
            child.terminate()
            child.join(5)


@pytest.mark.integration
def test_failed_eviction_preserves_unrelated_variants_until_last_reader_exits(tmp_path):
    store = WeightStore(tmp_path, 2 * SIZE)
    with store.acquire(("old",), _payload) as old:
        assert old.cached
    os.utime(store._path(("old",)), (1, 1))

    def larger():
        return b"m", [memoryview(b"12345")]

    with (
        _worker(tmp_path, _hold_mapping) as (first, a),
        _worker(tmp_path, _hold_mapping) as (second, b),
    ):
        for pipe in (a, b):
            assert pipe.poll(15) and pipe.recv() == "ready"
        for pipe in (a, b):
            pipe.send("acquire")
        assert a.poll(15) and b.poll(15)
        assert sorted((a.recv(), b.recv())) == [
            (False, True, b"1234"),
            (True, True, b"1234"),
        ]
        for child, pipe in ((first, a), (second, b)):
            with store.acquire(("big",), larger) as item:
                assert not item.cached and item.data == b"12345"
            assert store.contains(("old",)) and store.contains(KEY)
            pipe.send("release")
            child.join(15)
            assert child.exitcode == 0
    with store.acquire(("big",), larger) as item:
        assert item.cached
    assert not store.contains(("old",)) and not store.contains(KEY)


@pytest.mark.integration
def test_loader_death_during_publication_preserves_previous_entry(tmp_path):
    store = WeightStore(tmp_path, SIZE)
    with store.acquire(KEY, _payload) as item:
        assert item.cached
    with _worker(tmp_path, _die_before_publish) as (child, channel):
        assert channel.poll(15) and channel.recv() == "pending"
        child.join(15)
        assert child.exitcode == 47
    pending = store._path(("incoming",)).with_suffix(".pending")
    assert pending.exists() and not store.contains(("incoming",))
    with store.acquire(KEY, _fail) as item:
        assert item.hit
    with store.acquire(("incoming",), _payload) as item:
        assert item.cached and not item.hit
    assert not pending.exists() and not store.contains(KEY)


@pytest.mark.parametrize("locked", ["stale", "victim"])
def test_refused_deletion_does_not_exceed_budget_or_destroy_old_entry(
    tmp_path, monkeypatch, locked
):
    store = WeightStore(tmp_path, SIZE)
    with store.acquire(KEY, _payload) as item:
        assert item.cached
    target = store._path(("new",))
    pending = target.with_suffix(".pending")
    denied = store._path(KEY)
    if locked == "stale":
        pending.write_bytes(b"partial")
        denied = pending
    unlink = Path.unlink

    def blocked(path, *args, **kwargs):
        if path == denied:
            raise PermissionError("locked")
        return unlink(path, *args, **kwargs)

    with monkeypatch.context() as patcher:
        patcher.setattr(Path, "unlink", blocked)
        store = WeightStore(tmp_path, SIZE)
        with store.acquire(("new",), _payload) as item:
            assert not item.cached and item.data == b"1234"
        assert store.contains(KEY) and not target.exists()
    with store.acquire(("new",), _payload) as item:
        assert item.cached
    assert not pending.exists() and not store.contains(KEY)


@pytest.mark.parametrize("raw_size", [10, SIZE - 1])
def test_truncated_entry_is_repaired_without_evicting_unrelated_weights(
    tmp_path, raw_size
):
    store = WeightStore(tmp_path, 2 * SIZE)
    for key in (("other",), KEY):
        with store.acquire(key, _payload) as item:
            assert item.cached
    path = store._path(KEY)
    with path.open("r+b") as output:
        output.truncate(raw_size)
    os.utime(store._path(("other",)), (1, 1))
    assert not store.contains(KEY)
    with store.acquire(KEY, _payload) as item:
        assert not item.hit and item.cached
        assert item.metadata == b"m" and item.data == b"1234"
    with WeightStore(tmp_path, 2 * SIZE).acquire(KEY, _fail) as item:
        assert item.hit and item.data == b"1234"
    assert store.contains(("other",))


def _load_then_exit(root, pipe):
    store = WeightStore(root, SIZE)

    def loader():
        pipe.send("loading")
        time.sleep(0.1)
        return _payload()

    with store.acquire(KEY, loader) as first:
        pipe.send((first.hit, first.cached, bytes(first.data)))
        if pipe.poll(10) and pipe.recv() == "exit":
            # Simulate a child exiting without closing its borrowed mapping.
            os._exit(0)
    raise RuntimeError("Parent did not release the reader")


def test_concurrent_miss_reader_lease_and_crash_recovery(tmp_path):
    store = WeightStore(tmp_path, SIZE)
    with _worker(tmp_path, _load_then_exit) as (child, channel):
        assert channel.poll(10) and channel.recv() == "loading"
        with store.acquire(KEY, _fail) as item:
            assert item.hit and item.cached and bytes(item.data) == b"1234"
        assert channel.poll(10) and channel.recv() == (False, True, b"1234")
        with store.acquire(("other",), _payload) as other:
            assert not other.cached and other.data == b"1234"
        assert store.contains(KEY) and not store.contains(("other",))
        channel.send("exit")
        child.join(10)
        assert child.exitcode == 0
    replacement = WeightStore(tmp_path, SIZE)
    with replacement.acquire(KEY, _fail) as item:
        assert item.hit
    with replacement.acquire(("other",), _payload) as other:
        assert other.cached
    assert not store.contains(KEY)


def test_version_and_precision_isolation_byte_lru_and_private_paths(tmp_path):
    store = WeightStore(tmp_path, 2 * SIZE)
    newer = ("encoder", "v2", "fp16")
    wider = ("encoder", "v2", "fp32")
    unrelated = store.root / "other.weights"
    unrelated.write_bytes(b"untouched")
    pending = store.root / "publish.pending"
    pending.write_bytes(b"not a cache file")
    for key in (KEY, newer):
        with store.acquire(key, _payload) as item:
            assert item.cached and not item.hit and item.metadata == b"m"
            assert item.data.readonly and item.data == b"1234"
            with pytest.raises(TypeError):
                item.data[0] = 0
        with pytest.raises(ValueError, match="released"):
            bytes(item.data)
    # Avoid depending on the resolution of file timestamps.
    os.utime(store._path(KEY), (1, 1))
    os.utime(store._path(newer), (2, 2))
    with store.acquire(KEY, _fail) as item:
        assert item.hit
    assert store.contains(newer)
    with store.acquire(wider, _payload) as item:
        assert not item.hit and item.cached
    assert not store.contains(newer) and store.contains(KEY)
    assert unrelated.read_bytes() == b"untouched"
    # A hostile model name never becomes a path or a directory glob.
    with store.acquire(("../x", "*", "v"), _payload) as item:
        assert item.cached
    assert not (tmp_path / "x").exists()
    assert {p.name for p in tmp_path.iterdir()} == {store.root.name}
    small = WeightStore(tmp_path, 0)
    assert not small.contains(wider)
    assert unrelated.exists()
    assert pending.read_bytes() == b"not a cache file"


@pytest.mark.parametrize("parts", [[], [b"1234"], [b"12", b"34"]])
def test_uncached_upload_when_budget_too_small(tmp_path, parts):
    store = WeightStore(tmp_path, 1)
    with store.acquire(KEY, lambda: (b"m", [memoryview(p) for p in parts])) as item:
        assert not item.cached and not item.hit
        assert item.metadata == b"m" and item.data == b"".join(parts)
    assert not store.contains(KEY)


def test_oversized_weights_can_be_borrowed_without_concatenating(tmp_path):
    source = [bytearray(b"abc"), bytearray(b"def")]
    store = WeightStore(tmp_path, 1)

    def load():
        return b"m", [memoryview(value) for value in source]

    with store.acquire(KEY, load, allow_parts=True) as item:
        assert item.parts and not item.cached and not item.data
        assert item.parts[0].obj is source[0] and item.parts[1].obj is source[1]
        assert all(part.readonly for part in item.parts)
        first = item.parts[0]
    with pytest.raises(ValueError, match="released"):
        bytes(first)
    with WeightStore(tmp_path, 100).acquire(KEY, load, allow_parts=True) as item:
        assert item.cached and item.parts is None and item.data == b"abcdef"


def test_invalid_metadata_bound_cannot_trigger_a_large_read(tmp_path):
    oversized = 16 * 1024 * 1024 + 1
    store = WeightStore(tmp_path, 2 * oversized)
    with store._path(KEY).open("wb") as stream:
        stream.write(struct.pack("<4sIQ8s", b"GW02", oversized, 0, bytes(8)))
        stream.truncate(24 + oversized)
    assert not store.contains(KEY)
    with store.acquire(KEY, _payload) as item:
        assert item.cached and not item.hit and item.data == b"1234"


def test_unchecked_legacy_entry_requires_trusted_reload(tmp_path):
    store = WeightStore(tmp_path, SIZE)
    store._path(KEY).write_bytes(struct.pack("<8sQQ", b"GPUWT001", 1, 4) + b"m1235")
    assert not store.contains(KEY)
    with store.acquire(KEY, _payload) as view:
        assert view.cached and not view.hit and view.data == b"1234"


def test_corrupt_pending_write_does_not_evict_good_variant(tmp_path, monkeypatch):
    store = WeightStore(tmp_path, SIZE)
    with store.acquire(KEY, _payload) as view:
        assert view.cached
    original = Path.open

    def intercept(path, mode="r", *args, **kwargs):
        stream = original(path, mode, *args, **kwargs)
        if path.suffix == ".pending" and mode == "xb":
            monkeypatch.setattr(
                stream, "writelines", lambda parts: stream.write(b"1235")
            )
        return stream

    monkeypatch.setattr(Path, "open", intercept)
    with store.acquire(("incoming",), _payload) as item:
        assert item.data == b"1234" and not item.cached
    assert not store.contains(("incoming",))
    with store.acquire(KEY, _fail) as item:
        assert item.hit and item.data == b"1234"


def test_invalid_or_incomplete_writes_are_never_returned(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="budget"):
        WeightStore(tmp_path, -1)
    store = WeightStore(tmp_path, SIZE)
    pending = store._path(KEY).with_suffix(".pending")
    pending.write_bytes(b"aborted")
    with pytest.raises(AssertionError, match="Unexpected"), store.acquire(KEY, _fail):
        pass
    assert not store.contains(KEY)
    for raw in (b"truncated", bytes(SIZE)):
        store._path(KEY).write_bytes(raw)
        assert not store.contains(KEY)
        with store.acquire(KEY, _payload) as item:
            assert item.cached and not item.hit
        assert not pending.exists()

    def no_space(*_):
        raise OSError("no space")

    monkeypatch.setattr(Path, "replace", no_space)
    with store.acquire(("new",), _payload) as item:
        assert not item.cached and item.data == b"1234"
    assert not store._path(("new",)).with_suffix(".pending").exists()
    assert not store.contains(("new",))
    assert store.contains(KEY)


def test_hot_mappings_expire_and_yield_to_local_pressure(tmp_path, monkeypatch):
    from gpu_utilizer.memory.weight_store import HotMappings

    store = WeightStore(tmp_path, SIZE)
    hot = HotMappings()
    now = 1.0
    monkeypatch.setattr(time, "monotonic", lambda: now)
    with hot.borrow(store, KEY, _payload) as first:
        assert not first.hit
    for _ in range(500):
        with hot.borrow(store, KEY, _fail) as item:
            assert item.hit and first.data is item.data
    assert hot.expire() == 1.0
    with hot.borrow(store, ("other",), _payload) as other:
        assert other.cached
    assert not store.contains(KEY)
    now = 2.1
    assert hot.expire() is None
    with pytest.raises(ValueError, match="released"):
        bytes(other.data)
    with pytest.raises(RuntimeError, match="failed"), hot.borrow(store, KEY, _payload):
        raise RuntimeError("failed")
    assert hot.expire() is None
