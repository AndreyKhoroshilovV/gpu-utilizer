"""Verify that cached weights keep no live aliases to shared file mappings."""

import mmap
import os

import msgpack
import pytest

from gpu_utilizer.memory.weight_tensors import WeightTransfer, pack_weights


@pytest.fixture
def torch():
    return pytest.importorskip("torch")


def test_cpu_private_and_shared_roundtrip(torch, tmp_path):
    source = {
        "flag": torch.tensor(True),
        "empty": torch.empty((0, 3)),
        "weight": torch.arange(20, dtype=torch.bfloat16).reshape(4, 5).t(),
        "bias": torch.tensor(1.25, requires_grad=True),
        "steps": torch.arange(9)[2:3:3],
        "value": torch.tensor([2 + 3j]).conj(),
    }
    meta, chunks = pack_weights(source)
    assert all(chunk.readonly for chunk in chunks)
    path = tmp_path / "weights"
    path.write_bytes(b"?" + b"".join(chunks))
    transfer = WeightTransfer(2)
    first = transfer.copy(source, "cpu")
    with path.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
        with memoryview(mm)[1:] as data:
            second = transfer.unpack(meta, data, "cpu")
    path.unlink()
    assert transfer.pinned_bytes == 0
    for key, expected in source.items():
        for result in (first, second):
            assert torch.equal(result[key], expected)
            assert result[key].dtype == expected.dtype
            assert not result[key].requires_grad
    first["weight"].zero_()
    assert second["weight"].sum() == source["weight"].sum() == 190
    second["weight"].zero_()
    assert source["weight"].sum() == 190


def test_bad_input_and_empty_state(torch):
    with pytest.raises(ValueError, match="staging_mb"):
        WeightTransfer(-1)
    with pytest.raises(TypeError, match="dense CPU"):
        pack_weights({"sparse": torch.ones(3).to_sparse()})
    for value in (None, torch.empty(2, device="meta")):
        with pytest.raises(TypeError, match="dense CPU"):
            WeightTransfer().copy({"x": value}, "cpu")
    transfer = WeightTransfer()
    meta, chunks = pack_weights({})
    assert not chunks and transfer.unpack(meta, memoryview(b""), "cpu") == {}
    with pytest.raises(ValueError, match="device"):
        transfer.copy({}, "meta")


def test_uncached_chunks_are_independent_and_match_the_layout(torch):
    source = {"a": torch.arange(5), "b": torch.tensor(False)}
    meta, chunks = pack_weights(source)
    transfer = WeightTransfer()
    copied = transfer.unpack_parts(meta, chunks, "cpu")
    assert torch.equal(source["a"], copied["a"]) and not copied["b"].item()
    copied["a"].zero_()
    assert source["a"].sum() == 10
    for bad in (chunks[::-1], [*chunks, memoryview(b"")], chunks[:1]):
        with pytest.raises(ValueError):
            transfer.unpack_parts(meta, bad, "cpu")


def test_layout_validated_before_allocation(torch, tmp_path):
    row = ["x", "int32", [1]]
    path = tmp_path / "bad"
    path.write_bytes(b"1234")
    errors = []
    with path.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
        for rows in (
            [row, row],
            [row[:2]],
            [["x", "int32", [-1]]],
            [["x", "int32", [2**42, 2**42, 0]]],
            [["x", "unknown", []]],
            [["x", "int32", [True]]],
            [["x", "float64", []]],
            [["x", "int8", []]],
        ):
            meta = msgpack.packb([1, rows])
            with pytest.raises(ValueError) as error:
                WeightTransfer().unpack(meta, memoryview(mm), "cpu")
            errors.append(error)
    # Even retained tracebacks must allow the mapping to close.
    assert len(errors) == 8


@pytest.mark.skipif(
    os.getenv("GPU_UTILIZER_TEST_CUDA") != "1", reason="opt-in CUDA test"
)
def test_cuda_buffer_reuse_and_fallback(torch, monkeypatch):
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    source = {
        "scalar": torch.tensor(True),
        "large": torch.arange(600_001, dtype=torch.int32),
        "small": torch.arange(7, dtype=torch.bfloat16),
    }
    meta, chunks = pack_weights(source)
    data = memoryview(b"".join(chunks))
    transfer = WeightTransfer(1)
    with torch.cuda.stream(torch.cuda.Stream()):
        first = transfer.unpack(meta, data, "cuda:0")
    slots = [slot.data_ptr() for slot in transfer._slots]
    assert len(slots) == 2 and all(slot.is_pinned() for slot in transfer._slots)
    assert transfer.pinned_bytes == 1024**2
    second = transfer.copy(source, "cuda:0")
    assert slots == [slot.data_ptr() for slot in transfer._slots]
    third = WeightTransfer(0).unpack(meta, data, "cuda:0")
    empty = torch.empty

    def deny_pin(*args, **kwargs):
        if kwargs.get("pin_memory"):
            raise RuntimeError("Insufficient pin budget")
        return empty(*args, **kwargs)

    monkeypatch.setattr(torch, "empty", deny_pin)
    fallback = WeightTransfer(1)
    fourth = fallback.unpack(meta, data, "cuda:0")
    assert fallback.pinned_bytes == 0
    data.release()
    for weights in (first, second, third, fourth):
        for name, result in weights.items():
            assert result.is_cuda
            assert torch.equal(result.cpu(), source[name])


@pytest.mark.skipif(
    os.getenv("GPU_UTILIZER_TEST_CUDA") != "1", reason="opt-in CUDA test"
)
def test_cuda_coalesced_blocks_alignment_and_fragmentation(torch, monkeypatch):
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    # Padding after the byte tensor fills the first slot exactly. The next
    # tensor has to start on the second slot and remain complex128-aligned.
    slot = 512 * 1024
    source = {
        "bytes": torch.ones(slot - 1, dtype=torch.uint8),
        "complex": torch.tensor(1 + 2j, dtype=torch.complex128),
        "flags": torch.tensor([True, False]),
        "empty": torch.empty((0, 3)),
        "large": torch.arange(slot + 64, dtype=torch.int32),
        "tail": torch.tensor(7),
    }
    meta, chunks = pack_weights(source)
    transfer = WeightTransfer(1)
    monkeypatch.setattr("gpu_utilizer.memory.weight_tensors._BLOCK", slot + 32)
    copies = []
    original = torch.Tensor.copy_

    def count_copy(dest, *args, **kwargs):
        copies.append(dest.nbytes)
        return original(dest, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "copy_", count_copy)
    result = transfer.unpack(meta, memoryview(b"".join(chunks)), "cuda:0")
    assert copies == [slot, 18, slot, slot, slot, slot, 256, 8]
    assert result["complex"].data_ptr() == result["bytes"].data_ptr() + slot
    assert result["large"].untyped_storage().nbytes() == source["large"].nbytes
    assert all(t.data_ptr() % 16 == 0 for t in result.values())
    empty = torch.empty

    def fragmented(size, **kwargs):
        if size == slot + 18:
            raise torch.cuda.OutOfMemoryError("Fragmented allocator")
        return empty(size, **kwargs)

    monkeypatch.setattr(torch, "empty", fragmented)
    fallback = transfer.unpack_parts(meta, chunks, "cuda:0")
    assert fallback["bytes"].untyped_storage().nbytes() == slot - 1
    for name, expected in source.items():
        assert torch.equal(result[name].cpu(), expected)
        assert torch.equal(fallback[name].cpu(), expected)
