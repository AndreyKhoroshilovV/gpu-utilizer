"""Layer scheduling, weight leases and model reuse without a CUDA runtime."""

import json
from contextlib import contextmanager, nullcontext
from types import SimpleNamespace

import pytest

from gpu_utilizer.memory.immutable import InferenceWeights, WeightSpec
from gpu_utilizer.memory.layer_stream import LayerStreamer
from gpu_utilizer.memory.streaming import MappedLayers, StreamedModel
from gpu_utilizer.memory.weight_store import WeightView
from gpu_utilizer.memory.weight_tensors import WeightTransfer, pack_weights


@pytest.fixture
def torch():
    return pytest.importorskip("torch")


def _net(torch, device, width=4):
    return torch.nn.Sequential(
        *(torch.nn.Linear(width, width, bias=False, device=device) for _ in range(3))
    ).eval()


def test_invalid_shell_and_input_fail_before_borrowing_weights(torch):
    def build(module, window=1, device="cpu"):
        return LayerStreamer(
            module,
            lambda: pytest.fail("unexpected borrow"),
            device,
            window,
            1,
            WeightTransfer(),
        )

    shell = _net(torch, "meta")
    with pytest.raises(ValueError, match="window_mb"):
        build(shell, window=True)
    with pytest.raises(ValueError, match="CPU or CUDA"):
        build(shell, device="meta")
    with pytest.raises(TypeError, match="single tensor"):
        build(shell)(torch.zeros(4, device="meta"))
    shell.register_buffer("outside", torch.empty(1, device="meta"))
    with pytest.raises(ValueError, match="direct children"):
        build(shell)
    with pytest.raises(TypeError, match="Missing layer"):
        build(torch.nn.Sequential(None))


def test_invalid_input_weights_and_group_outputs_reset_the_shell(torch):
    class Pair(torch.nn.Linear):
        def forward(self, x):
            return x, x

    state = _net(torch, "cpu").state_dict()
    shell = _net(torch, "meta")
    shell[2] = Pair(4, 4, bias=False, device="meta")
    streamer = LayerStreamer(
        shell, lambda: nullcontext(state), "cpu", 2, 1, WeightTransfer()
    )
    with pytest.raises(TypeError, match="dense CPU weight"):
        streamer.validate({**state, "1.weight": state["1.weight"].to_sparse()})
    with pytest.raises(TypeError, match="one tensor"):
        streamer(torch.ones(1, 4))
    assert all(tensor.is_meta for tensor in shell.parameters())
    assert "elapsed_ms" not in streamer.stats


def test_mapped_slices_remain_private_and_survive_an_invalid_range(torch):
    weights = {"a": torch.arange(5), "b": torch.arange(2, dtype=torch.float32)}
    metadata, parts = pack_weights(weights)
    view = WeightView(metadata, memoryview(b""), False, False, parts)
    source = MappedLayers(view)
    assert len(source) == 2 and list(source) == ["a", "b"]
    assert source.describe("b") == ((2,), 8)
    source["b"].zero_()
    torch.testing.assert_close(source["b"], weights["b"])
    # The byte count still matches the index, but individual ranges do not.
    parts.reverse()
    with pytest.raises(ValueError, match="tensor range"):
        source.upload(["a", "b"], WeightTransfer(), "cpu")
    parts.reverse()
    torch.testing.assert_close(source["a"], weights["a"])


@pytest.mark.integration
@pytest.mark.parametrize("cache", ["disabled", "private", "shared"])
def test_streamed_model_uses_the_right_host_source_and_releases_leases(
    torch, tmp_path, cache
):
    reference = _net(torch, "cpu")
    calls = []

    def load(_ctx):
        calls.append("load")
        return reference.state_dict()

    manager = InferenceWeights(str(tmp_path), 1 if cache == "shared" else 0, 0)
    spec = WeightSpec(lambda _: _net(torch, "meta"), load, "revision", 2, 1)

    def build():
        return StreamedModel(
            manager, spec, ("test", "v1", ""), None, "cpu", cache != "disabled"
        )

    try:
        model = build()
        model.reserve_window = lambda: calls.append("reserve")
        x = torch.arange(4, dtype=torch.float32).reshape(1, 4)
        for _ in range(2):
            torch.testing.assert_close(model(x), reference(x))
        assert calls == (
            ["reserve", "load"] * 2
            if cache == "disabled"
            else ["load", "reserve", "reserve"]
        )
        assert json.loads(json.dumps(model.stats))["groups"] == 2
        if cache == "shared":
            manager.mappings.close()
            restored = build()
            assert restored.hit
            torch.testing.assert_close(restored(x), reference(x))
            assert calls.count("load") == 1
    finally:
        manager.mappings.close()


def test_shared_stream_rejects_an_oversized_host_copy(torch, tmp_path):
    manager = InferenceWeights(str(tmp_path), 1, 0)
    spec = WeightSpec(
        lambda _: _net(torch, "meta", 512),
        lambda _: _net(torch, "cpu", 512).state_dict(),
        "big",
        1,
    )
    try:
        with pytest.raises(ValueError, match="MODEL_SHARED_CACHE_MB"):
            StreamedModel(manager, spec, ("big", "v1", ""), None, "cpu", True)
    finally:
        manager.mappings.close()


def test_tuning_is_bounded_by_shape_and_stops_sampling_once_ready(torch):
    reference = _net(torch, "cpu")
    manager = InferenceWeights(None, 0, 0)
    spec = WeightSpec(
        lambda _: _net(torch, "meta"), lambda _: reference.state_dict(), "auto", 2
    )
    model = StreamedModel(manager, spec, ("small", "v1", ""), None, "cpu", True)
    for batch in range(1, 17):
        model(torch.ones(batch, 4))
    for _ in range(7):
        model(torch.ones(1, 4))
    assert not model.stats["tuning"]
    assert model.stats["selected_block_mb"] in (1, 2)
    assert model.stats["block_mb"] == model.stats["selected_block_mb"]
    model(torch.ones(17, 4))
    assert model.stats["tuning"] and model.stats["selected_block_mb"] is None
    assert [key[0][0] for key in model.tuners] == [*range(3, 17), 1, 17]


class _Event:
    def __init__(self, clock):
        self.clock = clock
        self.at = 0

    def record(self, stream):
        self.at = max(stream.at, self.clock.host)

    def synchronize(self):
        self.clock.host = max(self.clock.host, self.at)

    def elapsed_time(self, other):
        assert self.clock.host >= other.at
        return other.at - self.at


class _Stream:
    def __init__(self, clock, device):
        self.clock, self.device = clock, device
        self.at = self.syncs = 0

    def wait_event(self, other):
        self.at = max(self.at, other.at)

    wait_stream = wait_event

    def synchronize(self):
        self.clock.host = max(self.clock.host, self.at)
        self.syncs += 1


class _Clock:
    """Separate compute and copy clocks. Host waits advance subsequent copies."""

    def __init__(self, device):
        self.host = 0
        self.compute = _Stream(self, device)
        self.copy = _Stream(self, device)
        self.capturing = False
        self.active = self.compute
        # Exercise a stream pool returning the compute stream on the first try.
        self.available = iter([self.compute, self.copy])

    def current_stream(self, device):
        return self.compute

    def is_current_stream_capturing(self):
        return self.capturing

    def device(self, device):
        return nullcontext()

    def Stream(self, device):
        return next(self.available)

    def Event(self, *, enable_timing):
        assert enable_timing
        return _Event(self)

    @contextmanager
    def stream(self, stream):
        self.active = stream
        try:
            yield
        finally:
            self.active = self.compute


@pytest.mark.parametrize("window", [1, 2, 3])
def test_scheduled_copies_obey_live_window_and_measure_only_overlap(torch, window):
    class Input(torch.Tensor):
        # Route through the two-stream scheduler. All tensor storage stays on CPU.
        is_cuda = True

    x = torch.ones(1, 512).as_subclass(Input)
    clock = _Clock(x.device)
    reference = _net(torch, "cpu", 512)
    state = reference.state_dict()
    allocations = []
    fail = False

    class TimedTransfer(WeightTransfer):
        def copy(self, weights, device):
            assert clock.active is clock.copy
            assert sum(bool(group) for group in allocations) < min(window, 2)
            begin, end = _Event(clock), _Event(clock)
            begin.record(clock.copy)
            copied = super().copy(weights, device)
            clock.copy.at = begin.at + 2
            end.record(clock.copy)
            end.synchronize()
            assert self._timings is not None
            self._timings.append((begin, end))
            allocations.append(copied)
            return copied

    def launch(*args, **kwargs):
        assert clock.active is clock.compute
        assert clock.compute.at >= clock.copy.at
        clock.compute.at += 5
        if fail:
            raise RuntimeError("launch failed")
        return torch.func.functional_call(*args, **kwargs)

    backend = SimpleNamespace(
        Tensor=torch.Tensor,
        strided=torch.strided,
        nn=torch.nn,
        cuda=clock,
        inference_mode=torch.inference_mode,
        func=SimpleNamespace(functional_call=launch),
    )
    shell = _net(torch, "meta", 512)
    stream = LayerStreamer(
        shell, lambda: nullcontext(state), "cpu", window, 1, TimedTransfer()
    )
    clock.capturing = True
    with pytest.raises(RuntimeError, match="eager inference"):
        stream._run(backend, x)
    assert not allocations
    clock.capturing = False
    y = stream._run(backend, x)
    torch.testing.assert_close(y, reference(x))
    assert stream.stats["peak_weight_bytes"] == min(window, 2) * 1024**2
    assert stream.stats["serial_fallbacks"] == (2 if window == 1 else 0)
    assert stream.stats["transfer_ms"] == 6 and stream.stats["compute_ms"] == 15
    assert stream.stats["overlap_ms"] == (0 if window == 1 else 4)
    assert not any(allocations) and clock.compute.syncs == 1
    fail = True
    with pytest.raises(RuntimeError, match="launch failed"):
        stream._run(backend, x)
    assert not any(allocations) and clock.compute.syncs == 2
    assert all(t.is_meta for t in shell.parameters())
