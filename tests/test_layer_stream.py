"""Functional parity, residency limits and CUDA overlap of streamed layers."""

import os
from collections import OrderedDict
from collections.abc import Mapping
from contextlib import nullcontext

import pytest

from gpu_utilizer.memory.layer_stream import LayerStreamer, _overlap
from gpu_utilizer.memory.weight_tensors import WeightTransfer


@pytest.fixture
def torch():
    return pytest.importorskip("torch")


def _net(torch, device):
    with torch.device(device):
        return torch.nn.Sequential(
            OrderedDict(
                left=torch.nn.Linear(512, 512, bias=False),
                relu=torch.nn.ReLU(),
                middle=torch.nn.Linear(512, 512, bias=False),
                right=torch.nn.Linear(512, 512, bias=False),
            )
        ).eval()


def test_streamed_sequential_matches_reference_and_regroups(torch):
    reference = _net(torch, "cpu")
    shell = _net(torch, "meta")
    state = reference.state_dict()
    stream = LayerStreamer(
        shell, lambda: nullcontext(state), "cpu", 3, 1, WeightTransfer()
    )
    x = torch.randn(4, 512)
    torch.testing.assert_close(stream(x), reference(x))
    assert stream.stats["groups"] == 3
    assert stream.stats["peak_weight_bytes"] == 1024**2
    assert stream.stats["elapsed_ms"] > 0
    assert stream.stats["overlap_ms"] is None
    stream.block_mb = 3
    torch.testing.assert_close(stream(x), reference(x))
    assert stream.stats["groups"] == 2
    assert all(t.is_meta for t in shell.parameters())
    with pytest.raises(ValueError, match="block_mb"):
        stream.block_mb = 0


def test_validate_all_layers_before_any_copy(torch):
    state = _net(torch, "cpu").state_dict()

    class Source(Mapping):
        def __init__(self):
            self.uploads = []
            self.sizes = {}

        def __iter__(self):
            return iter(state)

        def __len__(self):
            return len(state)

        def __getitem__(self, _name):
            raise AssertionError("A mapped source must stay lazy")

        def describe(self, name):
            value = state[name]
            return value.shape, self.sizes.get(name, value.nbytes)

        def upload(self, names, transfer, device):
            self.uploads.append(tuple(names))
            return transfer.copy({k: state[k] for k in names}, device)

    source = Source()
    stream = LayerStreamer(
        _net(torch, "meta"), lambda: nullcontext(source), "cpu", 2, 1, WeightTransfer()
    )
    x = torch.randn(4, 512)
    source.sizes["right.weight"] = 3 * 1024**2
    with pytest.raises(ValueError, match="right.*window_mb=2"):
        stream(x)
    source.sizes.clear()
    saved = state.pop("right.weight")
    with pytest.raises(ValueError, match="keys"):
        stream(x)
    state["right.weight"] = saved[0]
    with pytest.raises(ValueError, match="right.weight"):
        stream(x)
    assert not source.uploads
    state["right.weight"] = saved
    assert stream(x).shape == x.shape
    assert source.uploads == [(name,) for name in state]


def test_reject_unsupported_children_and_weight_alias(torch):
    def build(module):
        return LayerStreamer(
            module,
            lambda: nullcontext(_net(torch, "cpu").state_dict()),
            "cpu",
            2,
            1,
            WeightTransfer(),
        )

    with pytest.raises(TypeError, match="Sequential"):
        build(torch.nn.Linear(2, 2))
    with pytest.raises(ValueError, match="meta"):
        build(_net(torch, "cpu"))
    shell = _net(torch, "meta")
    shell.middle.weight = shell.left.weight
    with pytest.raises(ValueError, match="tied"):
        build(shell)
    shell = _net(torch, "meta")
    shell.middle.register_buffer("aux", torch.empty(1, device="meta"), persistent=False)
    with pytest.raises(ValueError, match="non-persistent"):
        build(shell)
    with pytest.raises(ValueError, match="two weighted"):
        build(torch.nn.Sequential(torch.nn.ReLU()))

    class Alias(torch.nn.Linear):
        def forward(self, _x):
            return self.weight[:1]

    shell = _net(torch, "meta")
    shell.right = Alias(512, 512, bias=False, device="meta")
    with pytest.raises(ValueError, match="alias"):
        build(shell)(torch.randn(1, 512))
    assert all(t.is_meta for t in shell.parameters())


def test_event_intersection_never_counts_cpu_gaps():
    assert _overlap([(0, 1), (3, 8), (9, 11)], [(1, 4), (7, 10)]) == 3
    assert _overlap([], [(0, 4)]) == 0


@pytest.mark.skipif(
    os.getenv("GPU_UTILIZER_TEST_CUDA") != "1", reason="opt-in CUDA test"
)
def test_gpu_window_and_serial_fallback(torch):
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    state = _net(torch, "cpu").state_dict()
    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
        x = torch.rand(256, 512, device="cuda")
        reference = _net(torch, "cpu").cuda()
        reference.load_state_dict(state)
        reference(x)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        baseline = torch.cuda.memory_allocated()
        expected = reference(x)
        # Include the driver's transient matmul workspace and live activations.
        workspace = torch.cuda.max_memory_allocated() - baseline
        del reference
        for window in (2, 1):
            shell = _net(torch, "meta")
            stream = LayerStreamer(
                shell,
                lambda: nullcontext(state),
                "cuda:0",
                window,
                1,
                WeightTransfer(2),
            )
            # Per-stream CUDA library workspaces are allocated on first use.
            torch.testing.assert_close(stream(x), expected)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            before = torch.cuda.memory_allocated()
            result = stream(x)
            peak = torch.cuda.max_memory_allocated() - before
            assert torch.cuda.current_stream().query()
            assert peak <= window * 1024**2 + workspace
            torch.testing.assert_close(result, expected)
            assert stream.stats["peak_weight_bytes"] == window * 1024**2
            assert stream.stats["total_weight_bytes"] == 3 * 1024**2
            assert stream.stats["serial_fallbacks"] == (2 if window == 1 else 0)
            assert stream._stream != torch.cuda.current_stream()
            assert (
                0
                <= stream.stats["overlap_ms"]
                <= min(stream.stats["compute_ms"], stream.stats["transfer_ms"])
            )
            if window == 1:
                assert stream.stats["overlap_ms"] == 0
            assert all(t.is_meta for t in shell.parameters())
            del result
