"""Cross-check memory accounting at the boundaries of real cache operations."""

from contextlib import nullcontext
from unittest.mock import Mock

import pytest

from gpu_utilizer.memory.cuda_graphs import _Capture
from gpu_utilizer.memory.layer_stream import LayerStreamer
from gpu_utilizer.memory.residency import ModelManager
from gpu_utilizer.memory.weight_tensors import WeightTransfer


def _capture(cache, owner, size):
    graph = Mock()
    cache.graphs._entries[(owner, 1, (size,), None, 0, 0)] = _Capture(
        graph, None, None, Mock(), (), size
    )
    return graph


@pytest.mark.parametrize(("need", "expected"), [(1, 2), (2, 2), (3, 5)])
def test_stop_at_first_sufficient_graph(need, expected):
    """Keep the newer capture while the oldest one covers the entire request."""
    cache = ModelManager(8, shared_budget_mb=0, cpu_budget_mb=0)
    owner = ("encoder", "latest", "")
    model = cache.get("encoder", object, pin=True, memory_mb=2)
    old = _capture(cache, owner, 2)
    young = _capture(cache, owner, 3)
    assert cache.used == 7
    assert cache.make_room(need) == expected
    assert cache.used == 7 - expected
    assert cache.get("encoder") is model
    old.reset.assert_called_once()
    assert young.reset.call_count == int(need > 2)


def test_targeted_release_returns_weight_and_graph_bytes():
    """Only the discarded variant's weights and captures leave the device."""
    cache = ModelManager(16, shared_budget_mb=0, cpu_budget_mb=0)
    key = ("encoder", "v1", "fp16")
    cache.get("encoder", object, version="v1", precision="fp16", memory_mb=4)
    other = cache.get("encoder", object, version="v1", precision="fp32", memory_mb=6)
    dropped = _capture(cache, key, 2)
    retained = _capture(cache, ("encoder", "v1", "fp32"), 3)
    before = cache.used
    freed = cache.release_model(key)
    assert freed == before - cache.used == 6
    dropped.reset.assert_called_once()
    retained.reset.assert_not_called()
    assert cache.get("encoder", version="v1", precision="fp32") is other
    assert cache.release_model(key) == 0 and cache.used == 9


@pytest.mark.parametrize(("width", "groups"), [(262_140, 2), (262_143, 3)])
def test_grouping_respects_padding_between_children(width, groups):
    """A four-byte first layer requires twelve padding bytes before the next."""
    torch = pytest.importorskip("torch")
    shell = torch.nn.Sequential(
        torch.nn.Linear(1, 1, bias=False, device="meta"),
        torch.nn.Linear(1, width, bias=False, device="meta"),
        torch.nn.Linear(width, 1, bias=False, device="meta"),
    )
    state = {
        name: torch.ones(p.shape, dtype=torch.float32)
        for name, p in shell.state_dict().items()
    }
    # At width 262140 the first two layers fit exactly in a 1 MiB block.
    # At 262143 they only fit if the alignment gap is forgotten.
    stream = LayerStreamer(
        shell, lambda: nullcontext(state), "cpu", 1, 1, WeightTransfer()
    )
    assert stream(torch.ones(1, 1, dtype=torch.float32)).item() == width
    assert stream.stats["groups"] == groups
    assert stream.stats["peak_weight_bytes"] <= 1024**2


def test_busy_weights_cannot_fund_another_load():
    """Refuse an impossible load before eviction or running the next factory."""
    cache = ModelManager(8, shared_budget_mb=0, cpu_budget_mb=0)
    busy = cache.get("busy", object, memory_mb=6)
    idle = cache.get("idle", object, memory_mb=2)
    loader = Mock(return_value=object())
    entry = cache.entries["busy", "latest", ""]
    entry.readers = 1
    try:
        with pytest.raises(MemoryError):
            cache.get("incoming", loader, memory_mb=3)
        loader.assert_not_called()
        assert cache.used == 8 and cache.evictions == 0
        assert cache.get("busy") is busy and cache.get("idle") is idle
        assert cache.get("fits", object, memory_mb=2) is not None
        assert cache.get("busy") is busy and cache.used == 8
    finally:
        entry.readers -= 1
    assert cache.get("incoming", loader, memory_mb=3) is loader.return_value
    loader.assert_called_once()
    assert cache.used <= 8
