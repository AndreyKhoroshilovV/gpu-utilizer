"""Memory admission, rollback and graph failure paths without a CUDA runtime."""

import asyncio
import sys
import time
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from gpu_utilizer import memory
from gpu_utilizer.memory import cuda_graphs as graphs
from gpu_utilizer.memory import pool_manager as pools
from gpu_utilizer.memory import residency


@pytest.mark.parametrize("failure", [MemoryError, asyncio.CancelledError])
async def test_partial_pool_start_is_rolled_back_before_retry(monkeypatch, failure):
    manager = pools.MemoryPoolManager([0, 1], enable_defragmentation=False)
    initialize = manager._initialize_gpu_pool

    async def limited(gpu_id):
        if gpu_id:
            raise failure("capacity")
        await initialize(gpu_id)

    monkeypatch.setattr(manager, "_initialize_gpu_pool", limited)
    with pytest.raises(failure, match="capacity"):
        await manager.start()
    assert not manager.is_running
    assert not manager.pools
    assert await manager.allocate(1, "too-early") is None
    monkeypatch.setattr(manager, "_initialize_gpu_pool", initialize)
    await manager.start()
    assert set(manager.pools) == {0, 1}
    await manager.stop()


async def test_fragmentation_thresholds_and_full_pool(monkeypatch):
    manager = pools.MemoryPoolManager([0], 20, 1, False)
    await manager.start()
    pool = manager.pools[0]
    assert not manager._can_allocate_on_gpu(1, 1)
    assert not manager._find_available_blocks(0, 21)
    assert (
        manager._calculate_size_distribution_fragmentation(
            pools.MemoryPool(5, 0, 1, {}, set(), set())
        )
        == 0
    )
    assert await manager.allocate(14, "first")
    assert manager._calculate_size_distribution_fragmentation(pool) == 0.5
    assert await manager.allocate(3, "second")
    assert manager._calculate_size_distribution_fragmentation(pool) == 0.8
    assert await manager.allocate(3, "third")
    assert manager._calculate_contiguity_fragmentation(pool) == 0
    now = time.time()
    monkeypatch.setattr(pools, "time", SimpleNamespace(time=lambda: now))
    for hours, score in [(0, 0), (1, 0.2), (6, 0.5), (24, 0.8)]:
        pool.last_defrag = now - hours * 3600
        assert manager._calculate_access_pattern_fragmentation(pool) == score
    await manager.stop()


async def test_rejected_plan_and_allocator_race_preserve_indexes(monkeypatch):
    manager = pools.MemoryPoolManager([0], 4, 1, False)
    await manager.start()
    pool = manager.pools[0]
    with monkeypatch.context() as patch:
        patch.setattr(manager, "_find_available_blocks", lambda *_: [])
        assert await manager.allocate(1, "blocked") is None
    assert manager.stats["allocation_failures"] == 1
    assert not manager.task_allocations
    first = await manager.allocate(1, "first")
    second = await manager.allocate(1, "second")
    assert first and second
    source = manager.allocations[second]
    assert not manager._create_defragmentation_plan(pool, [(second, source)])
    assert await manager.deallocate(first)
    assert not manager._is_allocation_active(pool.blocks["gpu0_block0"])
    source.allocated_at = None
    assert not manager._is_allocation_active(source)
    (move,) = manager._create_defragmentation_plan(pool, [(second, source)])
    assert not await manager._execute_defrag_move({})
    assert not await manager._execute_defrag_move({**move, "allocation_id": first})
    assert not await manager._execute_defrag_move(
        {**move, "target_block": source.block_id}
    )
    assert await manager._execute_defrag_move(move)
    assert not await manager._execute_defrag_move(move)
    assert source.offset == 0 and manager.allocations[second] is source
    assert len(pool.allocated_blocks) == 1 and len(pool.free_blocks) == 3
    await manager.stop()


async def test_defrag_continues_after_failed_moves_and_backs_off(monkeypatch):
    manager = pools.MemoryPoolManager([0], 8, 1, False)
    await manager.start()
    first = await manager.allocate(3, "hole")
    assert first and await manager.allocate(3, "move")
    assert await manager.deallocate(first)
    for block in manager.pools[0].blocks.values():
        block.allocated_at = None
    original = manager._execute_defrag_move
    attempts = []

    async def move(plan):
        attempts.append(plan)
        if len(attempts) == 1:
            raise MemoryError("busy")
        if len(attempts) == 2:
            return False
        return await original(plan)

    monkeypatch.setattr(manager, "_execute_defrag_move", move)
    await manager._defragment_pool(0)
    assert len(attempts) == 3
    assert manager.pools[0].allocated_blocks == {
        "gpu0_block2",
        "gpu0_block4",
        "gpu0_block5",
    }

    async def backoff(delay):
        assert delay == 600
        await manager.stop()

    monkeypatch.setattr(
        manager, "_defragmentation_check", AsyncMock(side_effect=RuntimeError("busy"))
    )
    monkeypatch.setattr(
        pools,
        "asyncio",
        SimpleNamespace(sleep=backoff, CancelledError=asyncio.CancelledError),
    )
    await manager._defragmentation_loop()
    assert not manager.is_running


def test_invalid_loader_and_partial_offload_evict_damaged_entry(monkeypatch):
    monkeypatch.setattr(residency, "_LOADERS", {})
    with pytest.raises(AttributeError):
        memory.__getattr__("missing_model_type")
    with pytest.raises(ValueError, match="non-negative"):
        residency.gpu_model("bad", memory_mb=-1)
    register = residency.gpu_model("test", memory_mb=1)
    register(lambda _: None)
    with pytest.raises(ValueError, match="Duplicate"):
        register(lambda _: "different")
    manager = residency.ModelManager(8)
    with pytest.raises(ValueError, match="non-negative"):
        manager.get("bad", object, memory_mb=-1)
    manager.get("x", lambda: SimpleNamespace(to=lambda _: None), memory_mb=4, pin=True)
    with pytest.raises(ValueError, match="Pinned"):
        manager.offload("x")
    manager.pin("x", pinned=False)
    with pytest.raises(TypeError, match="return"):
        manager.offload("x")
    assert not manager.entries and manager.used == 0 and manager.evictions == 1


def test_capture_failure_propagates_unrelated_errors_and_tracks_nested_outputs():
    tensor = type("Tensor", (), {"is_cuda": True, "record_stream": Mock()})
    caller = object()
    graphs._record_result(
        SimpleNamespace(Tensor=tensor), {"nested": [(tensor(),)]}, caller
    )
    tensor.record_stream.assert_called_once_with(caller)
    x = Mock()
    x.new_zeros.side_effect = RuntimeError("unrelated device failure")
    with pytest.raises(RuntimeError, match="unrelated"):
        graphs._check_capture_failure(x)


def test_graph_replay_never_retries_partially_submitted_work(monkeypatch):
    monkeypatch.setenv("CUDA_GRAPH_CACHE_SIZE", "-1")
    with pytest.raises(ValueError, match="non-negative"):
        graphs.CudaGraphCache()
    monkeypatch.setenv("CUDA_GRAPH_CACHE_SIZE", "2")
    monkeypatch.setenv("CUDA_GRAPH_CACHE_MB", "8")
    cache = graphs.CudaGraphCache()
    controller = Mock()
    controller.current_stream.return_value.cuda_stream = 5
    controller.stream.return_value = nullcontext()
    controller.memory_reserved.return_value = 0
    controller.memory_snapshot.return_value = []
    torch = SimpleNamespace(Tensor=type("Tensor", (), {}), cuda=controller)
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setattr(graphs, "_compatible", lambda *_: True)
    x = Mock(shape=(2,), dtype="float", nbytes=1)
    x.new_empty.return_value.nbytes = graphs.MIB
    model = Mock(return_value=object())
    model.parameters.return_value = []
    model.buffers.return_value = []
    owner = ("name", "v1", "")
    key = (owner, id(model), (2,), x.dtype, 0, 5)

    def run():
        return cache.run(owner, model, x, enabled=True, device=0, available_mb=8)

    entry = Mock(weights=(), size_mb=1)
    entry.replay.side_effect = RuntimeError("replay broke")
    cache._entries[key] = entry
    with pytest.raises(RuntimeError, match="replay broke"):
        run()
    entry.close.assert_called_once()
    model.assert_not_called()
    assert run() is model.return_value
    model.assert_called_once_with(x)
    for width in [3, 4]:
        cache._reject((owner, id(model), (width,), x.dtype, 0, 5))
    assert key not in cache._unsupported and len(cache._unsupported) == 2
    other = (("other", "v1", ""), *key[1:])
    cache._entries[other] = Mock(size_mb=4)
    changed = Mock(weights=(123,), size_mb=1)
    cache._entries[key] = changed
    run()
    changed.close.assert_called_once()
    assert cache.used() == 4 and len(cache._unsupported) == 1
    manager = residency.ModelManager(8)
    manager.graphs = cache
    assert manager.make_room(3) == 4
    model.return_value = SimpleNamespace(nbytes=1)
    cache._capture(controller, key, model, x, controller.current_stream(), budget=1)
    controller.CUDAGraph.return_value.reset.assert_called_once()
    assert cache.used() == 0
