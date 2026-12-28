"""CPU-only checks of reservation accounting, placement and pool maintenance."""

import asyncio
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from gpu_utilizer.memory import MemoryPoolManager, pool_manager
from gpu_utilizer.memory.pool_manager import MemoryBlockState


@pytest.fixture
async def manager():
    pools = MemoryPoolManager(
        [0, 1], pool_size_mb=8, block_size_mb=2, enable_defragmentation=False
    )
    await pools.start()
    try:
        yield pools
    finally:
        await pools.stop()


async def test_multiple_allocations_in_one_clock_tick(manager, monkeypatch):
    monkeypatch.setattr(pool_manager, "time", SimpleNamespace(time=lambda: 100.0))
    first = await manager.allocate(3, "train", gpu_id=0)
    second = await manager.allocate(2, "train", gpu_id=1)
    other = await manager.allocate(1, "infer", gpu_id=0)
    assert first and second and other and first != second

    assert await manager.deallocate(first)
    assert not await manager.deallocate(first)
    assert manager.allocations[second].gpu_id == 1
    assert manager.allocations[other].task_id == "infer"
    snapshot = manager.get_memory_stats()
    assert snapshot["active_tasks"] == snapshot["active_allocations"] == 2
    assert snapshot["free_memory_mb"] == 12
    assert snapshot["allocation_stats"]["bytes_deallocated"] == 3 * 1024**2

    assert await manager.deallocate_task("train") == 1
    assert await manager.deallocate_task("train") == 0
    assert await manager.deallocate_task("infer") == 1
    assert manager.get_memory_stats()["active_tasks"] == 0
    assert manager.stats["allocations"] == manager.stats["deallocations"] == 3
    assert manager.stats["bytes_allocated"] == manager.stats["bytes_deallocated"]


async def test_task_release_returns_all_rounded_blocks_on_both_devices(manager):
    assert await manager.allocate(7, "render", gpu_id=0)
    assert await manager.allocate(3, "render", gpu_id=1)
    assert await manager.allocate(4, "keep", gpu_id=1)
    full = manager.get_memory_stats()
    assert full["total_memory_mb"] == full["allocated_memory_mb"] == 16
    assert full["utilization"] == 1
    assert full["gpu_stats"][0]["fragmentation"] == 0
    assert await manager.deallocate_task("render") == 2
    snapshot = manager.get_memory_stats()
    assert snapshot["gpu_stats"][0]["free_mb"] == 8
    assert snapshot["gpu_stats"][1]["free_mb"] == 4
    assert snapshot["active_allocations"] == snapshot["active_tasks"] == 1
    assert snapshot["utilization"] == 0.25
    assert await manager.allocate(8, "reuse", gpu_id=0)


async def test_requested_gpu_is_strict_but_preference_can_fall_back(manager):
    preferred = await manager.allocate(5, "a", prefer_gpu=1)
    automatic = await manager.allocate(2, "b")
    assert manager.allocations[preferred].gpu_id == 1
    assert manager.allocations[automatic].gpu_id == 0
    assert await manager.allocate(3, "c", gpu_id=1) is None
    assert await manager.allocate(1, "c", gpu_id=9) is None
    fallback = await manager.allocate(6, "c", prefer_gpu=1)
    assert manager.allocations[fallback].gpu_id == 0
    assert await manager.allocate(3, "oversize") is None
    assert manager.stats["allocation_failures"] == 3
    assert manager.get_memory_stats()["free_memory_mb"] == 2


@pytest.mark.parametrize("size", [0, -1])
async def test_nonpositive_requests_leave_pool_unchanged(manager, size):
    assert await manager.allocate(size, "bad", gpu_id=0) is None
    assert manager.stats["allocation_failures"] == 1
    assert manager.get_memory_stats()["free_memory_mb"] == 16
    assert not manager.task_allocations


async def test_contiguous_placement_and_fragmented_fallback(manager):
    # Four equal blocks with a hole at the start and two adjacent free slots at the end.
    handles = [await manager.allocate(2, str(i), gpu_id=0) for i in range(4)]
    handles.sort(key=lambda handle: manager.allocations[handle].offset)
    for index in (0, 2, 3):
        assert await manager.deallocate(handles[index])
    pair = await manager.allocate(4, "pair", gpu_id=0)
    assert manager.allocations[pair].offset == 4 * 1024**2
    assert await manager.deallocate(pair)
    single = await manager.allocate(1, "single", gpu_id=0)
    assert manager.allocations[single].offset == 0
    assert await manager.deallocate(handles[1])
    middle = await manager.allocate(4, "middle", gpu_id=0)
    assert await manager.deallocate(single)
    assert await manager.allocate(4, "split", gpu_id=0)
    assert manager.get_memory_stats()["gpu_stats"][0]["free_blocks"] == 0
    assert await manager.deallocate_task("split") == 1
    assert manager.get_memory_stats()["gpu_stats"][0]["free_blocks"] == 2
    assert await manager.deallocate(middle)


async def test_compaction_preserves_ownership_offsets_and_recent_blocks(
    manager, monkeypatch
):
    now = 100.0
    monkeypatch.setattr(pool_manager, "time", SimpleNamespace(time=lambda: now))
    hole = await manager.allocate(2, "hole", gpu_id=0)
    movable = await manager.allocate(4, "old", gpu_id=0)
    other = await manager.allocate(2, "other", gpu_id=1)
    now += 360
    recent = await manager.allocate(2, "recent", gpu_id=0)
    recent_offset = manager.allocations[recent].offset
    assert await manager.deallocate(hole)
    await manager._defragment_pool(0)
    pool = manager.pools[0]
    assert manager.allocations[other].gpu_id == 1
    assert manager.allocations[recent].offset == recent_offset
    assert pool.blocks["gpu0_block0"].task_id == "old"
    assert pool.last_defrag == now
    assert len({b.offset for b in pool.blocks.values()}) == 4
    for name, block in pool.blocks.items():
        assert name == block.block_id
        assert (name in pool.free_blocks) == (block.state is MemoryBlockState.FREE)
        assert (name in pool.allocated_blocks) == (
            block.state is MemoryBlockState.ALLOCATED
        )
    assert await manager.deallocate(movable)
    assert manager.get_memory_stats()["gpu_stats"][0]["free_mb"] == 6
    assert await manager.deallocate(recent)
    assert manager.get_memory_stats()["gpu_stats"][0]["free_mb"] == 8


async def test_defragmentation_runs_only_for_scattered_space(manager):
    assert await manager.allocate(2, "a", gpu_id=0)
    assert await manager.allocate(2, "b", gpu_id=0)
    assert await manager.deallocate_task("a") == 1
    devices = manager.get_memory_stats()["gpu_stats"]
    assert devices[0]["fragmentation"] > manager.defrag_threshold
    assert devices[1]["fragmentation"] == 0
    await manager._defragmentation_check()
    assert manager.pools[0].last_defrag is not None
    assert manager.pools[1].last_defrag is None
    assert manager.stats["defragmentations"] == 1


async def test_start_stop_and_restart_with_live_allocations(monkeypatch):
    # Reserving logical blocks never requires or retains a driver's NVML session.
    init = MagicMock()
    monkeypatch.setattr("pynvml.nvmlInit", init)
    pools = MemoryPoolManager([0], pool_size_mb=4, block_size_mb=2)
    assert await pools.allocate(1, "early") is None
    await pools.start()
    background = pools.defrag_task
    try:
        await asyncio.sleep(0)
        handle = await pools.allocate(3, "live")
        assert handle is not None
        await pools.start()
        assert pools.defrag_task is background
        assert pools.get_memory_stats()["active_allocations"] == 1
    finally:
        await pools.stop()
    assert background is not None and background.done()
    init.assert_not_called()
    await pools.stop()
    assert not pools.pools and not pools.allocations and not pools.task_allocations
    await pools.start()
    try:
        assert not await pools.deallocate(handle)
        assert pools.get_memory_stats()["free_memory_mb"] == 4
    finally:
        await pools.stop()


@pytest.mark.parametrize("mode", ["absent", "working", "oom"])
async def test_optional_warmup_never_consumes_pool_capacity(monkeypatch, mode, caplog):
    cp = MagicMock()
    monkeypatch.setattr(pool_manager, "CUPY_AVAILABLE", mode != "absent")
    monkeypatch.setattr(pool_manager, "import_module", lambda name: cp)
    if mode == "oom":
        cp.cuda.alloc.side_effect = MemoryError("warmup OOM")
    pools = MemoryPoolManager(
        [2],
        pool_size_mb=6,
        block_size_mb=2,
        enable_defragmentation=False,
        warmup_pools=True,
    )
    await pools.start()
    try:
        if mode == "absent":
            cp.cuda.Device.assert_not_called()
            assert "skipping memory warmup" in caplog.text
        else:
            cp.cuda.Device.assert_called_once_with(2)
            cp.cuda.alloc.assert_called_once_with(6 * 1024**2)
            cp.cuda.Device.return_value.__exit__.assert_called_once()
            if mode == "oom":
                assert "warmup OOM" in caplog.text
        assert await pools.allocate(6, "test", gpu_id=2)
    finally:
        await pools.stop()
