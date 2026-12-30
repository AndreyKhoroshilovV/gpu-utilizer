"""GPU Memory Pool Manager for efficient memory allocation."""

import asyncio
import logging
import threading
import time
from dataclasses import dataclass
from enum import Enum
from importlib import import_module
from importlib.util import find_spec
from typing import Any, Dict, List, Optional, Set
from uuid import uuid4

CUPY_AVAILABLE = find_spec("cupy") is not None


logger = logging.getLogger(__name__)


class MemoryBlockState(Enum):
    """Memory block state."""

    FREE = "free"
    ALLOCATED = "allocated"
    RESERVED = "reserved"


@dataclass
class MemoryBlock:
    """Memory block descriptor."""

    block_id: str
    gpu_id: int
    size: int  # Size in bytes
    offset: int  # Offset from pool start
    state: MemoryBlockState
    allocated_at: Optional[float] = None
    last_used: Optional[float] = None
    task_id: Optional[str] = None
    # GPU memory pointer (implementation specific)
    ptr: Optional[Any] = None


@dataclass
class _Allocation:
    """All blocks owned by a single request, in allocation order."""

    blocks: List[MemoryBlock]
    requested_bytes: int


@dataclass
class MemoryPool:
    """Memory pool for a specific GPU."""

    gpu_id: int
    total_size: int  # Total pool size in bytes
    block_size: int  # Block size in bytes
    blocks: Dict[str, MemoryBlock]
    free_blocks: Set[str]  # Block IDs of free blocks
    allocated_blocks: Set[str]  # Block IDs of allocated blocks
    fragmentation_score: float = 0.0
    last_defrag: Optional[float] = None


class MemoryPoolManager:
    """GPU Memory Pool Manager with hot-switching support."""

    def __init__(
        self,
        gpu_ids: List[int],
        pool_size_mb: int = 4096,
        block_size_mb: int = 256,
        enable_defragmentation: bool = True,
        defrag_threshold: float = 0.3,
        warmup_pools: bool = False,
    ):
        """Initialize memory pool manager.

        Args:
            gpu_ids: List of GPU IDs to manage
            pool_size_mb: Pool size per GPU in MB
            block_size_mb: Block size in MB
            enable_defragmentation: Enable background defragmentation
            defrag_threshold: Fragmentation threshold for triggering defrag
            warmup_pools: Pre-allocate pools on startup
        """
        self.gpu_ids = gpu_ids
        self.pool_size = pool_size_mb * 1024 * 1024  # Convert to bytes
        self.block_size = block_size_mb * 1024 * 1024  # Convert to bytes
        self.enable_defragmentation = enable_defragmentation
        self.defrag_threshold = defrag_threshold
        self.warmup_pools = warmup_pools

        # Memory pools per GPU
        self.pools: Dict[int, MemoryPool] = {}

        # Allocation tracking
        self._allocations: Dict[str, _Allocation] = {}
        self.task_allocations: Dict[str, List[str]] = {}  # task_id -> allocation_ids

        # Statistics
        self.stats = {
            "allocations": 0,
            "deallocations": 0,
            "allocation_failures": 0,
            "defragmentations": 0,
            "bytes_allocated": 0,
            "bytes_deallocated": 0,
        }

        # Background tasks
        self.is_running = False
        self.defrag_task: Optional[asyncio.Task] = None

        # Thread safety
        self._lock = threading.RLock()

    @property
    def allocations(self) -> Dict[str, MemoryBlock]:
        """Return the primary block for each live allocation."""
        with self._lock:
            return {
                key: allocation.blocks[0]
                for key, allocation in self._allocations.items()
            }

    async def start(self) -> None:
        """Start the memory pool manager."""
        if self.is_running:
            logger.warning("Memory pool manager is already running")
            return

        logger.info("Starting Memory Pool Manager")

        try:
            # Initialize pools
            await self._initialize_pools()

            self.is_running = True

            # Start background defragmentation if enabled
            if self.enable_defragmentation:
                self.defrag_task = asyncio.create_task(self._defragmentation_loop())

            logger.info("Memory Pool Manager started successfully")

        except (Exception, asyncio.CancelledError) as e:
            self.is_running = False
            await self._cleanup_pools()
            logger.error("Failed to start memory pool manager: %s", e)
            raise

    async def stop(self) -> None:
        """Stop the memory pool manager."""
        if not self.is_running:
            return

        logger.info("Stopping Memory Pool Manager")
        self.is_running = False

        # Stop background tasks
        if self.defrag_task:
            self.defrag_task.cancel()
            try:
                await self.defrag_task
            except asyncio.CancelledError:
                pass

        # Clean up pools
        await self._cleanup_pools()

        logger.info("Memory Pool Manager stopped")

    async def _initialize_pools(self) -> None:
        """Initialize memory pools for all GPUs."""
        for gpu_id in self.gpu_ids:
            try:
                await self._initialize_gpu_pool(gpu_id)
                logger.info("Initialized memory pool for GPU %s", gpu_id)
            except Exception as e:
                logger.error("Failed to initialize pool for GPU %s: %s", gpu_id, e)
                raise

    async def _initialize_gpu_pool(self, gpu_id: int) -> None:
        """Initialize memory pool for a specific GPU."""
        with self._lock:
            # Calculate number of blocks
            num_blocks = self.pool_size // self.block_size

            # Create pool structure
            pool = MemoryPool(
                gpu_id=gpu_id,
                total_size=self.pool_size,
                block_size=self.block_size,
                blocks={},
                free_blocks=set(),
                allocated_blocks=set(),
            )

            # Create memory blocks
            for i in range(num_blocks):
                block_id = f"gpu{gpu_id}_block{i}"
                block = MemoryBlock(
                    block_id=block_id,
                    gpu_id=gpu_id,
                    size=self.block_size,
                    offset=i * self.block_size,
                    state=MemoryBlockState.FREE,
                )

                pool.blocks[block_id] = block
                pool.free_blocks.add(block_id)

            self.pools[gpu_id] = pool

            # Pre-allocate GPU memory if warmup is enabled
            if self.warmup_pools:
                await self._warmup_pool(gpu_id)

    async def _warmup_pool(self, gpu_id: int) -> None:
        """Pre-allocate GPU memory for warmup."""
        if not CUPY_AVAILABLE:
            logger.warning("CuPy not available, skipping memory warmup")
            return

        try:
            cp = import_module("cupy")

            # Set GPU context
            with cp.cuda.Device(gpu_id):
                pool = self.pools[gpu_id]

                # Allocate and immediately free one large block to warm up allocator
                _warmup_ptr = cp.cuda.alloc(pool.total_size)
                del _warmup_ptr

                logger.info(
                    "Warmed up %sMB on GPU %s", pool.total_size // (1024 * 1024), gpu_id
                )

        except (ImportError, MemoryError, RuntimeError, OSError, ValueError) as e:
            logger.warning("Failed to warm up memory pool for GPU %s: %s", gpu_id, e)

    async def allocate(
        self,
        size_mb: int,
        task_id: str,
        gpu_id: Optional[int] = None,
        prefer_gpu: Optional[int] = None,
    ) -> Optional[str]:
        """Allocate memory from pool.

        Args:
            size_mb: Size in MB
            task_id: Task ID requesting memory
            gpu_id: Specific GPU ID (if None, auto-select)
            prefer_gpu: Preferred GPU ID (fallback to others if needed)

        Returns:
            Allocation ID or None if allocation failed
        """
        size_bytes = size_mb * 1024 * 1024

        with self._lock:
            if size_bytes <= 0:
                self.stats["allocation_failures"] += 1
                return None

            # Determine target GPU
            target_gpu = self._select_gpu_for_allocation(size_bytes, gpu_id, prefer_gpu)

            if target_gpu is None:
                logger.warning("No suitable GPU found for %sMB allocation", size_mb)
                self.stats["allocation_failures"] += 1
                return None

            # Find available blocks
            blocks_needed = self._calculate_blocks_needed(size_bytes)
            available_blocks = self._find_available_blocks(target_gpu, blocks_needed)

            if not available_blocks:
                logger.warning(
                    "Not enough free blocks on GPU %s for %sMB", target_gpu, size_mb
                )
                self.stats["allocation_failures"] += 1
                return None

            # Allocate blocks
            allocation_id = f"alloc_{task_id}_{uuid4().hex}"

            pool = self.pools[target_gpu]
            allocated_blocks = []
            now = time.time()

            for block_id in available_blocks[:blocks_needed]:
                block = pool.blocks[block_id]
                block.state = MemoryBlockState.ALLOCATED
                block.allocated_at = now
                block.last_used = now
                block.task_id = task_id

                pool.free_blocks.discard(block_id)
                pool.allocated_blocks.add(block_id)
                allocated_blocks.append(block)

            self._allocations[allocation_id] = _Allocation(allocated_blocks, size_bytes)
            self.task_allocations.setdefault(task_id, []).append(allocation_id)

            # Update statistics
            self.stats["allocations"] += 1
            self.stats["bytes_allocated"] += size_bytes

            logger.debug(
                "Allocated %sMB (%s blocks) on GPU %s for task %s",
                size_mb,
                blocks_needed,
                target_gpu,
                task_id,
            )
            return allocation_id

    def _select_gpu_for_allocation(
        self, size_bytes: int, gpu_id: Optional[int], prefer_gpu: Optional[int]
    ) -> Optional[int]:
        """Select best GPU for allocation."""
        if gpu_id is not None:
            # Specific GPU requested
            if gpu_id in self.pools and self._can_allocate_on_gpu(gpu_id, size_bytes):
                return gpu_id
            return None

        # Try preferred GPU first
        if prefer_gpu is not None and prefer_gpu in self.pools:
            if self._can_allocate_on_gpu(prefer_gpu, size_bytes):
                return prefer_gpu

        # Find GPU with most free memory
        best_gpu = None
        max_free_memory = 0

        for candidate_id, pool in self.pools.items():
            free_memory = len(pool.free_blocks) * pool.block_size
            if free_memory >= size_bytes and free_memory > max_free_memory:
                max_free_memory = free_memory
                best_gpu = candidate_id

        return best_gpu

    def _can_allocate_on_gpu(self, gpu_id: int, size_bytes: int) -> bool:
        """Check if allocation is possible on GPU."""
        if gpu_id not in self.pools:
            return False

        pool = self.pools[gpu_id]
        free_memory = len(pool.free_blocks) * pool.block_size
        return free_memory >= size_bytes

    def _calculate_blocks_needed(self, size_bytes: int) -> int:
        """Calculate number of blocks needed for allocation."""
        return (size_bytes + self.block_size - 1) // self.block_size

    def _find_available_blocks(self, gpu_id: int, blocks_needed: int) -> List[str]:
        """Find available contiguous blocks for optimal memory layout."""
        pool = self.pools[gpu_id]

        # Block IDs are opaque. Physical offsets determine contiguity.
        available = sorted(pool.free_blocks, key=lambda key: pool.blocks[key].offset)
        if len(available) < blocks_needed:
            return []

        start = 0
        for i, key in enumerate(available):
            first = pool.blocks[available[start]].offset
            if pool.blocks[key].offset != first + (i - start) * pool.block_size:
                start = i
            if i - start + 1 == blocks_needed:
                return available[start : i + 1]

        return available[:blocks_needed]

    async def deallocate(self, allocation_id: str) -> bool:
        """Deallocate memory.

        Args:
            allocation_id: Allocation ID to deallocate

        Returns:
            True if deallocated successfully
        """
        with self._lock:
            allocation = self._allocations.get(allocation_id)
            if allocation is None:
                logger.warning(
                    "Allocation %s not found for deallocation", allocation_id
                )
                return False

            task_id = allocation.blocks[0].task_id
            if task_id is not None:
                handles = self.task_allocations[task_id]
                handles.remove(allocation_id)
                if not handles:
                    del self.task_allocations[task_id]

            self._release(allocation_id)
            return True

    def _release(self, allocation_id: str) -> None:
        """Release one reservation after removing its task index entry."""
        allocation = self._allocations.pop(allocation_id)
        for block in allocation.blocks:
            self._deallocate_block(block)
        self.stats["deallocations"] += 1
        self.stats["bytes_deallocated"] += allocation.requested_bytes

    def _deallocate_block(self, block: MemoryBlock) -> None:
        """Deallocate a specific memory block."""
        pool = self.pools[block.gpu_id]

        block.state = MemoryBlockState.FREE
        block.allocated_at = None
        block.last_used = None
        block.ptr = None
        block.task_id = None

        pool.allocated_blocks.discard(block.block_id)
        pool.free_blocks.add(block.block_id)

    async def deallocate_task(self, task_id: str) -> int:
        """Deallocate all memory for a specific task.

        Args:
            task_id: Task ID

        Returns:
            Number of allocations deallocated
        """
        with self._lock:
            allocation_ids = self.task_allocations.pop(task_id, [])
            for allocation_id in allocation_ids:
                self._release(allocation_id)
            return len(allocation_ids)

    async def _defragmentation_loop(self) -> None:
        """Background defragmentation loop."""
        logger.info("Memory defragmentation loop started")

        while self.is_running:
            try:
                await self._defragmentation_check()
                await asyncio.sleep(300)  # Check every 5 minutes
            except asyncio.CancelledError:
                break
            except (RuntimeError, ValueError, KeyError, MemoryError) as e:
                logger.error("Error in defragmentation loop: %s", e, exc_info=True)
                await asyncio.sleep(600)  # Back off on error

        logger.info("Memory defragmentation loop stopped")

    async def _defragmentation_check(self) -> None:
        """Check if defragmentation is needed and perform it."""
        for gpu_id, pool in self.pools.items():
            fragmentation = self._calculate_fragmentation(pool)

            if fragmentation > self.defrag_threshold:
                logger.info(
                    "GPU %s fragmentation %.2f > %s, starting defrag",
                    gpu_id,
                    fragmentation,
                    self.defrag_threshold,
                )
                await self._defragment_pool(gpu_id)

    def _calculate_fragmentation(self, pool: MemoryPool) -> float:
        """Calculate sophisticated fragmentation score for pool."""
        if not pool.free_blocks:
            return 0.0

        total_blocks = len(pool.blocks)
        free_blocks = len(pool.free_blocks)

        # Multiple fragmentation metrics for sophisticated calculation

        # 1. Basic ratio fragmentation
        ratio_frag = free_blocks / total_blocks

        # 2. Contiguity fragmentation (penalizes scattered blocks)
        contiguity_frag = self._calculate_contiguity_fragmentation(pool)
        if not contiguity_frag:
            return 0.0

        # 3. Size distribution fragmentation (penalizes many small gaps)
        size_frag = self._calculate_size_distribution_fragmentation(pool)

        # 4. Access pattern fragmentation (considers recent allocation patterns)
        access_frag = self._calculate_access_pattern_fragmentation(pool)

        # Weighted combination of all metrics
        fragmentation_score = (
            0.3 * ratio_frag  # Basic ratio
            + 0.4 * contiguity_frag  # Contiguity (most important)
            + 0.2 * size_frag  # Size distribution
            + 0.1 * access_frag  # Access patterns
        )

        return min(1.0, fragmentation_score)

    def _calculate_contiguity_fragmentation(self, pool: MemoryPool) -> float:
        """Calculate fragmentation based on block contiguity."""
        if not pool.free_blocks:
            return 0.0

        offsets = sorted(pool.blocks[key].offset for key in pool.free_blocks)
        gaps = sum(
            second - first != pool.block_size
            for first, second in zip(offsets, offsets[1:], strict=False)
        )
        return gaps / max(1, len(offsets) - 1)

    def _calculate_size_distribution_fragmentation(self, pool: MemoryPool) -> float:
        """Calculate fragmentation based on free block size distribution."""
        # For this simple implementation, assume uniform block sizes
        # In a real implementation, this would analyze actual block sizes
        free_count = len(pool.free_blocks)
        total_count = len(pool.blocks)

        if total_count == 0:
            return 0.0

        # Penalty for having many small free areas vs few large ones
        # This is simplified - real implementation would track actual sizes
        utilization = 1.0 - (free_count / total_count)

        # Higher utilization with scattered free blocks = higher fragmentation
        if utilization > 0.8 and free_count > total_count * 0.1:
            return 0.8  # High fragmentation
        if utilization > 0.6 and free_count > total_count * 0.2:
            return 0.5  # Medium fragmentation
        return 0.2  # Low fragmentation

    def _calculate_access_pattern_fragmentation(self, pool: MemoryPool) -> float:
        """Calculate fragmentation based on recent allocation/deallocation patterns."""
        # Simple heuristic based on recent defragmentation time
        if not hasattr(pool, "last_defrag") or not pool.last_defrag:
            return 0.3  # Default moderate fragmentation

        time_since_defrag = time.time() - pool.last_defrag

        # Fragmentation increases over time since last defrag
        hours_since_defrag = time_since_defrag / 3600

        # Gradual increase in fragmentation score over time
        if hours_since_defrag < 1:
            return 0.0
        if hours_since_defrag < 6:
            return 0.2
        if hours_since_defrag < 24:
            return 0.5
        return 0.8

    async def _defragment_pool(self, gpu_id: int) -> None:
        """Perform actual memory pool defragmentation."""
        pool = self.pools[gpu_id]

        with self._lock:
            logger.info("Starting defragmentation for GPU %s", gpu_id)
            start_time = time.time()

            # Each reservation may span several blocks, even when fragmented.
            movable = [
                (alloc_id, block)
                for alloc_id, allocation in self._allocations.items()
                for block in allocation.blocks
                if block.gpu_id == gpu_id and not self._is_allocation_active(block)
            ]
            defrag_plan = self._create_defragmentation_plan(pool, movable)

            # Step 3: Execute defragmentation moves
            moves_executed = 0
            for move in defrag_plan:
                try:
                    success = await self._execute_defrag_move(move)
                    if success:
                        moves_executed += 1
                    else:
                        logger.warning("Failed to execute defrag move: %s", move)
                except (RuntimeError, MemoryError) as e:
                    logger.error("Error during defrag move: %s", e)
                    continue

            # Step 4: Update pool state
            pool.last_defrag = time.time()
            self.stats["defragmentations"] += 1

            duration = time.time() - start_time
            logger.info(
                "Defragmentation completed for GPU %s: %s moves in %.2fs",
                gpu_id,
                moves_executed,
                duration,
            )

    def _is_allocation_active(self, block: MemoryBlock) -> bool:
        """Check if memory allocation is actively being used."""
        if not block.task_id:
            return False

        # Check if task is currently running
        # In a real implementation, this would check with the scheduler
        # For now, assume recent allocations are active
        if block.allocated_at:
            time_since_alloc = time.time() - block.allocated_at
            return time_since_alloc < 300  # Active if allocated in last 5 minutes

        return False

    def _create_defragmentation_plan(
        self, pool: MemoryPool, movable_allocs: List[tuple[str, MemoryBlock]]
    ) -> List[Dict]:
        """Fill the earliest holes from the far end of the pool."""
        plan: List[Dict] = []
        movable_allocs.sort(key=lambda item: item[1].offset, reverse=True)
        targets = sorted(pool.free_blocks, key=lambda key: pool.blocks[key].offset)
        for (alloc_id, block), target in zip(movable_allocs, targets, strict=False):
            if pool.blocks[target].offset >= block.offset:
                break
            plan.append(
                {
                    "type": "move",
                    "allocation_id": alloc_id,
                    "source_block": block.block_id,
                    "target_block": target,
                    "size": block.size,
                }
            )
        return plan

    async def _execute_defrag_move(self, move: Dict) -> bool:
        """Execute a single defragmentation move."""
        try:
            alloc_id = move["allocation_id"]
            source_block_id = move["source_block"]
            target_block_id = move["target_block"]

            allocation = self._allocations.get(alloc_id)
            if allocation is None:
                return False

            pool = self.pools[allocation.blocks[0].gpu_id]
            source = pool.blocks[source_block_id]
            target = pool.blocks[target_block_id]
            if (
                source not in allocation.blocks
                or source_block_id not in pool.allocated_blocks
                or target_block_id not in pool.free_blocks
            ):
                return False

            # Swap logical slots. The reservation keeps the same block object,
            # and each slot keeps its own offset and ID.
            source.block_id, target.block_id = target_block_id, source_block_id
            source.offset, target.offset = target.offset, source.offset
            pool.blocks[target_block_id] = source
            pool.blocks[source_block_id] = target
            pool.allocated_blocks.remove(source_block_id)
            pool.allocated_blocks.add(target_block_id)
            pool.free_blocks.remove(target_block_id)
            pool.free_blocks.add(source_block_id)

            logger.debug(
                "Moved allocation %s from %s to %s",
                alloc_id,
                source_block_id,
                target_block_id,
            )
            return True

        except (KeyError, ValueError, TypeError) as e:
            logger.error("Failed to execute defrag move: %s", e)
            return False

    async def _cleanup_pools(self) -> None:
        """Clean up all memory pools."""
        with self._lock:
            for allocation_id in list(self._allocations):
                self._release(allocation_id)
            self.pools.clear()
            self.task_allocations.clear()

        logger.info("Cleaned up all memory pools")

    def get_memory_stats(self) -> Dict[str, Any]:
        """Get memory statistics."""
        with self._lock:
            total_memory = 0
            allocated_memory = 0
            free_memory = 0

            gpu_stats = {}

            for gpu_id, pool in self.pools.items():
                gpu_total = pool.total_size
                gpu_allocated = len(pool.allocated_blocks) * pool.block_size
                gpu_free = len(pool.free_blocks) * pool.block_size

                total_memory += gpu_total
                allocated_memory += gpu_allocated
                free_memory += gpu_free

                gpu_stats[gpu_id] = {
                    "total_mb": gpu_total // (1024 * 1024),
                    "allocated_mb": gpu_allocated // (1024 * 1024),
                    "free_mb": gpu_free // (1024 * 1024),
                    "utilization": gpu_allocated / gpu_total if gpu_total > 0 else 0,
                    "fragmentation": self._calculate_fragmentation(pool),
                    "free_blocks": len(pool.free_blocks),
                    "allocated_blocks": len(pool.allocated_blocks),
                }

            return {
                "total_memory_mb": total_memory // (1024 * 1024),
                "allocated_memory_mb": allocated_memory // (1024 * 1024),
                "free_memory_mb": free_memory // (1024 * 1024),
                "utilization": (
                    allocated_memory / total_memory if total_memory > 0 else 0
                ),
                "gpu_stats": gpu_stats,
                "allocation_stats": self.stats,
                "active_allocations": len(self._allocations),
                "active_tasks": len(self.task_allocations),
            }
