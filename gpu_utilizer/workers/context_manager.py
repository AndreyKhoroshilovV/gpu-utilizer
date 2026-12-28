"""CUDA Context Manager for GPU workers."""

import logging
import threading
import time
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass
from importlib import import_module
from importlib.util import find_spec
from typing import Any, Dict, List, Optional, Set

try:
    import pynvml

    # Spawn imports this module before the child selects CUDA_VISIBLE_DEVICES.
    # Keep CUDA libraries unloaded until a context is explicitly requested.
    CUDA_AVAILABLE = find_spec("cupy") is not None
except ImportError:
    pynvml = None
    CUDA_AVAILABLE = False


logger = logging.getLogger(__name__)


@dataclass
class CUDAContext:
    """CUDA context information."""

    context_id: str
    gpu_id: int
    device: Optional[Any] = None  # CuPy device
    stream: Optional[Any] = None  # CUDA stream
    memory_pool: Optional[Any] = None  # Memory pool
    created_at: float = 0
    last_used: float = 0
    is_active: bool = False
    task_count: int = 0


class CUDAContextManager:
    """Manages CUDA contexts for GPU workers."""

    def __init__(
        self,
        gpu_ids: List[int],
        max_contexts_per_gpu: int = 4,
        context_timeout: int = 300,  # 5 minutes
        enable_memory_pool: bool = True,
    ):
        """Initialize CUDA context manager.

        Args:
            gpu_ids: List of GPU IDs to manage
            max_contexts_per_gpu: Maximum contexts per GPU
            context_timeout: Context timeout in seconds
            enable_memory_pool: Enable CuPy memory pool
        """
        self.gpu_ids = gpu_ids
        self.max_contexts_per_gpu = max_contexts_per_gpu
        self.context_timeout = context_timeout
        self.enable_memory_pool = enable_memory_pool

        # Context storage
        self.contexts: Dict[str, CUDAContext] = {}
        self.gpu_contexts: Dict[int, Set[str]] = {gpu_id: set() for gpu_id in gpu_ids}
        self.active_contexts: Dict[int, Optional[str]] = {
            gpu_id: None for gpu_id in gpu_ids
        }
        # A context can be nested or shared by callers that exit out of order.
        self._scopes: dict[int, dict[object, str]] = {gpu: {} for gpu in gpu_ids}

        # Thread safety
        self._lock = threading.RLock()

        # Initialize NVIDIA ML if available
        self._initialize_nvidia_ml()

    def _initialize_nvidia_ml(self) -> None:
        """Initialize NVIDIA ML library."""
        if not CUDA_AVAILABLE or pynvml is None:
            logger.debug(
                "Parent-side CuPy contexts disabled. Child handlers manage their devices."
            )
            return

        try:
            pynvml.nvmlInit()
            logger.info("NVIDIA ML initialized successfully")

            # Verify GPU availability
            for gpu_id in self.gpu_ids:
                handle = pynvml.nvmlDeviceGetHandleByIndex(gpu_id)
                name = pynvml.nvmlDeviceGetName(handle)
                if isinstance(name, bytes):
                    name = name.decode("utf-8")
                logger.info("GPU %s: %s", gpu_id, name)

        except (pynvml.NVMLError, OSError, UnicodeError) as e:
            logger.error("Failed to initialize NVIDIA ML: %s", e)

    def create_context(self, gpu_id: int, task_id: Optional[str] = None) -> str:
        """Create a new CUDA context.

        Args:
            gpu_id: GPU ID
            task_id: Optional task ID for tracking

        Returns:
            Context ID
        """
        with self._lock:
            if gpu_id not in self.gpu_ids:
                raise ValueError(f"GPU {gpu_id} not managed by this context manager")

            # Check context limit
            if len(self.gpu_contexts[gpu_id]) >= self.max_contexts_per_gpu:
                # Try to clean up old contexts
                self._cleanup_expired_contexts(gpu_id)

                if len(self.gpu_contexts[gpu_id]) >= self.max_contexts_per_gpu:
                    raise RuntimeError(f"Too many contexts on GPU {gpu_id}")

            # Retries and same-millisecond creations can share the same base ID.
            base_id = f"ctx_{gpu_id}_{task_id or int(time.time() * 1000)}"
            context_id = base_id
            suffix = 1
            while context_id in self.contexts:
                context_id = f"{base_id}_{suffix}"
                suffix += 1

            # Create context
            context = self._create_cuda_context(context_id, gpu_id)

            # Store context
            self.contexts[context_id] = context
            self.gpu_contexts[gpu_id].add(context_id)

            logger.info("Created CUDA context %s on GPU %s", context_id, gpu_id)
            return context_id

    def _create_cuda_context(self, context_id: str, gpu_id: int) -> CUDAContext:
        """Create actual CUDA context."""
        context = CUDAContext(
            context_id=context_id,
            gpu_id=gpu_id,
            created_at=time.time(),
            last_used=time.time(),
        )

        if not CUDA_AVAILABLE:
            logger.warning("Mock CUDA context created: %s", context_id)
            return context

        try:
            cp = import_module("cupy")

            # Create CuPy device
            device = cp.cuda.Device(gpu_id)
            context.device = device

            # Create CUDA stream for this context
            with device:
                stream = cp.cuda.Stream()
                context.stream = stream

                # Create memory pool if enabled
                if self.enable_memory_pool:
                    memory_pool = cp.get_default_memory_pool()
                    context.memory_pool = memory_pool

            logger.debug("CUDA context %s created successfully", context_id)

        except (ImportError, MemoryError, RuntimeError, OSError, ValueError) as e:
            logger.error("Failed to create CUDA context %s: %s", context_id, e)
            # Continue with mock context for development

        return context

    @contextmanager
    def use_context(self, context_id: str) -> Generator[CUDAContext, None, None]:
        """Context manager for using CUDA context.

        Args:
            context_id: Context ID to use

        Yields:
            CUDAContext object
        """
        with self._lock:
            if context_id not in self.contexts:
                raise ValueError(f"Context {context_id} not found")

            context = self.contexts[context_id]
            scopes = self._scopes[context.gpu_id]
            token = object()
            scopes[token] = context_id
            self.active_contexts[context.gpu_id] = context_id
            context.is_active = True
            context.last_used = time.time()
            context.task_count += 1

        try:
            # Switch to CUDA context
            if CUDA_AVAILABLE and context.device:
                with context.device:
                    if context.stream:
                        with context.stream:
                            yield context
                    else:
                        yield context
            else:
                # Mock mode
                yield context

        finally:
            with self._lock:
                del scopes[token]
                context.is_active = context_id in scopes.values()
                self.active_contexts[context.gpu_id] = next(
                    reversed(scopes.values()), None
                )

    def destroy_context(self, context_id: str) -> bool:
        """Destroy CUDA context.

        Args:
            context_id: Context ID to destroy

        Returns:
            True if destroyed successfully
        """
        with self._lock:
            if context_id not in self.contexts:
                logger.warning("Context %s not found for destruction", context_id)
                return False

            context = self.contexts[context_id]
            gpu_id = context.gpu_id

            # Cannot destroy active context
            if context.is_active:
                logger.warning("Cannot destroy active context %s", context_id)
                return False

            try:
                # Clean up CUDA resources
                self._cleanup_cuda_context(context)

                # Remove from tracking
                del self.contexts[context_id]
                self.gpu_contexts[gpu_id].discard(context_id)

                if self.active_contexts[gpu_id] == context_id:
                    self.active_contexts[gpu_id] = None

                logger.info("Destroyed CUDA context %s", context_id)
                return True

            except (KeyError, RuntimeError, OSError) as e:
                logger.error("Failed to destroy context %s: %s", context_id, e)
                return False

    def _cleanup_cuda_context(self, context: CUDAContext) -> None:
        """Clean up CUDA context resources."""
        if not CUDA_AVAILABLE:
            return

        try:
            # Clean up memory pool
            if context.memory_pool:
                context.memory_pool.free_all_blocks()

            # Clean up stream
            if context.stream:
                context.stream.synchronize()
                # Stream will be garbage collected

            # Device cleanup is automatic

        except (RuntimeError, OSError, MemoryError) as e:
            logger.warning("Error cleaning up CUDA context: %s", e)

    def _cleanup_expired_contexts(self, gpu_id: int) -> None:
        """Clean up expired contexts on GPU."""
        current_time = time.time()
        expired_contexts = []

        for context_id in list(self.gpu_contexts[gpu_id]):
            context = self.contexts.get(context_id)
            if context and not context.is_active:
                if current_time - context.last_used > self.context_timeout:
                    expired_contexts.append(context_id)

        for context_id in expired_contexts:
            logger.info("Cleaning up expired context %s", context_id)
            self.destroy_context(context_id)

    def get_context_info(self, context_id: str) -> Optional[Dict]:
        """Get context information.

        Args:
            context_id: Context ID

        Returns:
            Context information dict or None
        """
        with self._lock:
            context = self.contexts.get(context_id)
            if not context:
                return None

            return {
                "context_id": context.context_id,
                "gpu_id": context.gpu_id,
                "created_at": context.created_at,
                "last_used": context.last_used,
                "is_active": context.is_active,
                "task_count": context.task_count,
                "age_seconds": time.time() - context.created_at,
            }

    def get_gpu_contexts(self, gpu_id: int) -> List[str]:
        """Get all context IDs for a GPU.

        Args:
            gpu_id: GPU ID

        Returns:
            List of context IDs
        """
        with self._lock:
            return list(self.gpu_contexts.get(gpu_id, set()))

    def get_active_context(self, gpu_id: int) -> Optional[str]:
        """Get active context for GPU.

        Args:
            gpu_id: GPU ID

        Returns:
            Active context ID or None
        """
        return self.active_contexts.get(gpu_id)

    def get_stats(self) -> Dict:
        """Get context manager statistics.

        Returns:
            Statistics dictionary
        """
        with self._lock:
            total_contexts = len(self.contexts)
            active_contexts = sum(1 for ctx in self.contexts.values() if ctx.is_active)

            gpu_stats = {}
            for gpu_id in self.gpu_ids:
                gpu_contexts = self.gpu_contexts[gpu_id]
                gpu_active = len(
                    [
                        ctx_id
                        for ctx_id in gpu_contexts
                        if self.contexts[ctx_id].is_active
                    ]
                )

                gpu_stats[gpu_id] = {
                    "total_contexts": len(gpu_contexts),
                    "active_contexts": gpu_active,
                    "max_contexts": self.max_contexts_per_gpu,
                    "utilization": len(gpu_contexts) / self.max_contexts_per_gpu,
                }

            return {
                "total_contexts": total_contexts,
                "active_contexts": active_contexts,
                "gpu_stats": gpu_stats,
                "cuda_available": CUDA_AVAILABLE,
            }

    def cleanup_all(self) -> None:
        """Clean up all contexts."""
        with self._lock:
            context_ids = list(self.contexts.keys())

            for context_id in context_ids:
                try:
                    self.destroy_context(context_id)
                except (RuntimeError, OSError, KeyError) as e:
                    logger.error("Error cleaning up context %s: %s", context_id, e)

            logger.info("Cleaned up all CUDA contexts")

    def __del__(self) -> None:
        """Destructor to clean up resources."""
        try:
            self.cleanup_all()
        # Destructors run even during partial initialization and interpreter shutdown.
        except Exception:
            pass  # Ignore errors during cleanup
