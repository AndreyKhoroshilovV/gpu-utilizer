"""Exercise CUDA context ownership and cleanup without opening a physical GPU."""

import logging
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, call

import pytest

from gpu_utilizer.workers import context_manager as contexts


@pytest.fixture
def clock(monkeypatch):
    """Keep simulated device lifetime independent of the test runner's clock."""
    timer = Mock(return_value=100.0)
    monkeypatch.setattr(contexts, "time", SimpleNamespace(time=timer))
    monkeypatch.setattr(contexts, "CUDA_AVAILABLE", False)
    return timer


def test_context_limits_are_per_device_and_expire_only_idle_contexts(clock):
    manager = contexts.CUDAContextManager(
        [1, 3], max_contexts_per_gpu=1, context_timeout=5
    )
    with pytest.raises(ValueError, match="GPU 0 not managed"):
        manager.create_context(0)
    active = manager.create_context(1, "first")
    other = manager.create_context(3, "second")
    clock.return_value = 104.0
    with manager.use_context(active) as current:
        assert current.device is None and current.stream is None
        assert manager.get_active_context(1) == active
        assert manager.get_context_info(active) == {
            "context_id": active,
            "gpu_id": 1,
            "is_active": True,
            "created_at": 100.0,
            "last_used": 104.0,
            "age_seconds": 4.0,
            "task_count": 1,
        }
        stats = manager.get_stats()
        assert stats["total_contexts"] == 2 and stats["active_contexts"] == 1
        assert stats["gpu_stats"][1]["utilization"] == 1
        assert stats["gpu_stats"][3]["active_contexts"] == 0
        clock.return_value = 110.0
        with pytest.raises(RuntimeError, match="Too many contexts on GPU 1"):
            manager.create_context(1, "third")
        assert not manager.destroy_context(active)
    assert manager.get_active_context(1) is None
    replacement = manager.create_context(1, "third")
    assert manager.get_gpu_contexts(1) == [replacement]
    assert manager.get_gpu_contexts(3) == [other]
    assert manager.get_context_info(active) is None
    assert not manager.destroy_context(active)
    with pytest.raises(ValueError, match="not found"), manager.use_context(active):
        pytest.fail("An expired context must not be reentered")
    manager.cleanup_all()
    assert manager.get_stats()["total_contexts"] == 0


def test_context_timeout_uses_last_use_instead_of_creation(clock):
    manager = contexts.CUDAContextManager(
        [0], max_contexts_per_gpu=1, context_timeout=5
    )
    handle = manager.create_context(0)
    clock.return_value = 104.0
    with manager.use_context(handle):
        pass
    clock.return_value = 107.0
    with pytest.raises(RuntimeError, match="Too many contexts"):
        manager.create_context(0)
    assert manager.get_gpu_contexts(0) == [handle]


@pytest.mark.parametrize("task_id", [None, "retry"])
def test_identical_creation_keys_never_replace_a_live_context(clock, task_id):
    manager = contexts.CUDAContextManager([0], max_contexts_per_gpu=2)
    first = manager.create_context(0, task_id)
    with manager.use_context(first) as original:
        second = manager.create_context(0, task_id)
        assert first != second
        assert manager.contexts[first] is original
        with pytest.raises(RuntimeError, match="Too many contexts"):
            manager.create_context(0, task_id)
        assert manager.destroy_context(second)
        assert not manager.destroy_context(first)
    assert manager.destroy_context(first)


def test_reentering_a_context_keeps_it_active_until_the_last_user_leaves(clock):
    manager = contexts.CUDAContextManager([0])
    handle = manager.create_context(0)
    with manager.use_context(handle) as outer:
        with manager.use_context(handle) as inner:
            assert outer is inner
            assert manager.get_stats()["active_contexts"] == 1
        assert outer.is_active
        assert not manager.destroy_context(handle)
    assert not outer.is_active
    assert outer.task_count == 2
    assert manager.destroy_context(handle)


def test_overlapping_users_do_not_restore_a_released_context(clock):
    manager = contexts.CUDAContextManager([0])
    first = manager.create_context(0, "first")
    second = manager.create_context(0, "second")
    with ExitStack() as earlier, ExitStack() as later:
        earlier.enter_context(manager.use_context(first))
        later.enter_context(manager.use_context(second))
        earlier.close()
        assert manager.destroy_context(first)
        assert manager.get_active_context(0) == second
    assert manager.get_active_context(0) is None


@pytest.fixture
def backend(monkeypatch):
    """Supply only this module with instrumented device, stream and NVML APIs."""
    nvml = Mock(NVMLError=RuntimeError)
    nvml.nvmlDeviceGetName.return_value = b"Test GPU"
    cp = MagicMock()
    monkeypatch.setattr(contexts, "CUDA_AVAILABLE", True)
    monkeypatch.setattr(contexts, "pynvml", nvml)
    monkeypatch.setattr(contexts, "import_module", Mock(return_value=cp))
    return cp, nvml


def test_nested_contexts_restore_the_previous_device_after_an_error(backend, caplog):
    cp, nvml = backend
    with caplog.at_level(logging.INFO, logger=contexts.__name__):
        manager = contexts.CUDAContextManager([2])
    assert "GPU 2: Test GPU" in caplog.text
    nvml.nvmlDeviceGetHandleByIndex.assert_called_once_with(2)
    first_stream, second_stream = MagicMock(), MagicMock()
    cp.cuda.Stream.side_effect = [first_stream, second_stream]
    first = manager.create_context(2, "outer")
    second = manager.create_context(2, "inner")
    assert cp.cuda.Device.call_args_list == [call(2), call(2)]
    with manager.use_context(first) as outer:
        assert outer.stream is first_stream
        with (
            pytest.raises(RuntimeError, match="operation failed"),
            manager.use_context(second) as inner,
        ):
            assert manager.get_active_context(2) == second
            assert inner.stream is second_stream
            second_stream.__enter__.assert_called_once()
            raise RuntimeError("operation failed")
        second_stream.__exit__.assert_called_once()
        assert manager.get_active_context(2) == first
        assert outer.is_active
        manager.cleanup_all()
        assert manager.get_gpu_contexts(2) == [first]
        second_stream.synchronize.assert_called_once()
        first_stream.synchronize.assert_not_called()
    assert manager.destroy_context(first)
    first_stream.synchronize.assert_called_once()
    assert cp.get_default_memory_pool.return_value.free_all_blocks.call_count == 2
    assert manager.get_active_context(2) is None


def test_missing_nvml_and_disabled_pool_do_not_prevent_device_use(backend, caplog):
    cp, nvml = backend
    nvml.nvmlInit.side_effect = OSError("no driver")
    manager = contexts.CUDAContextManager([1], enable_memory_pool=False)
    assert "no driver" in caplog.text
    nvml.nvmlDeviceGetHandleByIndex.assert_not_called()
    handle = manager.create_context(1, "task")
    with manager.use_context(handle) as active:
        assert active.device is cp.cuda.Device.return_value
        assert active.memory_pool is None
    cp.get_default_memory_pool.assert_not_called()
    cp.cuda.Stream.return_value.synchronize.side_effect = RuntimeError("lost stream")
    assert manager.destroy_context(handle)
    assert "lost stream" in caplog.text
    assert manager.get_context_info(handle) is None


def test_stream_creation_failure_falls_back_to_device_scope(backend, caplog):
    cp, _ = backend
    cp.cuda.Stream.side_effect = MemoryError("no stream memory")
    manager = contexts.CUDAContextManager([0])
    handle = manager.create_context(0)
    assert "no stream memory" in caplog.text
    device = cp.cuda.Device.return_value
    device.reset_mock()
    with manager.use_context(handle) as active:
        assert active.stream is None
        device.__enter__.assert_called_once()
    device.__exit__.assert_called_once()
    assert manager.destroy_context(handle)
