"""Basic tests for GPU Utilizer."""

import pytest

from gpu_utilizer.models.task import GPUTask, Priority, TaskType


def test_gpu_task_creation():
    """Test GPUTask creation."""
    task = GPUTask(
        model="test-model", task_type=TaskType.INFERENCE, priority=Priority.INTERACTIVE
    )

    assert task.model == "test-model"
    assert task.task_type == TaskType.INFERENCE
    assert task.priority == Priority.INTERACTIVE
    assert task.timeout == 30  # default
    assert task.memory_estimate == 1024  # default


def test_gpu_task_serialization():
    """Test GPUTask serialization."""
    task = GPUTask(
        model="test-model",
        task_type=TaskType.TRAINING,
        priority=Priority.BATCH,
        timeout=120,
        memory_estimate=2048,
    )

    # Test dict conversion
    task_dict = task.model_dump()
    assert task_dict["model"] == "test-model"
    assert task_dict["task_type"] == "training"
    assert task_dict["priority"] == 2

    # Test reconstruction
    task2 = GPUTask(**task_dict)
    assert task2.model == task.model
    assert task2.task_type == task.task_type
    assert task2.priority == task.priority


@pytest.mark.parametrize(
    "priority,expected",
    [
        (Priority.REALTIME, 0),
        (Priority.INTERACTIVE, 1),
        (Priority.BATCH, 2),
        (Priority.BACKGROUND, 3),
        (Priority.BEST_EFFORT, 4),
    ],
)
def test_priority_values(priority, expected):
    """Test priority values."""
    assert priority.value == expected


@pytest.mark.parametrize(
    "task_type,expected",
    [
        (TaskType.INFERENCE, "inference"),
        (TaskType.TRAINING, "training"),
        (TaskType.PROCESSING, "processing"),
    ],
)
def test_task_type_values(task_type, expected):
    """Test task type values."""
    assert task_type.value == expected
