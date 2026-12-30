"""Protocol failures and CPU-only simulations of optional transport backends."""

import asyncio
import sys
import threading
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest

from gpu_utilizer import handlers
from gpu_utilizer.workers import mps, runtime, shared_inputs
from gpu_utilizer.workers import task_process as ipc


@pytest.fixture
async def startup(monkeypatch):
    process = Mock(pid=77)
    process.is_alive.return_value = True
    parent, child = Mock(), Mock()
    parent.recv.return_value = ("ready", {}, 77, {}, [], [], "enabled")
    backend = Mock()
    backend.Pipe.return_value = parent, child
    backend.Process.return_value = process
    monkeypatch.setattr(ipc, "_MP", backend)
    monkeypatch.setattr(ipc, "terminate_client", Mock(return_value=False))
    task = ipc.TaskProcess("worker", [])
    yield task, process, parent, child
    await task.stop()


async def test_spawn_failure_closes_both_pipe_ends(startup):
    task, process, parent, child = startup
    process.start.side_effect = OSError("resource limit")
    with pytest.raises(OSError, match="resource limit"):
        await task.start()
    parent.close.assert_called_once()
    child.close.assert_called_once()
    assert not task.is_alive()


@pytest.mark.parametrize(
    "failure,reason",
    [(EOFError, "exited during startup"), (TimeoutError, "did not start")],
)
async def test_startup_fault_kills_half_initialized_child(startup, failure, reason):
    task, process, parent, child = startup
    parent.recv.side_effect = failure
    with pytest.raises(ipc.WorkerProcessDied, match=reason):
        await task.start()
    process.kill.assert_called_once()
    process.join.assert_called_once()
    parent.close.assert_called_once()
    child.close.assert_called_once()


async def test_cancel_startup_releases_blocked_handshake(startup):
    task, process, parent, _ = startup
    entered = asyncio.Event()
    release = threading.Event()
    loop = asyncio.get_running_loop()

    def recv():
        loop.call_soon_threadsafe(entered.set)
        release.wait(5)
        return parent.recv.return_value

    parent.recv.side_effect = recv
    process.kill.side_effect = release.set
    run = asyncio.create_task(task.start())
    try:
        await asyncio.wait_for(entered.wait(), 3)
        run.cancel()
        with pytest.raises(asyncio.CancelledError):
            await run
        assert release.is_set()
        parent.close.assert_called_once()
    finally:
        release.set()


async def test_shutdown_refuses_new_work_and_tolerates_process_exit(startup, caplog):
    task, process, parent, _ = startup
    await task.start()
    await task.start()
    process.start.assert_called_once()
    parent.send.side_effect = BrokenPipeError()
    process.kill.side_effect = ProcessLookupError()
    parent.close.side_effect = OSError()
    task._stopping = True
    with pytest.raises(ipc.WorkerProcessDied, match="is stopping"):
        await task.start()
    with pytest.raises(ipc.WorkerProcessDied, match="is stopping"):
        await task._exchange(("evict", 1, None), 1)
    task._stopping = False
    task._yield_event = None
    with pytest.raises(ipc.WorkerProcessDied, match="Lost connection"):
        await task._exchange(("evict", 1, None), 1)
    parent.send.assert_not_called()
    await task.stop()
    assert task.pid is None and not task._stopping
    process.join.assert_called_once()
    assert "MPS cleanup unconfirmed" in caplog.text


async def test_slow_progress_write_cannot_hold_result_lease(startup, monkeypatch):
    task, _, parent, _ = startup
    await task.start()
    abandoned = asyncio.Event()

    async def report(job, value):
        try:
            await asyncio.Event().wait()
        finally:
            abandoned.set()

    async def check_progress(tasks, timeout):
        assert timeout == 1
        await asyncio.sleep(0)
        return set(), set(tasks)

    with monkeypatch.context() as patch:
        patch.setattr(ipc, "asyncio", Mock(wraps=asyncio, wait=check_progress))
        task.progress_callback = report
        parent.recv.side_effect = [("progress", "j", 0.5), (("ok", "done"), {})]
        result = await task._exchange(("evict", 1, None), 1)
    await asyncio.wait_for(abandoned.wait(), 1)
    assert result == "done"


def test_child_limits_preloaded_torch_and_closes_runtime_on_eof(monkeypatch):
    torch = Mock()
    torch.set_num_interop_threads.side_effect = RuntimeError("initialized")
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setattr(ipc, "signal", Mock(signal=Mock(side_effect=ValueError())))
    monkeypatch.setattr(
        ipc,
        "time",
        SimpleNamespace(
            monotonic=lambda: 10, perf_counter=Mock(side_effect=[1.0, 1.125])
        ),
    )
    monkeypatch.setattr(ipc, "configure_mps", Mock(return_value="off"))
    monkeypatch.setattr(handlers, "load_handler_modules", Mock())
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    monkeypatch.setenv("MKL_NUM_THREADS", "1")
    conn = Mock()
    conn.recv.side_effect = [("work",), EOFError()]
    worker = Mock(
        profile_batches=False,
        startup_ms={"libraries": 0.0, "cuda": 0.0, "weights": 0.0},
    )
    worker.models.events = []

    def execute(request):
        for value in (0.25, 0.5, 1.0):
            worker.progress_callback("j", value)
        return ("ok", request)

    worker.execute.side_effect = execute
    monkeypatch.setattr(runtime, "Runtime", Mock(return_value=worker))
    ipc._child_main(
        conn,
        "test",
        [],
        [],
        Mock(),
        {"worker_cpu_threads": 2, "adaptive_cpu": True},
    )
    torch.set_num_threads.assert_called_once_with(2)
    torch.set_num_interop_threads.assert_called_once_with(1)
    assert conn.send.call_args_list[0].args[0][-1]["libraries"] == 125.0
    assert conn.send.call_args_list[1:] == [
        call(("progress", "j", 0.25)),
        call(("progress", "j", 1.0)),
        call(("ok", ("work",))),
    ]
    worker.shutdown.assert_called_once()
    conn.close.assert_called_once()


@pytest.mark.parametrize("fd", [None, 4])
def test_unavailable_shared_memory_falls_back_before_copying(monkeypatch, fd):
    segment = Mock(_fd=fd, buf=bytearray(4))
    reserve = Mock(side_effect=OSError("no space"))
    monkeypatch.setattr(shared_inputs, "os", SimpleNamespace(posix_fallocate=reserve))
    monkeypatch.setattr(shared_inputs, "SharedMemory", Mock(return_value=segment))
    with shared_inputs.SharedInputs(1) as shared:
        assert shared.encode(b"data") == b"data"
        assert shared.counts == {"shared_memory_fallbacks": 1}
    if fd is None:
        reserve.assert_not_called()
    else:
        reserve.assert_called_once_with(fd, 0, 4)
    assert segment.buf == bytes(4)
    segment.unlink.assert_called_once()
    segment.close.assert_called_once()


def test_mps_driver_errors_preserve_diagnostics(monkeypatch):
    driver = Mock(NVMLError=OSError)
    driver.nvmlDeviceGetHandleByIndex.side_effect = OSError("offline")
    monkeypatch.setitem(sys.modules, "pynvml", driver)
    with pytest.raises(RuntimeError, match="GPU UUID lookup failed: offline"):
        mps._device_uuids([2])
    driver.nvmlShutdown.assert_called_once()
    cuda = Mock()
    cuda.cuInit.return_value = 100
    monkeypatch.setattr(mps, "ctypes", Mock(CDLL=Mock(return_value=cuda)))
    with pytest.raises(RuntimeError, match="initialization failed with code 100"):
        mps._probe("GPU-1")
    cuda.cuDeviceGetCount.assert_not_called()


def test_mps_does_not_send_pids_to_missing_or_foreign_daemon(monkeypatch, tmp_path):
    monkeypatch.setattr(mps, "sys", SimpleNamespace(platform="linux"))
    monkeypatch.delenv("CUDA_MPS_PIPE_DIRECTORY", raising=False)
    run = Mock()
    monkeypatch.setattr(mps, "subprocess", SimpleNamespace(run=run))
    (tmp_path / f"{mps._CONTROL}.pid").write_text("55", encoding="ascii")
    proc = tmp_path / "proc"
    (proc / "55").mkdir(parents=True)
    (proc / "55" / "exe").touch()
    monkeypatch.setattr(
        mps,
        "Path",
        lambda folder: (
            proc if folder == "/proc" else tmp_path / folder.rsplit("/", 1)[-1]
        ),
    )
    assert not mps._same_namespace(tmp_path)
    assert not mps.terminate_client(1, {})
    monkeypatch.setattr(mps, "_control_root", Mock(side_effect=OSError("busy")))
    assert not mps.terminate_client(1, {})
    run.assert_not_called()
