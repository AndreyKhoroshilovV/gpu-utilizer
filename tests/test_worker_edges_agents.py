"""Shutdown, lost leases and terminal failures in the execution agents."""

import asyncio
import runpy
import sys
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import fakeredis
import httpx
import pytest

from gpu_utilizer.workers import llm_agent as llm
from gpu_utilizer.workers import standalone_worker as stand


@pytest.fixture
async def queue():
    queue = llm.QueueManager()
    queue.bind_redis(fakeredis.FakeAsyncRedis())
    yield queue
    await queue.disconnect()


def job():
    return llm.GPUTask(model="local", handler="llm.generate", max_retries=0)


def agent_for(queue, serve):
    return llm.LLMAgent(
        queue, "http://localhost/v1", "local", 1, transport=httpx.MockTransport(serve)
    )


@pytest.mark.parametrize(
    "error,code",
    [
        (httpx.ConnectError("offline"), "LLM_UNAVAILABLE"),
        (RuntimeError("transport broke"), "LLM_CLIENT_ERROR"),
        (None, "LLM_RESPONSE_ERROR"),
        (None, "DEADLINE_EXCEEDED"),
    ],
)
async def test_failed_completions_release_slot(queue, error, code):
    def respond(request):
        if error:
            raise error
        return httpx.Response(200, json={"choices": [{"text": 1}]})

    respond_mock = Mock(side_effect=respond)
    agent = agent_for(queue, respond_mock)
    async with agent.client:
        task = job()
        jid = await queue.submit_task(task, "prompt")
        if code == "DEADLINE_EXCEEDED":
            assert await queue.claim_task(jid, "test")
            task.deadline = datetime.now(timezone.utc) - timedelta(seconds=1)
            await agent._execute(jid, queue.attempt_id(jid), "test", task, "prompt")
            respond_mock.assert_not_called()
        else:
            await agent._fill()
            await agent._drain(3)
            respond_mock.assert_called_once()
        assert (await queue.get_result(jid)).error_code == code
        assert agent.metrics.counters["execution_errors"] == 1
        assert not agent.active and queue.attempt_id(jid) is None


@pytest.mark.parametrize("text", ["ok", None])
async def test_stale_completion_never_increments_outcomes(queue, text):
    async def cancel_before_response(request):
        assert await queue.cancel_job(jid)
        return httpx.Response(200, json={"choices": [{"text": text}]})

    agent = agent_for(queue, cancel_before_response)
    async with agent.client:
        jid = await queue.submit_task(job(), "stale")
        await agent._fill()
        await agent.active[jid].run
        await agent._check()
        assert not agent.active
        assert (await queue.get_job_info(jid))["status"] == "cancelled"
        assert not agent.metrics.total_ms


async def test_lost_claim_and_shutdown_during_claim(queue, monkeypatch):
    agent = agent_for(queue, Mock())
    async with agent.client:
        task = job()
        jid = await queue.submit_task(task, "prompt")
        claim = queue.claim_task
        for record in [None, (jid, task, "prompt")]:
            monkeypatch.setattr(queue, "claim_task", AsyncMock(return_value=record))
            await agent._fill()
            assert not agent.active

        async def shutdown(*args):
            record = await claim(*args)
            agent.stop()
            return record

        monkeypatch.setattr(queue, "claim_task", shutdown)
        await agent._fill()
        assert not agent.active and await queue.pending_count() == 1
        assert queue.attempt_id(jid) is None


async def test_abandoned_attempt_requeued_after_exception(queue):
    agent = agent_for(queue, Mock())
    async with agent.client:
        task = job()
        jid = await queue.submit_task(task, "prompt")
        assert await queue.claim_task(jid, "worker")
        run = asyncio.create_task(AsyncMock(side_effect=OSError("lost"))())
        await asyncio.gather(run, return_exceptions=True)
        agent.active[jid] = llm.Active(0, task.task_id, queue.attempt_id(jid), run)
        await agent._check()
        assert not agent.active and await queue.pending_count() == 1


@pytest.mark.parametrize("registered", [True, False])
async def test_registration_failure_stops_agent(queue, monkeypatch, registered):
    with pytest.raises(ValueError, match="model"):
        llm.LLMAgent(queue, "http://localhost", " ", 1)
    agent = agent_for(queue, Mock())
    agent.registry = SimpleNamespace(
        acquire=AsyncMock(),
        publish=AsyncMock(return_value=registered),
        release=AsyncMock(),
    )
    if registered:
        with monkeypatch.context() as patch:
            patch.setattr(
                llm,
                "asyncio",
                SimpleNamespace(sleep=AsyncMock(), wait_for=asyncio.wait_for),
            )
            agent.registry.publish.side_effect = OSError("offline")
            await agent._heartbeat()
            assert agent.lost and agent.stopping.is_set()
            agent.registry.publish.side_effect = None
    with pytest.raises(
        RuntimeError, match="lost its registration" if registered else "Cannot register"
    ):
        await agent.run()
    agent.registry.release.assert_awaited_once()
    assert agent.client.is_closed


@pytest.fixture
def standalone(monkeypatch):
    scheduler = SimpleNamespace(
        agent_id="a",
        gpu_ids=[0],
        start=AsyncMock(),
        stop=AsyncMock(),
        worker_pool=object(),
        lost_ownership=asyncio.Event(),
    )
    queue = SimpleNamespace(connect=AsyncMock(), disconnect=AsyncMock())
    config = stand.Settings(_env_file=None, allow_unauthenticated=True, gpu_ids=[0])
    monkeypatch.setattr(stand, "get_settings", lambda: config)
    monkeypatch.setattr(stand, "QueueManager", lambda **_: queue)
    monkeypatch.setattr(stand, "GPUScheduler", lambda **_: scheduler)
    return stand.StandaloneWorker()


async def test_standalone_can_restart_and_surfaces_lost_gpu(standalone):
    worker = standalone
    run = asyncio.create_task(worker.start())
    await asyncio.wait_for(worker.ready.wait(), 2)
    assert worker.worker_pool is worker.scheduler.worker_pool
    with pytest.raises(RuntimeError, match="already"):
        await worker.start()
    await worker.stop()
    await run
    assert not worker.shutdown.is_set()
    run = asyncio.create_task(worker.start())
    await asyncio.wait_for(worker.ready.wait(), 2)
    worker.scheduler.lost_ownership.set()
    with pytest.raises(RuntimeError, match="Lost GPU lease"):
        await run
    assert worker.stopped.is_set() and not worker.is_running


async def test_disconnect_error_always_wakes_stop_waiters(standalone):
    standalone.queue_manager.disconnect.side_effect = OSError("offline")
    run = asyncio.create_task(standalone.start())
    await asyncio.wait_for(standalone.ready.wait(), 2)
    stop = asyncio.create_task(standalone.stop())
    with pytest.raises(OSError, match="offline"):
        await run
    await asyncio.wait_for(stop, 2)
    assert standalone.stopped.is_set() and not standalone.is_running


@pytest.mark.parametrize("module", [llm, stand])
async def test_cli_signals_restored_after_start_failure(module, monkeypatch):
    original = {2: Mock(), 15: Mock()}
    handlers = original.copy()

    def install(sig, callback):
        old = handlers[sig]
        handlers[sig] = callback
        return old

    monkeypatch.setattr(
        module, "signal", SimpleNamespace(signal=install, SIGINT=2, SIGTERM=15)
    )
    stopped = asyncio.Event()

    async def run(**kwargs):
        handlers[15](15, None)
        await asyncio.sleep(0)
        assert stopped.is_set()
        raise RuntimeError("lost")

    if module is llm:
        manager = SimpleNamespace(connect=AsyncMock(), disconnect=AsyncMock())
        monkeypatch.setattr(
            module,
            "get_settings",
            lambda: SimpleNamespace(queue_options=dict, agent_id="a", shutdown_grace=1),
        )
        monkeypatch.setattr(module, "QueueManager", Mock(return_value=manager))
        monkeypatch.setattr(
            module,
            "LLMAgent",
            Mock(return_value=SimpleNamespace(run=run, stop=stopped.set)),
        )
        args = ("http://localhost", "local", 1)
    else:
        monkeypatch.setattr(
            module,
            "StandaloneWorker",
            Mock(return_value=SimpleNamespace(start=run, shutdown=stopped)),
        )
        args = ()
    with pytest.raises(RuntimeError, match="lost"):
        await module.run_agent(*args)
    assert handlers == original


def test_standalone_module_exposes_cli_help(monkeypatch, capsys):
    monkeypatch.delitem(sys.modules, stand.__name__)
    monkeypatch.setattr(sys, "argv", ["agent", "--help"])
    with pytest.raises(SystemExit) as result:
        runpy.run_module(stand.__name__, run_name="__main__")
    assert result.value.code == 0
    help_text = capsys.readouterr().out
    assert "--gpu-ids" in help_text and "--mig-uuid" in help_text


def test_standalone_command_line(monkeypatch):
    run = AsyncMock()
    monkeypatch.setattr(
        stand, "get_settings", lambda: SimpleNamespace(log_level="INFO")
    )
    monkeypatch.setattr(stand, "logging", Mock())
    monkeypatch.setattr(stand, "run_agent", run)
    monkeypatch.setattr(
        sys, "argv", ["agent", "--worker-id", "gpu", "--gpu-ids", "0", "2"]
    )
    stand.main()
    run.assert_awaited_once_with("gpu", [0, 2], None)
