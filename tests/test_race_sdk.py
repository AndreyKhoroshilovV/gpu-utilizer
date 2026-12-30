"""Deterministic API delivery and agent shutdown interleavings."""

import asyncio
import multiprocessing
import os
import threading
from contextlib import aclosing
from types import SimpleNamespace

import fakeredis
import httpx
import pytest
from redis.asyncio.client import PubSub

from gpu_utilizer import GPUTask, GPUUtilizer
from gpu_utilizer.api import client as sdk
from gpu_utilizer.api.server import GPUUtilizerServer, create_app
from gpu_utilizer.artifacts import ArtifactStore
from gpu_utilizer.config import Settings
from gpu_utilizer.core.queue_manager import QueueManager
from gpu_utilizer.core.scheduler import GPUScheduler
from gpu_utilizer.models.task import JobResult, JobStatus
from gpu_utilizer.workers import standalone_worker

pytestmark = pytest.mark.integration


@pytest.fixture
def backend(scheduler_queue, tmp_path, monkeypatch):
    url = os.getenv("GPU_UTILIZER_TEST_REDIS_URL")
    if not url:
        fake = fakeredis.FakeServer()
        monkeypatch.setattr(
            "gpu_utilizer.core.queue_manager.redis_async.from_url",
            lambda *a, **k: fakeredis.FakeAsyncRedis(server=fake),
        )
    return Settings(
        _env_file=None,
        api_only=True,
        gpu_ids=[],
        grpc_host="127.0.0.1",
        grpc_port=0,
        workers=1,
        artifact_ttl=0,
        allow_unauthenticated=True,
        redis_url=url or "redis://localhost",
        namespace=scheduler_queue.queue_prefix,
        artifact_root=str(tmp_path),
    )


def _resources():
    return (
        asyncio.all_tasks(),
        set(threading.enumerate()),
        {p.pid for p in multiprocessing.active_children()},
    )


@pytest.mark.parametrize(
    "order", ["waiter", "owner", "repeated", "control", "before-start"]
)
async def test_standalone_stop_then_restart(backend, monkeypatch, race, order):
    """Every completed stop must release the current generation only."""
    monkeypatch.setattr(standalone_worker, "get_settings", lambda: backend)
    worker = standalone_worker.StandaloneWorker(gpu_ids=[0])
    q = worker.queue_manager
    # Use the API-only scheduler to exercise real Redis tasks without a GPU.
    worker.scheduler = GPUScheduler(q, gpu_ids=[], api_only=True)
    disconnect = q.disconnect
    stopping, release = asyncio.Event(), asyncio.Event()
    before = _resources()
    tasks = []

    async def hold_disconnect():
        race.mark("draining", owner="agent")
        stopping.set()
        await release.wait()
        await disconnect()

    if order in ("waiter", "owner"):
        monkeypatch.setattr(q, "disconnect", hold_disconnect)
    async with asyncio.timeout(6):
        try:
            if order == "before-start":
                await worker.stop()
                race.mark("stop-before-start")
            run = asyncio.create_task(worker.start())
            tasks.append(run)
            await worker.ready.wait()
            race.mark("ready", owner="agent")
            assert not worker.shutdown.is_set()
            listeners = q._listener, q._lease_task, worker.scheduler.cluster._loop
            assert all(t and not t.done() for t in listeners)
            stop = asyncio.create_task(worker.stop())
            tasks.append(stop)
            if order in ("waiter", "owner"):
                await stopping.wait()
                assert not stop.done()
                cancelled = run if order == "owner" else stop
                cancelled.cancel()
                race.mark("cancel-" + order)
                release.set()
                with pytest.raises(asyncio.CancelledError):
                    await cancelled
                await (stop if order == "owner" else run)
            else:
                await asyncio.gather(stop, run)
            race.mark("stopped")
            assert worker.stopped.is_set() and not worker.is_running
            assert all(t and t.done() for t in listeners)
            assert q._redis is q._listener is q._lease_task is None
            if order == "repeated":
                await worker.stop()
                race.mark("second-stop-after-drain")
            restart = asyncio.create_task(worker.start())
            tasks.append(restart)
            await worker.ready.wait()
            race.mark("restart", owner="agent")
            assert not worker.shutdown.is_set()
            assert worker.is_running and not restart.done()
            await worker.stop()
            await restart
            race.mark("restart-stopped")
        finally:
            release.set()
            worker.shutdown.set()
            await asyncio.gather(*tasks, return_exceptions=True)
            await disconnect()
    for now, original in zip(_resources(), before, strict=True):
        assert now <= original


@pytest.mark.parametrize("cancel", [True, False])
async def test_two_agent_stops_while_starting(backend, monkeypatch, race, cancel):
    """Two stop callers arrive after connecting and before the scheduler starts."""
    monkeypatch.setattr(standalone_worker, "get_settings", lambda: backend)
    worker = standalone_worker.StandaloneWorker(gpu_ids=[0])
    q = worker.queue_manager
    worker.scheduler = GPUScheduler(q, gpu_ids=[], api_only=True)
    entered, release = asyncio.Event(), asyncio.Event()
    before = _resources()
    start = worker.scheduler.start

    async def hold():
        race.mark("starting", owner="agent")
        entered.set()
        await release.wait()
        await start()

    async def stop(requested):
        requested.set()
        await worker.stop()

    monkeypatch.setattr(worker.scheduler, "start", hold)
    async with asyncio.timeout(6):
        run = asyncio.create_task(worker.start())
        stops = []
        try:
            await entered.wait()
            assert not worker.ready.is_set()
            for label in ("first-stop", "second-stop"):
                requested = asyncio.Event()
                stops.append(asyncio.create_task(stop(requested)))
                await requested.wait()
                race.mark(label)
            assert worker.shutdown.is_set() and all(not t.done() for t in stops)
            if cancel:
                stops[0].cancel()
                with pytest.raises(asyncio.CancelledError):
                    await stops[0]
                race.mark("first-waiter-cancelled")
            release.set()
            await stops[1]
            assert worker.stopped.is_set() and not worker.is_running
            assert q._listener is q._lease_task is q._redis is None
            if not cancel:
                await stops[0]
            await run
            race.mark("all-released")
        finally:
            release.set()
            worker.shutdown.set()
            await asyncio.gather(run, *stops, return_exceptions=True)
            await q.disconnect()
    for now, original in zip(_resources(), before, strict=True):
        assert now <= original


@pytest.mark.parametrize("stage", ["subscribe", "handle_message", "renew_leases"])
@pytest.mark.parametrize("order", ["completed", "pending"])
async def test_disconnect_at_redis_completion(backend, monkeypatch, race, stage, order):
    """A completed wait_for may win over Task.cancel on Python 3.11."""
    q = QueueManager(**backend.queue_options())
    q.reap_interval = 0.05
    gate = asyncio.get_running_loop().create_future()
    waiting = asyncio.Event()
    target = q if stage == "renew_leases" else PubSub
    original = getattr(target, stage)

    async def delayed(*args, **kwargs):
        result = await original(*args, **kwargs)
        if (
            asyncio.current_task() in (q._listener, q._lease_task)
            and not waiting.is_set()
        ):
            race.mark("redis-reply", owner=stage)
            waiting.set()
            await asyncio.wait_for(gate, 2)
            race.mark("reply-returned")
        return result

    async def stop():
        # Complete the inner future and request cancellation in the same tick.
        if order == "completed":
            gate.set_result(None)
            race.mark("io-complete")
        race.mark("disconnect")
        await q.disconnect()

    monkeypatch.setattr(target, stage, delayed)
    async with asyncio.timeout(6):
        await q.connect()
        owned = q._listener, q._lease_task
        closing = None
        try:
            await waiting.wait()
            closing = asyncio.create_task(stop())
            done, _ = await asyncio.wait([closing], timeout=1)
            if not done:
                race.record("disconnect-timeout")
            assert done, "Redis maintenance task survived disconnect"
            await closing
            assert all(t and t.done() for t in owned)
            assert q._redis is None
            race.mark("closed")
        finally:
            for task in owned:
                if task and not task.done():
                    task.cancel()
            if closing:
                await asyncio.gather(closing, return_exceptions=True)
            await q.disconnect()


@pytest.mark.parametrize(
    "order", ["starting", "restart", "two", "cancel-first", "cancel-second", "control"]
)
async def test_server_lifecycle_generations(backend, monkeypatch, race, order):
    """Block inside the lifecycle lock, then queue a second operation."""
    backend.grpc_enabled = False
    server = GPUUtilizerServer(settings=backend)
    held, requested, release = asyncio.Event(), asyncio.Event(), asyncio.Event()
    before = _resources()
    tasks = []

    async def hold():
        race.mark("pause", owner="startup" if order == "starting" else "shutdown")
        held.set()
        await release.wait()

    async def second():
        race.mark("request-restart" if order == "restart" else "request-stop")
        requested.set()
        if order == "restart":
            await server.startup()
        else:
            await server.shutdown()

    async with asyncio.timeout(6):
        try:
            if order == "starting":
                connect = QueueManager.connect

                async def pause_start(q):
                    await connect(q)
                    await hold()

                monkeypatch.setattr(QueueManager, "connect", pause_start)
                tasks.append(asyncio.create_task(server.startup()))
                await held.wait()
            else:
                await server.startup()
            q = server.queue_manager
            assert q and q._lease_task and q._listener
            owned = [q._lease_task, q._listener, *server.operations.tasks]
            if order == "control":
                await server.shutdown()
                await server.shutdown()
            else:
                if order != "starting":
                    disconnect = q.disconnect

                    async def pause_stop():
                        await hold()
                        await disconnect()

                    monkeypatch.setattr(q, "disconnect", pause_stop)
                    tasks.append(asyncio.create_task(server.shutdown()))
                    await held.wait()
                tasks.append(asyncio.create_task(second()))
                await requested.wait()
                assert all(not t.done() for t in tasks)
                if order in ("cancel-first", "cancel-second"):
                    cancelled = tasks[int(order == "cancel-second")]
                    cancelled.cancel()
                    race.mark(order)
                    release.set()
                    with pytest.raises(asyncio.CancelledError):
                        await cancelled
                    await tasks[int(order == "cancel-first")]
                else:
                    release.set()
                    await asyncio.gather(*tasks)
            assert all(t.done() for t in owned)
            assert q._listener is q._lease_task is q._redis is None
            assert server.is_running == (order == "restart")
            race.mark("first-generation-released")
            await server.startup()
            assert server.queue_manager and server.queue_manager is not q
            assert await server.queue_manager.db.ping()
            await server.shutdown()
            race.mark("restart-stopped")
            assert not server.operations.tasks and server.queue_manager is None
        finally:
            release.set()
            await asyncio.gather(*tasks, return_exceptions=True)
            await server.shutdown()
    for now, original in zip(_resources(), before, strict=True):
        assert now <= original


@pytest.mark.parametrize("kind", ["state", "result"])
@pytest.mark.parametrize("order", ["completed", "pending"])
async def test_cancel_subscriber_at_redis_completion(
    scheduler_queue, race, monkeypatch, kind, order
):
    """Unsubscribe even when a nested wait returns its last read on cancel."""
    q = scheduler_queue
    jid = await q.submit_task(GPUTask(model="test"))
    method = "get_job_info" if kind == "state" else "get_results"
    original = getattr(q, method)
    gate = asyncio.get_running_loop().create_future()
    waiting = asyncio.Event()

    async def delayed(*args, **kwargs):
        result = await original(*args, **kwargs)
        if not waiting.is_set():
            race.mark("redis-reply", owner=kind)
            waiting.set()
            await asyncio.wait_for(gate, 2)
            race.mark("reply-returned")
        return result

    async def consume():
        stream = q.watch_job(jid) if kind == "state" else q.watch_results([jid])
        async with aclosing(stream):
            async for _ in stream:
                race.mark("delivered")

    monkeypatch.setattr(q, method, delayed)
    async with asyncio.timeout(6):
        reader = asyncio.create_task(consume())
        try:
            await waiting.wait()
            waiters = q._state_waiters if kind == "state" else q._result_waiters
            assert jid in waiters
            if order == "completed":
                gate.set_result(None)
                race.mark("io-complete")
            reader.cancel()
            race.mark("cancel")
            done, _ = await asyncio.wait([reader], timeout=1)
            if not done:
                race.record("unsubscribe-timeout")
            assert done, "Cancelled subscriber kept waiting for more updates"
            with pytest.raises(asyncio.CancelledError):
                await reader
            assert jid not in waiters
            race.mark("unsubscribed")
        finally:
            reader.cancel()
            await asyncio.gather(reader, return_exceptions=True)
            await q.cancel_job(jid)


async def test_cancel_state_watch_at_notification(scheduler_queue, race):
    """Deliver a wakeup while the reader cancels the subscription."""
    q = scheduler_queue
    jid = await q.submit_task(GPUTask(model="test"))
    delivered = asyncio.Event()

    async def consume():
        async with aclosing(q.watch_job(jid)) as states:
            async for row in states:
                assert row["status"] == "queued"
                delivered.set()

    async with asyncio.timeout(6):
        reader = asyncio.create_task(consume())
        try:
            await delivered.wait()
            race.mark("delivered", owner="watch")
            for notify in q._state_waiters[jid]:
                notify(jid)
            race.mark("notification")
            # Queue cancellation in the same loop turn as the wakeup.
            asyncio.get_running_loop().call_soon(reader.cancel)
            done, _ = await asyncio.wait([reader], timeout=1)
            if not done:
                race.record("unsubscribe-timeout")
            assert done, "Cancelled subscriber kept waiting after a notification"
            with pytest.raises(asyncio.CancelledError):
                await reader
            assert jid not in q._state_waiters
            race.mark("unsubscribed")
        finally:
            reader.cancel()
            await asyncio.gather(reader, return_exceptions=True)
            await q.cancel_job(jid)


@pytest.fixture(params=["http", "grpc"])
async def transport(request, backend):
    backend.grpc_enabled = request.param == "grpc"
    server = GPUUtilizerServer(settings=backend)
    async with asyncio.timeout(8):
        await server.startup()
    q = server.queue_manager
    assert q
    try:
        if backend.grpc_enabled:
            client = GPUUtilizer(f"grpc://127.0.0.1:{server.grpc_port}")
        else:
            client = GPUUtilizer("http://queue")
            app = create_app(server_instance=server)
            client._options["transport"] = httpx.ASGITransport(app=app)
        async with client:
            yield client, q, server.artifacts
    finally:
        async with asyncio.timeout(8):
            await server.shutdown()
        assert not q._result_waiters and not q._state_waiters
        assert q._listener is q._lease_task is q._redis is None


async def _finish(q, jid, url=None):
    _, task, _ = await q.claim_task(jid, "worker")
    result = JobResult(
        job_id=jid,
        task_id=task.task_id,
        status=JobStatus.COMPLETED,
        result_url=url,
        result_data=42 if url is None else None,
    )
    assert await q.complete_task(jid, result)


@pytest.mark.parametrize(
    "order", ["before-receipt", "subscribed", "empty-snapshot", "timeout", "control"]
)
async def test_sdk_commit_vs_subscription(transport, race, monkeypatch, order):
    client, q, _ = transport
    entered, release = asyncio.Event(), asyncio.Event()
    task = GPUTask(model="test", idempotency_key="single")
    submit, results = q.submit_task, q.get_results
    accepted = []

    async def pause_submit(*args, **kwargs):
        jid = await submit(*args, **kwargs)
        accepted.append(jid)
        race.mark("accepted", owner="queue")
        entered.set()
        await release.wait()
        return jid

    async def pause_read(ids):
        assert jid in q._result_waiters
        if order == "empty-snapshot" and not entered.is_set():
            rows = await results(ids)
            assert rows == [None]
            race.mark("empty-snapshot")
            entered.set()
            await release.wait()
            return rows
        race.mark("subscribed", owner="watch")
        entered.set()
        await release.wait()
        return await results(ids)

    calls = []
    async with asyncio.timeout(8):
        try:
            if order == "before-receipt":
                monkeypatch.setattr(q, "submit_task", pause_submit)
                submitting = asyncio.create_task(client.submit(task))
                calls.append(submitting)
                await entered.wait()
                jid = accepted[0]
                await _finish(q, jid)
                race.mark("commit")
                release.set()
                assert await submitting == jid
            else:
                jid = await client.submit(task)
            race.mark("receipt")
            if order in ("subscribed", "empty-snapshot", "timeout"):
                monkeypatch.setattr(q, "get_results", pause_read)
                clock = [0]
                if order == "timeout":
                    monkeypatch.setattr(
                        sdk, "time", SimpleNamespace(perf_counter=lambda: clock[0])
                    )
                waiting = asyncio.create_task(client.wait_for_result(jid, timeout=5))
                calls.append(waiting)
                await entered.wait()
                if order == "timeout":
                    clock[0] = 6
                    race.mark("wait-deadline")
                await _finish(q, jid)
                race.mark("commit")
                release.set()
                if order == "timeout":
                    with pytest.raises(TimeoutError):
                        await waiting
                else:
                    assert (await waiting).result_data == 42
                monkeypatch.setattr(q, "get_results", results)
            elif order == "control":
                await _finish(q, jid)
                race.mark("commit")
            assert await client.submit(task) == jid
            values = await client.wait_for_results([jid, jid], timeout=5)
            assert [(r.job_id, r.result_data) for r in values] == [(jid, 42)] * 2
            race.mark("reread")
        finally:
            release.set()
            await asyncio.gather(*calls, return_exceptions=True)


@pytest.mark.parametrize("order", ["finish", "timeout", "cancel", "control"])
async def test_sdk_artifact_in_flight(transport, race, monkeypatch, order):
    """A late or interrupted download must not expose partial or stale bytes."""
    client, q, store = transport
    payload = b"x" * (256 * 1024) + b"tail"
    between, release, closed = asyncio.Event(), asyncio.Event(), asyncio.Event()
    stream = ArtifactStore.stream

    async def pause_stream(self, url, chunk_size):
        try:
            async with aclosing(stream(self, url, chunk_size)) as chunks:
                yield await anext(chunks)
                race.mark("first-chunk", owner="artifact")
                between.set()
                await release.wait()
                async for chunk in chunks:
                    yield chunk
        finally:
            closed.set()

    async with asyncio.timeout(8):
        jid = await client.submit(GPUTask(model="test"))
        await _finish(q, jid, store.put(payload))
        race.mark("commit")
        job = client.job(jid)
        if order != "control":
            clock = [0]
            if order == "timeout":
                monkeypatch.setattr(
                    sdk, "time", SimpleNamespace(perf_counter=lambda: clock[0])
                )
            monkeypatch.setattr(ArtifactStore, "stream", pause_stream)
            download = asyncio.create_task(job.aget(5))
            try:
                await between.wait()
                assert not download.done()
                if order == "cancel":
                    download.cancel()
                    race.mark("cancel-reader")
                    with pytest.raises(asyncio.CancelledError):
                        await download
                else:
                    if order == "timeout":
                        clock[0] = 6
                        race.mark("download-deadline")
                    release.set()
                    if order == "timeout":
                        with pytest.raises(TimeoutError):
                            await download
                    else:
                        assert await download == payload
                await closed.wait()
                race.mark("closed")
            finally:
                release.set()
                await asyncio.gather(download, return_exceptions=True)
                monkeypatch.setattr(ArtifactStore, "stream", stream)
        assert await job.aget(5) == payload
        race.mark("intact-download")
