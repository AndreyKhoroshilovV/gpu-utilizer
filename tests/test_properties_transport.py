"""Transport properties independent of Redis, workers and model execution."""

import asyncio
import hashlib
import json
from copy import deepcopy
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import grpc
import pytest
from hypothesis import example, given
from hypothesis import strategies as st

from gpu_utilizer import GPUTask, GPUUtilizer, JobResult, JobStatus, SubmissionError
from gpu_utilizer.api import client as sdk
from gpu_utilizer.api import rpc_server, wire
from gpu_utilizer.api.rpc_client import chunks
from gpu_utilizer.api.v1 import jobs_pb2 as pb
from gpu_utilizer.api.v1 import jobs_pb2_grpc as rpc
from gpu_utilizer.artifacts import ArtifactStore

_text = st.text(st.characters(exclude_categories=("Cs",)), max_size=24)
_keys = st.one_of(
    st.integers(-(2**63), 2**63 - 1),
    st.booleans(),
    st.none(),
    st.floats(allow_nan=False, allow_infinity=False),
)
_leaf = st.one_of(
    st.none(),
    st.booleans(),
    st.integers(-(2**63), 2**64 - 1),
    st.floats(allow_infinity=False, allow_nan=False),
    _text,
)
_payloads = st.recursive(
    _leaf,
    lambda inner: st.one_of(
        st.lists(inner, max_size=4), st.dictionaries(_text, inner, max_size=4)
    ),
    max_leaves=12,
)


def _result(job_id, value):
    return JobResult(
        job_id=job_id,
        task_id=f"task-{job_id}",
        status=JobStatus.COMPLETED,
        result_data=value,
        model_cache_hit=False,
        retry_count=0,
    )


def _round_trip(data, path, *, resume=None):
    if path == "result":
        row = _result("a", data)
        row.resume_state = resume
        packed = wire.pack_result(row)
        decoded = wire.unpack_result(pb.Result.FromString(packed.SerializeToString()))
        return decoded.result_data, decoded.resume_state
    fields = sdk._payload(GPUTask(model="a", resume_state=resume), data, None)
    msg = wire.submission(fields)
    restored, value = wire.unpack_job(pb.Submission.FromString(msg.SerializeToString()))
    return value, restored.resume_state


@pytest.mark.parametrize("path", ["submission", "result"])
@given(key=_keys, value=_payloads)
@example(key=None, value=None)
@example(key=1e-7, value="🧪")
@example(key=0, value=["мир", None, False, 2**63])
def test_normalized_json_round_trip(path, key, value):
    data = [{"nested": {key: value}}]
    state = {"checkpoints": [{key: value}], "step": 0}
    original = deepcopy((data, state))
    reference = json.loads(json.dumps(original, allow_nan=False))
    actual = _round_trip(data, path, resume=state)
    assert (data, state) == original
    assert json.dumps(actual, sort_keys=True) == json.dumps(reference, sort_keys=True)


@pytest.mark.parametrize("path", ["submission", "result"])
@given(key=_keys)
@example(key=1)
def test_colliding_label_keys_are_rejected_before_data_loss(path, key):
    data = [{"scores": {key: 0.1, json.dumps(key): 0.9}}]
    original = deepcopy(data)
    with pytest.raises(ValueError):
        _round_trip(data, path)
    assert data == original
    with pytest.raises(ValueError):
        _round_trip(None, path, resume={"nested": data})
    assert data == original


@pytest.mark.parametrize("sync", [True, False])
@pytest.mark.parametrize("extra", ["a", "foreign"])
async def test_watch_validates_whole_page_before_exposing_final_result(sync, extra):
    page = pb.Results(
        results=[
            wire.pack_result(_result(key, i)) for i, key in enumerate(["a", extra])
        ]
    )

    async def stream():
        yield page

    with GPUUtilizer("grpc://127.0.0.1:1", max_retries=0) as client:
        call = Mock()
        call.__iter__ = lambda _: iter([page])
        call.__aiter__ = lambda _: stream()
        stub = Mock()
        stub.WatchResults.return_value = call
        rpc = client._rpc
        assert rpc
        with patch.object(type(rpc), "sync" if sync else "aio", stub):
            with pytest.raises(RuntimeError, match="job ID"):
                if sync:
                    client.wait_for_results_sync(["a"])
                else:
                    await client.wait_for_results(["a"])
            call.cancel.assert_called_once()


_edge = st.sampled_from([0, 1, 79, 127, 128, 129, 207, 255, 256, 257, 335, 512, 513])


@given(n=_edge, duplicate=st.integers(1, 63), prefix=_text)
@example(n=127, duplicate=1, prefix="α")
@example(n=128, duplicate=31, prefix="β")
@example(n=129, duplicate=13, prefix="γ")
@example(n=207, duplicate=1, prefix="ветка📚")
@example(n=255, duplicate=1, prefix="α")
@example(n=256, duplicate=17, prefix="β")
@example(n=257, duplicate=2, prefix="x")
def test_watch_keeps_requested_order_and_multiplicity(n, duplicate, prefix):
    unique = [f"{i}:{prefix}" for i in range(n)]
    requested = [*unique, *unique[::duplicate]]
    seen = []

    def watch(ids, _):
        seen.append(ids)
        # Responses arrive in reverse order, with a final short chunk.
        for offset in range(0, len(ids), 128):
            for job in reversed(ids[offset : offset + 128]):
                yield _result(job, job)

    with GPUUtilizer("grpc://127.0.0.1:1") as client:
        assert client._rpc
        with patch.object(client._rpc, "watch_sync", watch):
            results = client.wait_for_results_sync(requested)
    assert [row.result_data for row in results] == requested
    assert [item for page in seen for item in page] == unique
    assert all(1 <= len(page) <= 256 for page in seen)


@given(n=st.integers(257, 512), cut=st.integers(0, 255), mod=st.integers(1, 301))
@example(n=335, cut=78, mod=79)
def test_partial_acceptance_retains_repeated_ids_in_order(n, cut, mod):
    task = GPUTask(model="work")
    accepted_count = 256 + min(n - 257, cut)
    ids = [str(i % mod) for i in range(n)]
    sent = []

    def send(batch):
        offset = len(sent)
        sent.extend(row["input_data"] for row in batch)
        reply = {"job_ids": ids[offset : min(len(sent), accepted_count)]}
        if len(sent) > accepted_count:
            reply["error"] = "queue full"
        return reply

    with GPUUtilizer("grpc://127.0.0.1:1") as client:
        with (
            patch.object(client, "_send_sync", send),
            pytest.raises(SubmissionError) as error,
        ):
            client.submit_batch_sync([task] * n, list(range(n)))
    assert error.value.accepted == ids[:accepted_count]
    assert sent == list(range(n))


@given(
    repeat=st.integers(0, 3),
    delta=st.integers(-2, 2),
    pattern=st.binary(min_size=1, max_size=48),
)
@example(repeat=1, delta=1, pattern=b"\x00\xff")
def test_chunk_roundtrip_with_binary_data(repeat, delta, pattern):
    width = 256 * 1024
    n = max(0, repeat * width + delta)
    data = (pattern * (1 + n // len(pattern)))[:n]
    encoded = [part.SerializeToString() for part in chunks(data)]
    parts = [pb.Chunk.FromString(message).data for message in encoded]
    assert b"".join(parts) == data
    assert [len(part) for part in parts] == [
        min(width, n - i) for i in range(0, n, width)
    ]
    assert all(len(message) <= wire.MESSAGE_BYTES for message in encoded)


@pytest.fixture
async def loopback(tmp_path):
    """Run real v1 codecs, handlers and SDK against deterministic queue responses."""
    queue = Mock(max_request_bytes=wire.MESSAGE_BYTES)
    access = Mock(check=AsyncMock(), prepare=AsyncMock(side_effect=lambda jobs: jobs))
    service = Mock(
        scheduler=Mock(is_running=True, lost_ownership=asyncio.Event()),
        is_running=True,
        queue_manager=queue,
        auth=Mock(bearer=AsyncMock()),
        settings=SimpleNamespace(max_artifact_mb=1),
    )
    service.auth.bearer.return_value = Mock()
    service.tenancy.access.return_value = access
    server = grpc.aio.server(options=wire.OPTIONS)
    rpc.add_JobsServicer_to_server(rpc_server.Jobs(service), server)
    port = server.add_insecure_port("127.0.0.1:0")
    assert port
    with TemporaryDirectory(dir=tmp_path) as root:
        access.artifacts.return_value = ArtifactStore(root)
        await server.start()
        try:
            async with GPUUtilizer(f"grpc://127.0.0.1:{port}", max_retries=0) as client:
                yield client, queue
        finally:
            await server.stop(0)


def _encoded_size(rows):
    return len(
        pb.Results(results=[wire.pack_result(row) for row in rows]).SerializeToString()
    )


@pytest.mark.integration
async def test_loopback_actual_message_boundaries(loopback):
    client, queue = loopback
    limit = 16 * 1024 * 1024
    assert dict(wire.OPTIONS) == {
        "grpc.max_send_message_length": limit,
        "grpc.max_receive_message_length": limit,
    }
    row = _result("b", "x" * limit)
    overhead = _encoded_size([row]) - limit

    async def watch(ids):
        yield [row]

    queue.watch_results = watch
    queue.get_results = AsyncMock(side_effect=lambda ids: [row])
    for delta in (-1, 0, 1):
        row.result_data = "x" * (limit - overhead + delta)
        assert _encoded_size([row]) == limit + delta
        for read in (client.get_results, client.wait_for_results):
            if delta <= 0:
                actual = await read(["b"])
                assert len(actual) == 1 and actual[0].result_data == row.result_data
            else:
                with pytest.raises(grpc.aio.AioRpcError) as error:
                    await read(["b"])
                assert error.value.code() == grpc.StatusCode.RESOURCE_EXHAUSTED


@pytest.mark.integration
async def test_loopback_207_results_cross_a_real_stream_boundary(loopback):
    client, queue = loopback
    ids = [f"{i:03d}" for i in range(207)]
    width = wire.MESSAGE_BYTES // 128 - 128
    payload = "x" * width

    async def watch(requested):
        yield [_result(job, job + payload) for job in requested]

    queue.watch_results = watch
    assert client._rpc
    received = []
    counts = []
    async for page in client._rpc.aio.WatchResults(pb.JobIds(job_ids=ids), timeout=10):
        assert len(page.SerializeToString()) <= wire.MESSAGE_BYTES
        counts.append(len(page.results))
        for item in page.results:
            row = wire.unpack_result(item)
            assert row.result_data == row.job_id + payload
            received.append(row.job_id)
    assert counts == [128, 79]
    assert received == ids


@pytest.mark.integration
@pytest.mark.parametrize("sync", [False, True])
async def test_loopback_valid_jobs_split_at_encoded_submission_limit(loopback, sync):
    client, queue = loopback
    pages = []

    async def submit(jobs):
        pages.append([task.task_id for task, _ in jobs])
        return pages[-1], None

    queue.submit_batch = submit
    tasks = [GPUTask(model="work", task_id=str(i)) for i in range(2)]
    body = "x" * (wire.MESSAGE_BYTES // 2)
    requests = [wire.submission(sdk._payload(task, body, None)) for task in tasks]
    assert all(
        len(pb.SubmissionBatch(jobs=[item]).SerializeToString()) <= wire.MESSAGE_BYTES
        for item in requests
    )
    assert (
        len(pb.SubmissionBatch(jobs=requests).SerializeToString()) > wire.MESSAGE_BYTES
    )
    if sync:
        result = await asyncio.to_thread(client.submit_batch_sync, tasks, [body, body])
    else:
        result = await client.submit_batch(tasks, [body, body])
    assert result == ["0", "1"]
    assert pages == [["0"], ["1"]]


@pytest.mark.integration
async def test_loopback_one_oversized_submission_preserves_accepted_ids(loopback):
    client, queue = loopback
    first = [GPUTask(model="work", task_id=str(i)) for i in range(256)]
    prefix = [task.task_id for task in first]
    queue.submit_batch = AsyncMock(return_value=(prefix, None))
    with pytest.raises(SubmissionError) as err:
        await client.submit_batch(
            [*first, GPUTask(model="oversized")],
            [*range(256), "x" * wire.MESSAGE_BYTES],
        )
    assert err.value.accepted == prefix
    assert queue.submit_batch.await_count == 1


@pytest.mark.integration
async def test_loopback_stream_cancelled_between_pages(loopback):
    client, queue = loopback
    second, closed = asyncio.Event(), asyncio.Event()
    calls = []

    async def watch(ids):
        calls.append(ids)
        if len(calls) == 1:
            yield [_result(job, job) for job in reversed(ids)]
        else:
            second.set()
            try:
                await asyncio.Event().wait()
            finally:
                closed.set()

    queue.watch_results = watch
    ids = list(map(str, range(513)))
    reader = asyncio.create_task(client.wait_for_results(ids))
    try:
        await asyncio.wait_for(second.wait(), 5)
    finally:
        reader.cancel()
        with pytest.raises(asyncio.CancelledError):
            await reader
    await asyncio.wait_for(closed.wait(), 5)
    assert calls == [ids[:256], ids[256:512]]


@pytest.mark.integration
async def test_loopback_binary_digest_and_size_limit(loopback):
    client, _ = loopback
    for data in (b"", bytes(range(256)) * 1024 + b"\xff", bytes(range(256)) * 4096):
        ref = await client.upload(data)
        assert ref == "artifact://" + hashlib.sha256(data).hexdigest()
        assert await client.download(ref) == data
    with pytest.raises(grpc.aio.AioRpcError) as error:
        await client.upload(b"x" * (1024**2 + 1))
    assert error.value.code() == grpc.StatusCode.RESOURCE_EXHAUSTED
