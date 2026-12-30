"""Exercise SDK adapters at the HTTP and protobuf boundaries without a server."""

import hashlib
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import grpc
import httpx
import pytest

from gpu_utilizer.api import client as sdk
from gpu_utilizer.api.client import (
    GPUUtilizer,
    HandlerSubmission,
    JobGroup,
    SubmissionError,
)
from gpu_utilizer.api.rpc_client import GrpcTransport
from gpu_utilizer.api.v1 import jobs_pb2 as pb
from gpu_utilizer.models.task import GPUTask

READY = {"job_id": "j", "task_id": "t", "status": "completed"}


def http_client(handler):
    client = GPUUtilizer("http://queue.test")
    client._options["transport"] = httpx.MockTransport(handler)
    return client


def test_binary_submission_and_handle_download_keep_artifacts_out_of_payload():
    original = bytearray(b"audio")
    task = GPUTask(model="speaker")
    ref = "artifact://" + hashlib.sha256(original).hexdigest()
    decoded = hashlib.sha256(b"decoded").hexdigest()
    paths = []

    def respond(request):
        paths.append(request.url.path)
        if request.url.path == "/artifacts":
            assert request.content == bytes(original)
            return httpx.Response(200, json={"url": ref})
        if request.url.path == "/jobs":
            payload = json.loads(request.content)
            assert "input_data" not in payload and payload["task"]["input_url"] == ref
            return httpx.Response(200, json={"job_id": "j"})
        if request.url.path == "/results":
            assert json.loads(request.content) == ["j"]
            return httpx.Response(
                200, json=[dict(READY, result_url="artifact://" + decoded)]
            )
        return httpx.Response(200, content=b"decoded")

    with http_client(respond) as client:
        job = client.job(client.submit_sync(task, original))
        assert job.get() == b"decoded"
    assert task.input_url is None
    assert paths == ["/artifacts", "/jobs", "/results", "/artifacts/" + decoded]


def test_sync_wait_falls_back_to_polling_and_restores_duplicates():
    paths = []
    replies = iter(
        [httpx.Response(405), httpx.Response(404), httpx.Response(200, json=READY)]
    )

    def respond(request):
        paths.append(request.url.path)
        return next(replies)

    with http_client(respond) as client:
        results = client.wait_for_results_sync(["j", "j"], poll_interval=0)
        assert [r.job_id for r in results] == ["j", "j"]
    assert paths == ["/results", "/jobs/j/result", "/jobs/j/result"]


@pytest.mark.parametrize("expected", [httpx.ReadTimeout, httpx.HTTPStatusError])
async def test_batch_poll_preserves_transport_failures(expected):
    def respond(request):
        assert request.url.path == "/results"
        if expected is httpx.ReadTimeout:
            raise httpx.ReadTimeout("early timeout")
        return httpx.Response(403)

    async with http_client(respond) as client:
        with pytest.raises(expected):
            client.wait_for_results_sync(["j"])
        with pytest.raises(expected):
            await client.wait_for_results(["j"])


async def test_async_http_paths_quote_identifiers_and_separate_schedules():
    routes = {
        ("GET", b"/jobs?limit=3"): {"jobs": [READY]},
        ("GET", b"/groups/team%20%231"): {"jobs": [READY]},
        ("DELETE", b"/schedules/j"): {"cancelled": True},
        ("GET", b"/admin/memory/task/a%3Fb"): {"peak": 128},
    }

    def respond(request):
        return httpx.Response(
            200, json=routes.pop((request.method, request.url.raw_path))
        )

    async with http_client(respond) as client:
        assert client.get_recent_jobs_sync(3) == [READY]
        assert await client.get_group("team #1") == [READY]
        assert await client.cancel_schedule("j")
        assert await client.get_memory("a?b") == {"peak": 128}
    assert not routes


def test_sync_pipeline_passes_each_result_only_to_the_next_stage():
    tasks = []

    def accept(request):
        tasks.append(json.loads(request.content))
        return httpx.Response(200, json={"job_id": f"id-{len(tasks)}"})

    with http_client(accept) as client:
        pipeline = (
            HandlerSubmission("prep", {})
            >> HandlerSubmission("predict", {})
            >> HandlerSubmission("finish", {})
        )
        job = pipeline.using(client).delay(
            7, idempotency_key="run", callback_url="https://notify.test"
        )
        assert job.job_id == "id-3" and job.client is client
    assert tasks[0]["input_data"] == 7
    assert all("input_data" not in item for item in tasks[1:])
    plan = [item["task"] for item in tasks]
    assert [task["handler"] for task in plan] == ["prep", "predict", "finish"]
    assert len({task["group_id"] for task in plan}) == 1
    assert [task["depends_on"] for task in plan] == [[], ["id-1"], ["id-2"]]
    assert [task.get("input_from") for task in plan] == [None, "id-1", "id-2"]
    assert [task.get("callback_url") for task in plan] == [
        None,
        None,
        "https://notify.test",
    ]
    assert [task["idempotency_key"] for task in plan] == [
        f"run:stage:{i}" for i in range(3)
    ]


@pytest.mark.parametrize("accepted", [0, 1])
@pytest.mark.parametrize("sync", [False, True])
async def test_pipeline_failure_exposes_only_the_accepted_prefix(sync, accepted):
    responses = [httpx.Response(200, json={"job_id": "first"})] * accepted + [
        httpx.Response(409)
    ]
    async with http_client(lambda request: responses.pop(0)) as client:
        step = HandlerSubmission("prep", {}, client)
        pipeline = step >> step
        with pytest.raises(
            SubmissionError if accepted else httpx.HTTPStatusError
        ) as error:
            if sync:
                pipeline.delay("data")
            else:
                await pipeline.adelay("data")
        if accepted:
            assert isinstance(error.value, SubmissionError)
            assert error.value.accepted == ["first"]
            assert isinstance(error.value.__cause__, httpx.HTTPStatusError)


def test_pipeline_rejects_mixed_clients_invalid_options_and_invalid_stages():
    first = HandlerSubmission("first", {}, GPUUtilizer("http://one.test"))
    second = HandlerSubmission("second", {}, GPUUtilizer("http://two.test"))
    with pytest.raises(ValueError, match="one server"):
        (first >> second).delay()
    with pytest.raises(TypeError, match="@gpu_task"):
        first >> 1
    with pytest.raises(TypeError, match="typo"):
        first.delay(typo=True)
    with pytest.raises(ValueError, match="negative"):
        first.perform_in(-1)


def test_sync_batch_preserves_accepted_ids_on_http_error():
    def reply(request):
        assert request.url.path == "/jobs/batch"
        return httpx.Response(200, json={"job_ids": ["j"], "error": "queue full"})

    with (
        http_client(reply) as client,
        pytest.raises(SubmissionError, match="queue full") as error,
    ):
        client.submit_batch_sync([GPUTask(model="m"), GPUTask(model="m")])
    assert error.value.accepted == ["j"]


@pytest.fixture
def stubs(monkeypatch):
    sync, aio = Mock(), AsyncMock()
    monkeypatch.setattr(GrpcTransport, "sync", property(lambda self: sync))
    monkeypatch.setattr(GrpcTransport, "aio", property(lambda self: aio))
    return sync, aio


async def test_grpc_lookup_handles_empty_pages_and_forwards_credentials(stubs):
    sync, aio = stubs
    result = pb.Results(
        results=[
            pb.Result(
                job_id="j", task_id="t", status="completed", result_data_json=b"42"
            )
        ]
    )
    sync.GetResults.side_effect = [pb.Results(), result, result]
    aio.GetResults.return_value = result
    async with GPUUtilizer("grpc://queue.test:50051", api_key="client") as client:
        assert client.get_results_sync([]) == await client.get_results([]) == []
        sync.GetResults.assert_not_called()
        aio.GetResults.assert_not_called()
        assert client.get_result_sync("not-ready") is None
        row = client.get_result_sync("j")
        assert row and row.result_data == 42
        assert client.get_results_sync(["j"], timeout=2) == [row]
        assert await client.get_results(["j"], timeout=2) == [row]
        for rpc in (sync, aio):
            rpc.GetResults.assert_called_with(
                pb.JobIds(job_ids=["j"]),
                metadata=(("authorization", "Bearer client"),),
                timeout=2,
            )


def test_grpc_replay_and_group_handles_preserve_binding(stubs):
    stub, _ = stubs
    row = pb.Document(json=b'{"job_id":"j"}')
    page = pb.Document(json=b'[{"job_id":"j"}]')
    stub.Info.return_value = row
    stub.Recent.return_value = stub.Dead.return_value = stub.Group.return_value = page
    stub.CancelGroup.return_value = pb.Removed(count=3)
    stub.Cancel.return_value = pb.Changed(changed=True)
    stub.CancelSchedule.return_value = pb.Changed(changed=False)
    stub.Retry.return_value = pb.JobId(job_id="fresh")
    with GPUUtilizer("grpc://queue.test:50051") as client:
        job = client.job("j")
        group = JobGroup("g", [job], client)
        assert (
            group.info()
            == client.get_recent_jobs_sync(7)
            == client.get_dead_jobs_sync(2)
            == [job.info()]
        )
        assert stub.Recent.call_args.args == (pb.Page(limit=7),)
        assert stub.Dead.call_args.args == (pb.Page(limit=2),)
        assert group.cancel() == 3
        assert stub.CancelGroup.call_args.args == (pb.GroupId(group_id="g"),)
        assert job.cancel() and not job.cancel_schedule()
        replay = job.retry()
        assert replay.job_id == "fresh" and replay.client is client
        assert stub.Retry.call_args.args == (pb.JobId(job_id="j"),)


def test_sync_grpc_batch_preserves_partial_acceptance(stubs):
    stub, _ = stubs
    stub.SubmitBatch.return_value = pb.Accepted(job_ids=["j"], error="queue full")
    with (
        GPUUtilizer("grpc://queue.test:50051") as client,
        pytest.raises(SubmissionError, match="queue full") as error,
    ):
        client.submit_batch_sync([GPUTask(model="m"), GPUTask(model="m")])
    assert error.value.accepted == ["j"]


async def test_health_returns_false_on_transport_failures(stubs):
    sync, aio = stubs
    sync.Health.side_effect = grpc.RpcError()
    aio.Health.side_effect = grpc.RpcError()

    def offline(request):
        raise httpx.ConnectError("offline")

    for client in (http_client(offline), GPUUtilizer("grpc://queue.test:50051")):
        async with client:
            assert not client.health_check_sync()
            assert not await client.health_check()


@pytest.mark.parametrize("sync", [True, False])
async def test_quick_inference_passes_options_and_closes_client(monkeypatch, sync):
    def respond(request):
        if request.url.path == "/jobs":
            data = json.loads(request.content)
            assert data["task"]["model"] == "m" and data["task"]["timeout"] == 12
            assert data["input_data"] == {"x": 3}
            return httpx.Response(200, json={"job_id": "j"})
        return httpx.Response(200, json=[dict(READY, result_data=9)])

    client = http_client(respond)
    factory = Mock(return_value=client)
    monkeypatch.setattr(sdk, "GPUUtilizer", factory)
    if sync:
        result = sdk.quick_inference_sync(
            "m", {"x": 3}, base_url=client.base_url, timeout=12
        )
    else:
        result = await sdk.quick_inference(
            "m", {"x": 3}, base_url=client.base_url, timeout=12
        )
    factory.assert_called_once_with(base_url=client.base_url)
    assert result.result_data == 9
    assert client._client is client._sync_client is None


@pytest.mark.parametrize("sync", [False, True])
@pytest.mark.parametrize("transport", ["http", "grpc"])
@pytest.mark.parametrize("failure", ["invalid_data", "short_reply", "explicit"])
async def test_batch_keeps_confirmed_prefix_on_second_page(
    stubs, sync, transport, failure
):
    task = GPUTask(model="speaker")
    tasks = [task] * 258
    inputs = list(range(257)) + [object() if failure == "invalid_data" else 257]
    ids = [str(n) for n in range(256)]
    first = {"job_ids": ids}
    partial = {"job_ids": ["256"]}
    if failure == "explicit":
        partial["error"] = "queue full"
    if transport == "grpc":
        client = GPUUtilizer("grpc://queue.test:50051")
        stub = stubs[0] if sync else stubs[1]
        stub.SubmitBatch.side_effect = [
            pb.Accepted(job_ids=ids),
            pb.Accepted(
                job_ids=["256"], error="queue full" if failure == "explicit" else None
            ),
        ]
    else:
        replies = iter([first, partial])
        client = http_client(lambda _: httpx.Response(200, json=next(replies)))
    async with client:
        with pytest.raises(SubmissionError) as error:
            if sync:
                client.submit_batch_sync(tasks, inputs)
            else:
                await client.submit_batch(tasks, inputs)
        assert error.value.accepted == (
            ids if failure == "invalid_data" else [*ids, "256"]
        )
        if failure == "explicit":
            assert "queue full" in str(error.value)


@pytest.mark.parametrize("sync", [False, True])
async def test_strict_http_missing_job_does_not_disable_result_pages(sync):
    requests = []

    def reply(request):
        requests.append(request.url.path)
        if len(requests) == 1:
            return httpx.Response(404, json={"detail": "Job not found"})
        return httpx.Response(200, json=[READY])

    async with http_client(reply) as client:
        with pytest.raises(httpx.HTTPStatusError) as error:
            if sync:
                client.wait_for_result_sync("hidden")
            else:
                await client.wait_for_result("hidden")
        assert error.value.response.status_code == 404
        assert not client._legacy_results
        result = (
            client.wait_for_result_sync("j")
            if sync
            else await client.wait_for_result("j")
        )
        assert result.job_id == "j" and requests == ["/results", "/results"]


@pytest.mark.parametrize("sync", [False, True])
async def test_incomplete_stream_resubscribes_only_to_missing_terminal_jobs(
    monkeypatch, sync
):
    pages = []
    closed = []

    def rows(ids):
        pages.append(list(ids))
        if len(pages) == 1:
            yield sdk.JobResult.model_validate(READY)
            yield sdk.JobResult(job_id="k", task_id="t", status="running")
        else:
            yield sdk.JobResult.model_validate(dict(READY, job_id="k"))

    def watch(self, ids, timeout):
        try:
            yield from rows(ids)
        finally:
            closed.append(True)

    async def awatch(self, ids, timeout):
        try:
            for row in rows(ids):
                yield row
        finally:
            closed.append(True)

    monkeypatch.setattr(GrpcTransport, "watch_sync", watch)
    monkeypatch.setattr(GrpcTransport, "watch", awatch)
    async with GPUUtilizer("grpc://queue.test:50051") as client:
        ids = ["j", "k", "j"]
        results = (
            client.wait_for_results_sync(ids, poll_interval=0)
            if sync
            else await client.wait_for_results(ids, poll_interval=0)
        )
        assert [r.job_id for r in results] == ids
        assert all(r.status == "completed" for r in results)
    assert pages == [["j", "k"], ["k"]] and len(closed) == 2


@pytest.mark.parametrize("sync", [False, True])
async def test_group_deadline_covers_all_downloads(sync, monkeypatch):
    now = 0.0
    monkeypatch.setattr(sdk, "time", SimpleNamespace(perf_counter=lambda: now))
    budgets = []
    ref = "artifact://" + hashlib.sha256(b"data").hexdigest()

    def reply(request):
        nonlocal now
        if request.url.path == "/results":
            now += 1
            return httpx.Response(
                200,
                json=[dict(READY, job_id=i, result_url=ref) for i in ("a", "b", "c")],
            )
        budgets.append(request.extensions["timeout"]["read"])
        now += 2
        return httpx.Response(200, content=b"data")

    async with http_client(reply) as client:
        group = JobGroup("group", [client.job(i) for i in ("a", "b", "c")], client)
        with pytest.raises(TimeoutError):
            if sync:
                group.get(timeout=4)
            else:
                await group.aget(timeout=4)
    assert budgets == [3, 1]


@pytest.mark.parametrize("sync", [False, True])
async def test_binary_handles_use_the_job_project_not_the_default(sync):
    ref = "artifact://" + hashlib.sha256(b"file").hexdigest()
    projects = []

    def reply(request):
        path = request.url.path
        if path == "/jobs":
            return httpx.Response(200, json={"job_id": "j"})
        if path == "/jobs/batch":
            return httpx.Response(200, json={"job_ids": ["k", "l"]})
        if path == "/results":
            return httpx.Response(
                200,
                json=[
                    dict(READY, job_id=i, result_url=ref)
                    for i in json.loads(request.content)
                ],
            )
        if path == "/jobs/reopened":
            return httpx.Response(200, json={"project_id": "third"})
        assert path == "/artifacts/" + ref.removeprefix("artifact://")
        projects.append(request.headers.get("x-gpu-project-id"))
        return httpx.Response(200, content=b"file")

    async with GPUUtilizer(
        "http://queue.test", project_id="first", api_key="key"
    ) as client:
        client._options["transport"] = httpx.MockTransport(reply)
        fn = HandlerSubmission("prep", {}, client)
        single = (
            fn.delay(1, project_id="second")
            if sync
            else await fn.adelay(1, project_id="second")
        )
        group = fn.map([2, 3], project_id="second")
        reopened = client.job("reopened")
        for handle, expected in (
            (single, b"file"),
            (group, [b"file", b"file"]),
            (reopened, b"file"),
        ):
            assert (handle.get() if sync else await handle.aget()) == expected
    assert projects == ["second", "second", "second", "third"]


@pytest.mark.parametrize("sync", [False, True])
async def test_grpc_binary_handles_and_reopened_ids_keep_the_job_project(
    stubs, sync, monkeypatch
):
    stub = stubs[0] if sync else stubs[1]
    stub.Submit.return_value = pb.JobId(job_id="j")
    # map() submits synchronously even when aget() later awaits the group.
    stubs[0].SubmitBatch.return_value = pb.Accepted(job_ids=["k", "l"])
    stub.Info.return_value = pb.Document(json=b'{"project_id":"third"}')
    url = "artifact://" + hashlib.sha256(b"file").hexdigest()
    projects = []

    def watch(self, ids, timeout):
        for jid in ids:
            yield sdk.JobResult(
                job_id=jid, task_id="t", status="completed", result_url=url
            )

    async def awatch(self, ids, timeout):
        for row in watch(self, ids, timeout):
            yield row

    def fetch(request, *, metadata, timeout):
        assert request.url == url and 0 < timeout <= 3
        assert dict(metadata)["authorization"] == "Bearer key"
        projects.append(dict(metadata)["x-gpu-project-id"])
        yield pb.Chunk(data=b"file")

    async def afetch(*args, **kwargs):
        for part in fetch(*args, **kwargs):
            yield part

    monkeypatch.setattr(GrpcTransport, "watch_sync", watch)
    monkeypatch.setattr(GrpcTransport, "watch", awatch)
    stub.Download = fetch if sync else afetch
    async with GPUUtilizer(
        "grpc://queue.test:50051", api_key="key", project_id="first"
    ) as client:
        fn = HandlerSubmission("prep", {}, client)
        handle = (
            fn.delay(1, project_id="second")
            if sync
            else await fn.adelay(1, project_id="second")
        )
        group = fn.map([2, 3], project_id="second")
        reopened = client.job("reopened")
        bound = client.job("bound", project_id="fourth")
        for job, expected in (
            (handle, b"file"),
            (group, [b"file", b"file"]),
            (reopened, b"file"),
            (bound, b"file"),
        ):
            assert (job.get(3) if sync else await job.aget(3)) == expected
    assert projects == ["second", "second", "second", "third", "fourth"]
    stub.Info.assert_called_once()


@pytest.mark.parametrize("sync", [False, True])
@pytest.mark.parametrize("transport", ["http", "grpc"])
@pytest.mark.parametrize("keyed, retries", [(False, 1), (True, 1), (True, 0)])
async def test_only_keyed_submissions_retry_identical_payloads(
    stubs, sync, transport, keyed, retries
):
    attempts = []
    task = GPUTask(model="speaker", idempotency_key="run" if keyed else None)

    class Unavailable(grpc.RpcError):
        def code(self):
            return grpc.StatusCode.UNAVAILABLE

    def rpc(request, **_kwargs):
        attempts.append(request.SerializeToString())
        if len(attempts) == 1:
            raise Unavailable()
        return pb.JobId(job_id="j")

    def http(request):
        attempts.append(request.content)
        if len(attempts) == 1:
            raise httpx.ReadError("reply lost")
        return httpx.Response(200, json={"job_id": "j"})

    if transport == "grpc":
        client = GPUUtilizer("grpc://queue.test:50051", max_retries=retries)
        stub = stubs[0] if sync else stubs[1]
        stub.Submit.side_effect = rpc
    else:
        client = http_client(http)
        client.max_retries = retries

    async with client:
        if keyed and retries:
            assert (
                client.submit_sync(task, 12) if sync else await client.submit(task, 12)
            ) == "j"
            assert len(attempts) == 2 and attempts[0] == attempts[1]
        else:
            with pytest.raises((httpx.ReadError, Unavailable)):
                if sync:
                    client.submit_sync(task, 12)
                else:
                    await client.submit(task, 12)
            assert len(attempts) == 1


@pytest.mark.parametrize("sync", [False, True])
@pytest.mark.parametrize("all_keyed", [False, True])
async def test_retry_covers_only_the_lost_page_without_replaying_a_partial_reply(
    sync, all_keyed
):
    requests = []
    ids = [str(n) for n in range(256)]
    tasks = [GPUTask(model="m", idempotency_key=f"key-{i}") for i in range(258)]
    if not all_keyed:
        tasks[-1].idempotency_key = None

    def receive(request):
        requests.append(request.content)
        if len(requests) == 1:
            return httpx.Response(200, json={"job_ids": ids})
        if len(requests) == 2:
            raise httpx.ReadTimeout("reply lost")
        return httpx.Response(200, json={"job_ids": ["256"], "error": "queue full"})

    async with http_client(receive) as client:
        with pytest.raises(SubmissionError) as caught:
            if sync:
                client.submit_batch_sync(tasks)
            else:
                await client.submit_batch(tasks)
        if all_keyed:
            assert len(requests) == 3 and requests[1] == requests[2] != requests[0]
            assert caught.value.accepted == [*ids, "256"]
        else:
            assert len(requests) == 2
            assert caught.value.accepted == ids


def test_implicit_group_ids_are_stable_per_project_for_maps_and_pipelines():
    def submit(request):
        if request.url.path == "/jobs/batch":
            return httpx.Response(200, json={"job_ids": ["j"]})
        return httpx.Response(200, json={"job_id": "j"})

    def groups(project, explicit=None):
        with GPUUtilizer("http://queue.test", project_id=project) as client:
            client._options["transport"] = httpx.MockTransport(submit)
            fn = HandlerSubmission("prep", {}, client)
            opts = {"idempotency_key": "stable", "project_id": explicit}
            mapped = fn.map([1], **opts)
            _, stage = next((fn >> fn)._plan(opts))
            return mapped.group_id, stage["group_id"]

    first = groups("first")
    assert first == groups("second", "first")
    assert set(first).isdisjoint(groups("second"))
