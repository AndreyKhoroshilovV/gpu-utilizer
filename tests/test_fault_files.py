"""Single-fault checks for immutable local publications and SDK reads."""

import asyncio
import errno
import hashlib
import mmap
import multiprocessing
import os
import sys
import tempfile
from contextlib import ExitStack, aclosing, closing, contextmanager
from pathlib import Path
from unittest.mock import patch

import grpc
import httpx
import pytest

from gpu_utilizer.api.client import GPUUtilizer
from gpu_utilizer.api.v1 import jobs_pb2 as pb
from gpu_utilizer.api.v1 import jobs_pb2_grpc as rpc
from gpu_utilizer.artifacts import ArtifactStore
from gpu_utilizer.memory import weight_store
from gpu_utilizer.memory.weight_store import HotMappings, WeightStore

_OLD = ("model", "v1")
_NEW = ("model", "v2")
_ENTRY = 24 + 1 + 4  # Header, metadata and payload. The budget admits one file.


def _old():
    return b"a", [memoryview(b"old!")]


def _new():
    return b"b", [memoryview(b"new!")]


def _unexpected_load():
    raise AssertionError("A published version was unexpectedly reloaded")


def _read_back(store, key, expected):
    with store.acquire(key, _unexpected_load) as hit:
        assert hit.hit and hit.cached and hit.data == expected and hit.data.readonly
        region = hit.data.obj
        assert isinstance(region, mmap.mmap)
    assert region.closed


def _single_entry(store, key, expected):
    assert not list(store.root.glob("*.pending"))
    assert list(store.root.glob("*.weights")) == [store._path(key)]
    assert store._path(key).stat().st_size == store.budget_bytes == _ENTRY
    _read_back(store, key, expected)


def _prime(root, fault):
    store = WeightStore(root, _ENTRY)
    with store.acquire(_OLD, _old) as first:
        assert first.cached and not first.hit
    _single_entry(store, _OLD, b"old!")
    fault.control("before")
    return store


def _recover(store, fault):
    with store.acquire(_NEW, _new) as fresh:
        assert fresh.cached and not fresh.hit and fresh.data == b"new!"
    _single_entry(store, _NEW, b"new!")
    fault.recovered("published within the one-entry limit", attempts=2, bytes=_ENTRY)
    _single_entry(WeightStore(store.root.parent, _ENTRY), _NEW, b"new!")
    fault.control("after")


@pytest.mark.parametrize("phase", ["partial-write", "victim-unlink"])
def test_weight_io_error(tmp_path, monkeypatch, fault, phase):
    store = _prime(tmp_path, fault)
    target = store._path(_NEW)
    pending = target.with_suffix(".pending")
    original_open = Path.open
    original_unlink = Path.unlink
    sizes = []

    def intercept(path, mode="r", *args, **kwargs):
        stream = original_open(path, mode, *args, **kwargs)
        if path == pending and mode == "xb":

            def partial(parts):
                stream.write(parts[0][:2])
                stream.flush()
                sizes.append(path.stat().st_size)
                assert not target.exists()
                fault.inject("weight-publication", phase)
                raise OSError(errno.ENOSPC, "Injected full test device")

            stream.writelines = partial
        return stream

    def refuse(path, *args, **kwargs):
        if path == store._path(_OLD):
            assert not pending.exists()
            sizes.append(target.stat().st_size)
            fault.inject("weight-publication", phase)
            raise PermissionError("Injected eviction refusal")
        return original_unlink(path, *args, **kwargs)

    with monkeypatch.context() as change:
        if phase == "partial-write":
            change.setattr(Path, "open", intercept)
        else:
            change.setattr(Path, "unlink", refuse)
        with store.acquire(_NEW, _new) as fallback:
            assert not fallback.cached and fallback.data == b"new!"
    assert sizes == [_ENTRY - 2 if phase == "partial-write" else _ENTRY]
    _single_entry(store, _OLD, b"old!")
    fault.observed("file lengths and independent mapped read", "uncached, old retained")
    _recover(store, fault)


def test_busy_weight_destination(tmp_path, monkeypatch, fault):
    store = _prime(tmp_path, fault)
    path = store._path(_OLD)
    original = Path.replace
    failures = []

    def replace(pending, target):
        assert target == path and pending.stat().st_size == _ENTRY
        fault.inject("weight-repair", "destination-open")
        try:
            if sys.platform != "win32":
                raise PermissionError("Simulated Windows sharing violation")
            return original(pending, target)
        except PermissionError as exc:
            failures.append(exc.errno)
            raise

    # A worker rejects the layout while an older reader still needs it.
    with path.open("rb") as reader, monkeypatch.context() as change:
        change.setattr(Path, "replace", replace)
        with store.acquire(_OLD, _new, rejected=(b"a", 4)) as fallback:
            assert not fallback.cached and fallback.data == b"new!"
        assert reader.read().endswith(b"old!") and len(failures) == 1
        _single_entry(store, _OLD, b"old!")
        fault.observed("rename refusal and open descriptor", "old layout intact")
    with store.acquire(_OLD, _new, rejected=(b"a", 4)) as repaired:
        assert repaired.cached and not repaired.hit and repaired.data == b"new!"
    _single_entry(store, _OLD, b"new!")
    fault.recovered("repair succeeded after reader closed", attempts=2)
    _single_entry(WeightStore(tmp_path, _ENTRY), _OLD, b"new!")
    fault.control("after")


def test_busy_weight_staging_is_never_served(tmp_path, monkeypatch, fault):
    store = _prime(tmp_path, fault)
    pending = store._path(_NEW).with_suffix(".pending")
    reserve = weight_store._reserve_drop
    with ExitStack() as locks:

        def reserve_while_busy(path, leases):
            if path == pending:
                reader = locks.enter_context(path.open("rb"))
                if sys.platform != "win32":
                    import fcntl

                    fcntl.flock(reader, fcntl.LOCK_SH)
                fault.inject("weight-publication", "staging-file-busy")
                assert not reserve(path, leases)
                return False
            return reserve(path, leases)

        with monkeypatch.context() as change:
            change.setattr(weight_store, "_reserve_drop", reserve_while_busy)
            with store.acquire(_NEW, _new) as fallback:
                assert not fallback.cached and fallback.data == b"new!"
        assert not store.contains(_NEW)
        if sys.platform == "win32":
            assert pending.stat().st_size == _ENTRY
        _read_back(store, _OLD, b"old!")
        fault.observed("lease refusal and cache lookup", "staging remained private")
    _recover(store, fault)


def test_competing_weight_mappings(tmp_path, fault):
    store = _prime(tmp_path, fault)
    with closing(HotMappings()) as first, closing(HotMappings()) as second:
        regions = []
        for cache in (first, second):
            with cache.borrow(
                WeightStore(tmp_path, _ENTRY), _OLD, _unexpected_load
            ) as hit:
                assert hit.data == b"old!"
                region = hit.data.obj
                assert isinstance(region, mmap.mmap)
                regions.append(region)
        first.release(_OLD)
        assert regions[0].closed and not regions[1].closed
        fault.inject("weight-eviction", "last-reader-still-mapped")
        with store.acquire(_NEW, _new) as fallback:
            assert not fallback.cached and fallback.data == b"new!"
        assert regions[1][-4:] == b"old!"
        _single_entry(store, _OLD, b"old!")
        fault.observed("two independent mmap handles", "last reader prevented eviction")
    assert all(region.closed for region in regions)
    _recover(store, fault)


def _exit_at_barrier(channel, state):
    channel.send((os.getpid(), state))
    if channel.poll(15) and channel.recv() == "exit":
        os._exit(47)  # Deliberately skip Python finalizers while holding locks.
    raise RuntimeError("Parent did not confirm the failure point")


@contextmanager
def _writer(root, target, *args):
    ctx = multiprocessing.get_context("spawn")
    parent, child = ctx.Pipe()
    process = ctx.Process(target=target, args=(root, child, *args))
    with parent, child:
        process.start()
        child.close()
        try:
            assert parent.poll(15)
            pid, state = parent.recv()
            assert process.pid == pid
            yield state
            parent.send("exit")
            process.join(15)
            assert process.exitcode == 47
        finally:
            if process.is_alive():
                process.terminate()
                process.join(5)
            process.close()


def _crash_writer(root, channel, phase):
    store = WeightStore(root, _ENTRY)
    original = Path.replace

    def cut(pending, target):
        assert pending.stat().st_size == _ENTRY
        if phase == "after-rename":
            original(pending, target)
        _exit_at_barrier(channel, (pending.exists(), target.exists()))

    with patch.object(Path, "replace", cut), store.acquire(_NEW, _new):
        raise AssertionError("Writer should not have survived publication")


@pytest.mark.integration
@pytest.mark.parametrize("phase", ["before-rename", "after-rename"])
def test_weight_publisher_exit(tmp_path, fault, phase):
    store = _prime(tmp_path, fault)
    os.utime(store._path(_OLD), (1, 1))  # Deterministic LRU on restart.
    published = phase == "after-rename"
    with _writer(tmp_path, _crash_writer, phase) as state:
        assert state == (not published, published)
        fault.inject("weight-writer-exit", phase)
    assert store.contains(_OLD) and store.contains(_NEW) == published
    pending = store._path(_NEW).with_suffix(".pending")
    assert pending.exists() != published
    assert (
        sum(p.stat().st_size for p in store.root.glob("*.weights"))
        == (1 + int(published)) * _ENTRY
    )
    fault.observed(
        "child exit code and directory contents",
        "both versions visible" if published else "staging private, previous visible",
    )
    restarted = WeightStore(tmp_path, _ENTRY)
    if not published:
        _single_entry(restarted, _OLD, b"old!")
        with restarted.acquire(_NEW, _new) as fresh:
            assert fresh.cached and not fresh.hit
    _single_entry(restarted, _NEW, b"new!")
    fault.recovered(
        "startup reclaimed staging or excess bytes",
        attempts=1 if published else 2,
        bytes=_ENTRY,
    )
    with restarted.acquire(_OLD, _old) as following:
        assert following.cached and not following.hit
    _single_entry(store, _OLD, b"old!")
    fault.control("after")


_BLOB = b"first-second"


async def _upload(store, blob, streamed=True):
    async def chunks():
        yield blob[:5]
        yield blob[5:]

    if streamed:
        return await store.put_stream(chunks(), len(blob))
    return store.put(blob)


@pytest.mark.parametrize("streamed", [False, True], ids=["put", "put-stream"])
@pytest.mark.parametrize("mode", ["short-write", "no-space"])
async def test_artifact_write_preserves_previous_blob(
    tmp_path, monkeypatch, fault, streamed, mode
):
    store = ArtifactStore(tmp_path)
    previous = await _upload(store, _BLOB, streamed)
    assert store.get(previous) == _BLOB
    fault.control("before")

    # put() deduplicates before writing. put_stream() only knows the digest
    # at EOF, and can replace a healthy copy on a repeated upload.
    incoming = _BLOB if streamed else b"other-content"
    destination = "artifact://" + hashlib.sha256(incoming).hexdigest()
    original = tempfile.NamedTemporaryFile
    progress = []

    def temporary(*args, **kwargs):
        file = original(*args, **kwargs)
        write = file.write

        def partial(data):
            if progress:
                return write(data)
            fault.inject("artifact-" + ("stream" if streamed else "put"), mode)
            count = write(data[:2])
            file.flush()
            progress.append(store._path(previous).read_bytes() == _BLOB)
            assert file.tell() == count == 2
            if mode == "no-space":
                raise OSError(errno.ENOSPC, "Injected full test device")
            return count

        file.write = partial
        return file

    with monkeypatch.context() as patch:
        patch.setattr(tempfile, "NamedTemporaryFile", temporary)
        try:
            result = await _upload(store, incoming, streamed)
        except OSError:
            assert not streamed or store.get(previous) == _BLOB
            assert streamed or not store._path(destination).exists()
            outcome = "upload rejected"
        else:
            # Retrying the unwritten suffix is also valid for a short write.
            assert mode == "short-write" and result == destination
            assert store.get(result) == incoming
            outcome = "short write completed"
    assert progress == [True] and store.get(previous) == _BLOB
    assert {item.name for item in tmp_path.iterdir()} <= {
        store._path(url).name for url in (previous, destination)
    }
    fault.observed("temporary length and previous digest on disk", outcome)
    assert await _upload(store, incoming, streamed) == destination
    assert ArtifactStore(tmp_path).get(destination) == incoming
    fault.recovered("complete retry readable by a new store", attempts=2)
    assert store.get(await _upload(store, b"following", streamed)) == b"following"
    fault.control("after")


@pytest.mark.parametrize("sync", [False, True], ids=["async", "sync"])
@pytest.mark.parametrize("transport", ["http", "grpc"])
@pytest.mark.parametrize("failure", ["reset", "early-eof"])
async def test_interrupted_download(tmp_path, fault, sync, transport, failure):
    store = ArtifactStore(tmp_path)
    url = store.put(_BLOB)
    sent = []

    def cut():
        if len(sent) == 2:
            fault.inject(transport + "-download", failure)
            return True
        return False

    def reply(request):
        assert request.url.path == "/artifacts/" + store._path(url).name

        def body():
            data = store.get(url)
            sent.append(5)
            yield data[:5]
            if cut():
                if failure == "reset":
                    raise httpx.RemoteProtocolError("Injected disconnect")
                return
            sent[-1] = len(data)
            yield data[5:]

        async def async_body():
            for chunk in body():
                yield chunk

        return httpx.Response(200, content=body() if sync else async_body())

    class Service(rpc.JobsServicer):
        async def Download(self, request, context):
            assert request.url == url
            sent.append(0)
            async with aclosing(store.stream(url, 5)) as stream:
                async for data in stream:
                    sent[-1] += len(data)
                    yield pb.Chunk(data=data)
                    if cut():
                        if failure == "reset":
                            await context.abort(grpc.StatusCode.UNAVAILABLE, "reset")
                        return

    server = None
    if transport == "grpc":
        server = grpc.aio.server()
        rpc.add_JobsServicer_to_server(Service(), server)
        port = server.add_insecure_port("127.0.0.1:0")
        await server.start()
        client = GPUUtilizer(f"grpc://127.0.0.1:{port}")
    else:
        client = GPUUtilizer("http://queue.test")
        client._options["transport"] = httpx.MockTransport(reply)

    async def download():
        if sync:
            return await asyncio.to_thread(client.download_sync, url, timeout=5)
        return await client.download(url, timeout=5)

    try:
        async with client:
            assert await download() == _BLOB
            fault.control("before")
            expected = grpc.RpcError if server else httpx.RemoteProtocolError
            with pytest.raises(OSError if failure == "early-eof" else expected):
                await download()
            assert sent == [len(_BLOB), 5] and store.get(url) == _BLOB
            fault.observed("source chunk lengths and stored digest", "prefix rejected")
            assert await download() == _BLOB
            fault.recovered("same client fetched complete blob", attempts=2)
            assert await download() == _BLOB
            assert sent == [len(_BLOB), 5, len(_BLOB), len(_BLOB)]
            fault.control("after")
    finally:
        if server is not None:
            await server.stop(0)


@pytest.mark.skipif(sys.platform != "win32", reason="Windows delete sharing")
async def test_busy_artifact_staging_cleanup(tmp_path, monkeypatch, fault):
    """A read handle prevents both publication and immediate staging cleanup."""
    store = ArtifactStore(tmp_path)
    previous = store.put(_BLOB)
    assert store.get(previous) == _BLOB
    fault.control("before")
    other = b"other-content"
    destination = "artifact://" + hashlib.sha256(other).hexdigest()
    unrelated = tmp_path / "tmpother"
    unrelated.write_bytes(b"keep")
    os.utime(unrelated, (1, 1))
    replace = os.replace
    staged = []

    with ExitStack() as locks:

        def lock_staging(source, target):
            assert target == store._path(destination)
            fault.inject("artifact-stream", "staging-file-busy")
            staged.append(Path(source))
            reader = locks.enter_context(staged[0].open("rb"))
            assert reader.read() == other
            return replace(source, target)

        with monkeypatch.context() as change:
            change.setattr(os, "replace", lock_staging)
            with pytest.raises(PermissionError):
                await _upload(store, other)
        assert len(staged) == 1 and not store._path(destination).exists()
        assert store.get(previous) == _BLOB
        fault.observed("open descriptor and digest paths", "busy upload rejected")
    # Age only our own file. Cleanup must not claim arbitrary temp names.
    if staged[0].exists():
        os.utime(staged[0], (1, 1))
    assert ArtifactStore(tmp_path).prune(2, {previous}) == 0
    assert not staged[0].exists() and unrelated.read_bytes() == b"keep"
    assert await _upload(store, other) == destination
    assert store.get(destination) == other and store.get(previous) == _BLOB
    fault.recovered("collection reclaimed staging after unlock", attempts=2)
    assert store.get(await _upload(store, b"following")) == b"following"
    fault.control("after")


def _interrupt_upload(root, channel):
    async def stream():
        yield _BLOB[:5]
        _exit_at_barrier(channel, "first chunk written")

    asyncio.run(ArtifactStore(root).put_stream(stream(), len(_BLOB)))


@pytest.mark.integration
async def test_artifact_writer_exit_during_retention(tmp_path, fault):
    collector = ArtifactStore(tmp_path)
    owner = collector.for_owner("tenant", "user", None, None)
    previous = await _upload(owner, b"prior")
    assert owner.get(previous) == b"prior"
    fault.control("before")
    unrelated = [owner.root / name for name in ("tmpforeign", ".other.pending")]
    for path in unrelated:
        path.write_bytes(b"keep")
    retained = {previous}
    existing = set(owner.root.iterdir())
    with _writer(owner.root, _interrupt_upload) as state:
        assert state == "first chunk written"
        [staging] = set(owner.root.iterdir()) - existing
        # A long pause cannot make an in-progress upload collectible. This
        # needs an advisory lock on POSIX, where unlinking open files is legal.
        cutoff = staging.stat().st_mtime + 1
        assert collector.prune(cutoff, retained) == 0 and staging.exists()
        fault.inject("artifact-writer-exit", "first-chunk")
    assert staging.exists() and owner.get(previous) == b"prior"
    for data in (_BLOB[:5], _BLOB):
        assert not (owner.root / hashlib.sha256(data).hexdigest()).exists()
    fault.observed("child exit and owner directory", "incomplete upload private")

    # Check the cutoff exactly. Orphans do not count as published blobs.
    stamp = staging.stat().st_mtime
    assert collector.prune(stamp, retained) == 0 and staging.exists()
    assert collector.prune(stamp + 1, retained) == 0 and not staging.exists()
    assert all(path.read_bytes() == b"keep" for path in unrelated)
    assert owner.get(await _upload(owner, _BLOB)) == _BLOB
    fault.recovered("expired orphan reclaimed after writer exit", attempts=2)
    assert owner.get(await _upload(owner, b"following")) == b"following"
    fault.control("after")
