"""Content-addressed files on a directory shared by API and GPU agents."""

import asyncio
import hashlib
import json
import os
import re
import sys
import tempfile
import threading
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import (
    IO,
    TYPE_CHECKING,
    Any,
    AsyncGenerator,
    AsyncIterable,
    Generator,
    Iterator,
)

if TYPE_CHECKING:
    from .models.task import GPUTask


_local_publication = threading.Lock()
_STAGING_PREFIX = ".gpu-utilizer-artifact-"


def verify_artifact(url: str, data: bytes) -> bytes:
    """Validate a complete blob before exposing it to local or remote callers."""
    if url != "artifact://" + hashlib.sha256(data).hexdigest():
        raise OSError("Artifact content does not match its address")
    return data


@contextmanager
def _publication(root: Path) -> Generator[None, None, None]:
    """Serialize short metadata changes across writers and TTL collectors."""
    # Keep hashing, streaming, directory scans and fsync outside this lock.
    # Closing the descriptor releases the lock even after a process crash.
    with _local_publication:
        if sys.platform == "win32":
            import msvcrt

            flags = os.O_CREAT | os.O_RDWR | os.O_TEMPORARY
            fd = os.open(root / ".retention-lock", flags)
        else:
            import fcntl

            fd = os.open(root, os.O_RDONLY)
        try:
            if sys.platform == "win32":
                msvcrt.locking(fd, msvcrt.LK_LOCK, 1)
            else:
                fcntl.flock(fd, fcntl.LOCK_EX)
            yield
        finally:
            os.close(fd)


@contextmanager
def _staging(root: Path) -> Generator[IO[bytes], None, None]:
    """Keep an upload protected even when a client pauses beyond the TTL."""
    file = tempfile.NamedTemporaryFile(
        dir=root, prefix=_STAGING_PREFIX, suffix=".pending", delete=False
    )
    try:
        with file:
            if sys.platform != "win32":
                import fcntl

                fcntl.flock(file, fcntl.LOCK_EX)
            yield file
    finally:
        # A Windows reader may still deny deletion. The TTL sweep retries it.
        with suppress(PermissionError):
            Path(file.name).unlink(missing_ok=True)


def _prune_upload(path: Path, before: float) -> None:
    """Remove only stale, abandoned uploads. Publication holds the same lock."""
    with _publication(path.parent):
        if path.is_symlink() or not path.is_file() or path.stat().st_mtime >= before:
            return
        if sys.platform == "win32":
            # An open NamedTemporaryFile denies deletion until the writer exits.
            path.unlink()
        else:
            import fcntl

            with path.open("rb") as file:
                fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
                path.unlink()


def artifact_urls(*values: Any) -> Iterator[str]:
    """Find nested blob URLs in requests, checkpoints and forwarded results."""
    pending = list(values)
    while pending:
        value = pending.pop()
        if isinstance(value, dict):
            pending.extend(value.keys())
            pending.extend(value.values())
        elif isinstance(value, (list, tuple)):
            pending.extend(value)
        elif isinstance(value, str) and value.startswith("artifact://"):
            yield value


def job_references(task: "GPUTask", data: Any) -> Iterator[str]:
    """Apply the same reference rules at admission and during retention."""
    for url in (task.input_url, task.output_url):
        if url is not None:
            yield url
    yield from artifact_urls(task.resume_state, task.tags, data)


class ArtifactStore:
    """Content-addressed file storage shared by API replicas and workers."""

    def __init__(self, root: str | Path | None = None):
        self.root = Path(root or os.getenv("ARTIFACT_ROOT", ".gpu-artifacts"))

    def for_owner(
        self,
        tenant_id: str | None,
        user_id: str | None,
        team_id: str | None,
        project_id: str | None,
    ) -> "ArtifactStore":
        """Resolve digest URLs only inside one server-assigned storage partition."""
        if tenant_id is None:
            return self
        owner = json.dumps([tenant_id, user_id, team_id, project_id]).encode()
        return ArtifactStore(self.root / "owners" / hashlib.sha256(owner).hexdigest())

    def for_task(self, task: "GPUTask") -> "ArtifactStore":
        """Keep the per-item namespace even in a batch shared by several users."""
        return self.for_owner(
            task.tenant_id, task.user_id, task.team_id, task.project_id
        )

    def _path(self, url: str) -> Path:
        if not re.fullmatch(r"artifact://[a-f0-9]{64}", url):
            raise ValueError("Invalid artifact URL")
        return self.root / url.removeprefix("artifact://")

    def size(self, url: str) -> int:
        """Return the stored byte count without reading the whole file."""
        return self._path(url).stat().st_size

    def renew(self, url: str) -> None:
        """Refresh an existing reference while its admission is still in flight."""
        # Path.touch() would create an empty blob for a missing digest.
        path = self._path(url)
        with _publication(self.root):
            os.utime(path)

    def _reuse(self, path: Path) -> bool:
        """Only reuse a complete copy that still occupies its digest path."""
        try:
            with path.open("rb") as file:
                if hashlib.file_digest(file, "sha256").hexdigest() != path.name:
                    return False
                with _publication(self.root):
                    if not os.path.samestat(path.stat(), os.fstat(file.fileno())):
                        return False
                    os.utime(path)
                    return True
        except FileNotFoundError:
            return False

    def _publish(self, file: IO[bytes], path: Path) -> None:
        """Publish the complete file or refresh an identical open download."""
        temp = Path(file.name)
        try:
            with _publication(self.root):
                file.close()
                # A slow upload may have begun before the last cleanup cutoff.
                os.utime(temp)
                os.replace(temp, path)
        except PermissionError:
            # Windows readers can hold the destination open across requests.
            if not self._reuse(path):
                raise

    def put(self, data: bytes) -> str:
        """Store an immutable blob and return its content-addressed URL."""
        url = "artifact://" + hashlib.sha256(data).hexdigest()
        path = self._path(url)
        path.parent.mkdir(parents=True, exist_ok=True)
        if self._reuse(path):
            return url
        with _staging(self.root) as file:
            if file.write(data) != len(data):
                raise OSError("Incomplete artifact write")
            file.flush()
            os.fsync(file.fileno())
            self._publish(file, path)
        return url

    def prune(
        self,
        before: float,
        retained: set[str],
        *,
        owners: dict[Path, set[str]] | None = None,
    ) -> int:
        """Use exact owner references when provided by the queue collector."""
        deleted = self._prune_files(before, retained)
        partitions = self.root / "owners"
        if partitions.is_dir() and not partitions.is_symlink():
            for path in partitions.iterdir():
                if re.fullmatch(r"[a-f0-9]{64}", path.name) and not path.is_symlink():
                    keep = retained if owners is None else owners.get(path, set())
                    deleted += ArtifactStore(path)._prune_files(before, keep)
        return deleted

    def _prune_files(self, before: float, retained: set[str]) -> int:
        deleted = 0
        if not self.root.is_dir():
            return deleted
        for path in self.root.iterdir():
            if path.name.startswith(_STAGING_PREFIX) and path.name.endswith(".pending"):
                with suppress(FileNotFoundError, PermissionError, BlockingIOError):
                    _prune_upload(path, before)
                continue
            if (
                not re.fullmatch(r"[a-f0-9]{64}", path.name)
                or "artifact://" + path.name in retained
            ):
                continue
            try:
                if (
                    path.is_file()
                    and not path.is_symlink()
                    and path.stat().st_mtime < before
                ):
                    # A repeated upload or submission can renew the blob
                    # between the scan and deletion, even on another replica.
                    with _publication(self.root):
                        if path.stat().st_mtime < before:
                            path.unlink()
                            deleted += 1
            except (FileNotFoundError, PermissionError):
                continue
        return deleted

    async def put_stream(self, chunks: AsyncIterable[bytes], limit: int) -> str:
        """Publish only complete uploads, using bounded RAM even on cancellation."""
        self.root.mkdir(parents=True, exist_ok=True)
        digest = hashlib.sha256()
        written = 0
        with _staging(self.root) as file:
            async for chunk in chunks:
                written += len(chunk)
                if written > limit:
                    raise OverflowError("Artifact exceeds configured size")
                digest.update(chunk)
                if await asyncio.to_thread(file.write, chunk) != len(chunk):
                    raise OSError("Incomplete artifact write")
            await asyncio.to_thread(file.flush)
            await asyncio.to_thread(os.fsync, file.fileno())
            url = "artifact://" + digest.hexdigest()
            await asyncio.to_thread(self._publish, file, self._path(url))
            return url

    async def stream(self, url: str, chunk_size: int) -> AsyncGenerator[bytes, None]:
        """Read the artifact in bounded chunks without blocking the event loop."""
        if (
            isinstance(chunk_size, bool)
            or not isinstance(chunk_size, int)
            or chunk_size <= 0
        ):
            raise ValueError("chunk_size must be a positive integer")
        digest = hashlib.sha256()
        with self._path(url).open("rb") as file:
            while chunk := await asyncio.to_thread(file.read, chunk_size):
                digest.update(chunk)
                yield chunk
        if url != "artifact://" + digest.hexdigest():
            raise OSError("Artifact content does not match its address")

    def get(self, url: str) -> bytes:
        """Read and verify a local artifact."""
        data = self._path(url).read_bytes()
        return verify_artifact(url, data)
