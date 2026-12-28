"""Content-addressed files on a directory shared by API and GPU agents."""

import asyncio
import hashlib
import os
import re
import tempfile
from pathlib import Path
from typing import AsyncGenerator, AsyncIterable


class ArtifactStore:
    """Content-addressed file storage shared by API replicas and workers."""

    def __init__(self, root: str | Path | None = None):
        self.root = Path(root or os.getenv("ARTIFACT_ROOT", ".gpu-artifacts"))

    def _path(self, url: str) -> Path:
        if not re.fullmatch(r"artifact://[a-f0-9]{64}", url):
            raise ValueError("Invalid artifact URL")
        return self.root / url.removeprefix("artifact://")

    def size(self, url: str) -> int:
        """Return the stored byte count without reading the whole file."""
        return self._path(url).stat().st_size

    def put(self, data: bytes) -> str:
        """Store an immutable blob and return its content-addressed URL."""
        url = "artifact://" + hashlib.sha256(data).hexdigest()
        path = self._path(url)
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            path.touch()
        else:
            with tempfile.NamedTemporaryFile(dir=self.root, delete=False) as file:
                temp = Path(file.name)
                try:
                    file.write(data)
                    file.flush()
                    os.fsync(file.fileno())
                except BaseException:
                    file.close()
                    temp.unlink(missing_ok=True)
                    raise
            try:
                os.replace(temp, path)
            finally:
                temp.unlink(missing_ok=True)
        return url

    def prune(self, before: float, retained: set[str]) -> int:
        """Only remove expired, unreferenced digest files in this store."""
        deleted = 0
        if not self.root.is_dir():
            return deleted
        for path in self.root.iterdir():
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
        file = tempfile.NamedTemporaryFile(dir=self.root, delete=False)
        temp = Path(file.name)
        try:
            with file:
                async for chunk in chunks:
                    written += len(chunk)
                    if written > limit:
                        raise OverflowError("Artifact exceeds configured size")
                    digest.update(chunk)
                    await asyncio.to_thread(file.write, chunk)
                await asyncio.to_thread(file.flush)
                await asyncio.to_thread(os.fsync, file.fileno())
            url = "artifact://" + digest.hexdigest()
            os.replace(temp, self._path(url))
            return url
        finally:
            temp.unlink(missing_ok=True)

    async def stream(self, url: str, chunk_size: int) -> AsyncGenerator[bytes, None]:
        """Read the artifact in bounded chunks without blocking the event loop."""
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
        if url != "artifact://" + hashlib.sha256(data).hexdigest():
            raise OSError("Artifact content does not match its address")
        return data
