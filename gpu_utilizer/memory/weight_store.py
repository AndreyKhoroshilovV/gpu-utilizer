"""Node-local, read-only mappings of immutable weights in a private directory.

The OS shares file-backed pages across independent workers. A tmpfs mount is
also suitable. Page residency is subject to OS memory pressure. All users of
one directory must agree on the byte budget and the weight key namespace.
"""

from __future__ import annotations

import errno
import hashlib
import json
import logging
import mmap
import os
import re
import stat
import struct
import sys
import time
from collections import OrderedDict
from collections.abc import Callable, Generator, Iterable
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from typing import BinaryIO

if sys.platform == "win32":
    import _winapi
    import msvcrt

    _DELETE = 0x00010000
    _SHARE_ALL = 0x07  # FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE
else:
    import fcntl

logger = logging.getLogger(__name__)
# Keep the 24-byte overhead and the 64-bit payload length. Metadata is capped
# at 16 MiB. A different magic makes entries without a checksum cache misses.
_HEADER = struct.Struct("<4sIQ8s")
_MAGIC = b"GW02"
_MAX_HEADER = 16 * 1024 * 1024
_FILE = re.compile(r"gpu-utilizer-[a-f0-9]{64}\.(weights|pending)")
_Loader = Callable[[], tuple[bytes, list[memoryview]]]


class InvalidWeightLayout(ValueError):
    """A malformed tensor descriptor, independent of the model or device."""


@dataclass(frozen=True, slots=True)
class WeightView:
    """Borrowed host bytes. Finish consuming all slices before leaving acquire."""

    metadata: bytes
    data: memoryview
    hit: bool
    cached: bool
    parts: list[memoryview] | None = None
    checksum: bytes = b""


def _checksum(path: Path, metadata: bytes, parts: Iterable[memoryview]) -> bytes:
    """Detect accidental damage or swapped variants in a trusted cache."""
    # The staging file and its final destination have the same variant stem.
    digest = hashlib.sha256(path.stem.encode("ascii"))
    digest.update(len(metadata).to_bytes(4, "little"))
    digest.update(metadata)
    for part in parts:
        digest.update(part)
    return digest.digest()[:8]


@contextmanager
def _lock(path: Path) -> Generator[None, None, None]:
    """Locks are released by close, including when a worker dies mid-load."""
    with path.open("a+b") as handle:
        if sys.platform == "win32":
            # LK_LOCK times out after ten seconds even for a healthy loader.
            while True:
                try:
                    msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except OSError as exc:
                    if exc.errno not in (errno.EACCES, errno.EDEADLK):
                        raise
                    time.sleep(0.01)
        else:
            fcntl.flock(handle, fcntl.LOCK_EX)
        yield


def _reserve_drop(path: Path, leases: ExitStack) -> bool:
    """Keep new readers out until the publisher commits or aborts."""
    try:
        if sys.platform == "win32":
            # Python file handles deny delete access. Requesting the right
            # without delete-on-close lets a failed publication roll back.
            handle = _winapi.CreateFile(
                str(path), _DELETE, _SHARE_ALL, 0, _winapi.OPEN_EXISTING, 0, 0
            )
            leases.callback(_winapi.CloseHandle, handle)
        else:
            with ExitStack() as lease:
                reader = lease.enter_context(path.open("rb"))
                fcntl.flock(reader, fcntl.LOCK_EX | fcntl.LOCK_NB)
                leases.enter_context(lease.pop_all())
    except (PermissionError, BlockingIOError):
        return False
    return True


def _header(handle: BinaryIO, limit: int) -> tuple[int, int, bytes] | None:
    raw = handle.read(_HEADER.size)
    if len(raw) != _HEADER.size:
        return None
    magic, metadata, data, checksum = _HEADER.unpack(raw)
    length = _HEADER.size + metadata + data
    if (
        magic != _MAGIC
        or metadata > _MAX_HEADER
        or length > limit
        or length != os.fstat(handle.fileno()).st_size
    ):
        return None
    return metadata, data, checksum


class WeightStore:
    """Atomic, byte-limited LRU shared by local workers and their replacements."""

    def __init__(self, directory: str | Path, budget_bytes: int):
        if budget_bytes < 0:
            raise ValueError("budget_bytes must be non-negative")
        self.budget_bytes = budget_bytes
        self.root = Path(directory) / "gpu-utilizer-weights-v1"
        self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        self._publication = self.root / "publish.lock"
        # A previous process may have crashed during a write, or the node
        # may be restarting with a smaller cache.
        with _lock(self._publication), ExitStack() as leases:
            for victim in self._reserve(0, leases) or ():
                try:
                    victim.unlink()
                except PermissionError:
                    logger.warning("Cannot shrink shared weights: %s is busy", victim)

    def _path(self, key: tuple[str, ...]) -> Path:
        token = hashlib.sha256(json.dumps(key, separators=(",", ":")).encode())
        return self.root / f"gpu-utilizer-{token.hexdigest()}.weights"

    def contains(self, key: tuple[str, ...]) -> bool:
        """Check the header for scheduling. Only acquire verifies the payload."""
        try:
            path = self._path(key)
            if not stat.S_ISREG(path.lstat().st_mode):
                return False
            with path.open("rb") as handle:
                return _header(handle, self.budget_bytes) is not None
        except OSError:
            return False

    def _reserve(
        self, size: int, leases: ExitStack, target: Path | None = None
    ) -> list[Path] | None:
        """Under the publication lock, plan an eviction without removing files."""
        rows = []
        needed = size - self.budget_bytes
        for path in self.root.iterdir():
            if match := _FILE.fullmatch(path.name):
                info = path.lstat()
                if stat.S_ISREG(info.st_mode):
                    if match[1] == "pending":
                        try:
                            path.unlink()
                        except PermissionError:
                            # A Windows handle may outlive its writer briefly.
                            if target is not None:
                                if path.stem == target.stem:
                                    return None
                                needed += info.st_size
                        continue
                    if path == target:
                        # A truncated entry will be replaced, not retained.
                        # Windows already refuses replacement during a lease.
                        if sys.platform != "win32" and not _reserve_drop(path, leases):
                            return None
                        continue
                    rows.append((info.st_mtime_ns, path, info.st_size))
                    needed += info.st_size
        victims = []
        for _, path, used in sorted(rows):
            if needed <= 0:
                break
            if _reserve_drop(path, leases):
                victims.append(path)
                needed -= used
        # A startup budget reduction can still release some space. An
        # incoming variant that cannot fit must leave existing entries alone.
        return victims if needed <= 0 or target is None else None

    def _read(
        self,
        path: Path,
        stack: ExitStack,
        *,
        hit: bool,
        rejected: tuple[bytes, int] | None = None,
    ) -> WeightView | None:
        # A hit takes neither a loader lock nor the publication lock.
        with ExitStack() as lease:
            try:
                if not stat.S_ISREG(path.lstat().st_mode):
                    return None
                handle = lease.enter_context(path.open("rb"))
                if sys.platform != "win32":
                    fcntl.flock(handle, fcntl.LOCK_SH | fcntl.LOCK_NB)
                    if not os.fstat(handle.fileno()).st_nlink:
                        return None  # The writer won the race before flock.
            except (FileNotFoundError, PermissionError, BlockingIOError):
                return None
            sizes = _header(handle, self.budget_bytes)
            if sizes is None:
                return None
            meta, size, checksum = sizes
            region = lease.enter_context(
                mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ)
            )
            start = _HEADER.size + meta
            metadata = region[_HEADER.size : start]
            if rejected == (metadata, size):
                return None
            data = lease.enter_context(memoryview(region)[start:])
            if _checksum(path, metadata, (data,)) != checksum:
                return None
            if hit:
                os.utime(path, None)
            stack.enter_context(lease.pop_all())
            return WeightView(metadata, data, hit, True, checksum=checksum)

    def _publish(
        self,
        path: Path,
        metadata: bytes,
        parts: list[memoryview],
        size: int,
        checksum: bytes,
        victims: list[Path],
    ) -> None:
        """Do not evict until the replacement has been fully written."""
        pending = path.with_suffix(".pending")
        output = pending.open("xb")
        try:
            with output:
                output.write(_HEADER.pack(_MAGIC, len(metadata), size, checksum))
                output.write(metadata)
                output.writelines(parts)
            with ExitStack() as check:
                written = self._read(pending, check, hit=False)
                if written is None or written.checksum != checksum:
                    raise OSError("Shared weight checksum failed before publication")
            # Keep readers off the new file across rename until all victims
            # are gone, so an unexpected filesystem refusal can roll it back.
            with ExitStack() as lease:
                if not _reserve_drop(pending, lease):
                    raise PermissionError(f"Cannot reserve {pending}")
                pending.replace(path)
                try:
                    for victim in victims:
                        victim.unlink()
                except OSError:
                    path.unlink(missing_ok=True)
                    raise
        finally:
            pending.unlink(missing_ok=True)

    def _fill(
        self, path: Path, load: _Loader, stack: ExitStack, allow_parts: bool
    ) -> WeightView:
        metadata, parts = load()
        if len(metadata) > _MAX_HEADER:
            raise ValueError("Weight metadata too large")
        size = sum(part.nbytes for part in parts)
        total = _HEADER.size + len(metadata) + size
        if total <= self.budget_bytes and not path.is_symlink():
            # Hash the trusted source outside the node-wide publication lock.
            checksum = _checksum(path, metadata, parts)
            try:
                with _lock(self._publication), ExitStack() as leases:
                    victims = self._reserve(total, leases, path)
                    if victims is not None:
                        self._publish(path, metadata, parts, size, checksum, victims)
                        view = self._read(path, stack, hit=False)
                        if view is not None:
                            return view
            except OSError:
                logger.warning(
                    "Cannot publish shared weights in %s", self.root, exc_info=True
                )
        # A full cache or oversized model still supports one uncached upload.
        if allow_parts:
            chunks = [
                stack.enter_context(part.cast("B").toreadonly()) for part in parts
            ]
            empty = stack.enter_context(memoryview(b""))
            return WeightView(metadata, empty, False, False, chunks)
        if len(parts) == 1:
            data = parts[0].cast("B").toreadonly()
        else:
            data = memoryview(b"".join(parts))
        return WeightView(metadata, stack.enter_context(data), False, False)

    @contextmanager
    def acquire(
        self,
        key: tuple[str, ...],
        load: _Loader,
        *,
        allow_parts: bool = False,
        rejected: tuple[bytes, int] | None = None,
    ) -> Generator[WeightView, None, None]:
        """Read a variant or run one loader for competing misses on this node.

        With allow_parts, an uncached upload gets borrowed chunks in view.parts
        and an empty view.data, avoiding a second contiguous copy of all weights.
        """
        path = self._path(key)
        with ExitStack() as stack:
            view = self._read(path, stack, hit=True, rejected=rejected)
            if view is None:
                # Bound the number of lock files independently of model versions.
                with _lock(self.root / f"load-{path.stem[-2:]}.lock"):
                    # A publisher may have reserved this entry for eviction
                    # but then aborted. Wait for it only on a contested read.
                    if path.exists():
                        with _lock(self._publication):
                            view = self._read(path, stack, hit=True, rejected=rejected)
                    if view is None:
                        view = self._fill(path, load, stack, allow_parts)
            yield view


@dataclass
class _Mapping:
    view: WeightView
    stack: ExitStack
    expires: float


class HotMappings:
    """Reuse read leases during a burst, only on the serial inference thread."""

    def __init__(self) -> None:
        self._leases: OrderedDict[tuple[str, ...], _Mapping] = OrderedDict()

    def release(self, key: tuple[str, ...]) -> None:
        if record := self._leases.pop(key, None):
            record.stack.close()

    def close(self) -> None:
        while self._leases:
            self._leases.popitem(last=False)[1].stack.close()

    def expire(self) -> float | None:
        """Return the delay until the next expiry for the worker IPC loop."""
        if self._leases:
            now = time.monotonic()
            while self._leases:
                record = next(iter(self._leases.values()))
                if record.expires > now:
                    return record.expires - now
                self._leases.popitem(last=False)[1].stack.close()
        return None

    @contextmanager
    def borrow(
        self,
        store: WeightStore,
        key: tuple[str, ...],
        load: _Loader,
        *,
        prepare: Callable[[WeightView], None] | None = None,
    ) -> Generator[WeightView, None, None]:
        """Prepare exactly once, before publication on a miss or from a mapped hit."""

        def checked_load() -> tuple[bytes, list[memoryview]]:
            metadata, parts = load()
            if prepare is not None:
                # Inside the per-key loader lock, before any file is replaced
                # or other entries are evicted. A failed build stays private.
                with memoryview(b"") as empty:
                    prepare(WeightView(metadata, empty, False, False, parts))
            return metadata, parts

        self.expire()
        record = self._leases.pop(key, None)
        if record:
            # A read-only mapping still reflects external in-place writes.
            # Release it before trying to repair the entry under the loader lock.
            view = record.view
            if (
                _checksum(store._path(key), view.metadata, (view.data,))
                != view.checksum
            ):
                record.stack.close()
                record = None
        with record.stack if record else ExitStack() as stack:
            if record:
                view = record.view
            else:
                # A new variant may displace any of our own leases. Never
                # compete with our previous uploads for the node budget.
                if self._leases and not store.contains(key):
                    self.close()
                view = stack.enter_context(
                    store.acquire(key, checked_load, allow_parts=True)
                )
            if view.hit and prepare is not None:
                try:
                    prepare(view)
                except InvalidWeightLayout:
                    # Drop the bad lease before reacquiring the loader lock.
                    # A concurrent worker may already have repaired the file.
                    rejected = (view.metadata, len(view.data))
                    stack.close()
                    view = stack.enter_context(
                        store.acquire(
                            key, checked_load, allow_parts=True, rejected=rejected
                        )
                    )
                    if view.hit:
                        prepare(view)
            yield view
            if view.cached:
                # Streamed layers can read different ranges at different times.
                # Fail the attempt before returning a result if the mapped
                # source changed while it was being consumed. Never replay it.
                if (
                    _checksum(store._path(key), view.metadata, (view.data,))
                    != view.checksum
                ):
                    raise ValueError("Shared weight checksum changed during inference")
                if len(self._leases) >= 8:
                    self._leases.popitem(last=False)[1].stack.close()
                self._leases[key] = _Mapping(
                    replace(view, hit=True), stack.pop_all(), time.monotonic() + 1
                )
