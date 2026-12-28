"""Expiring client credentials shared by API replicas through Redis."""

import hashlib
import json
import logging
import re
import secrets
import time
from typing import Annotated

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    ValidationError,
    field_validator,
)
from redis.asyncio import Redis

from .permissions import CLIENT_SCOPES, SUBMIT, Principal

logger = logging.getLogger(__name__)
MAX_KEYS = 256
_ID = re.compile(r"[0-9a-f]{32}")
_TOKEN = re.compile(r"guk_([0-9a-f]{32})_([0-9a-f]{64})")


def is_issued_key(value: str | None) -> bool:
    """Identify a key that must always be checked against its Redis record."""
    return bool(value and _TOKEN.fullmatch(value))


# One server clock and one atomic operation for the limit, TTL and listing index.
_ISSUE = """
local now = tonumber(redis.call('TIME')[1])
local expiry = now + tonumber(ARGV[2])
redis.call('ZREMRANGEBYSCORE', KEYS[1], '-inf', now)
if redis.call('ZCARD', KEYS[1]) >= tonumber(ARGV[3]) then return 0 end
if redis.call('ZSCORE', KEYS[1], ARGV[1]) then return -1 end
local record = cjson.decode(ARGV[4])
record.created_at = now
record.expires_at = expiry
if not redis.call('SET', KEYS[2], cjson.encode(record), 'EXAT', expiry, 'NX') then
    return -1
end
redis.call('ZADD', KEYS[1], expiry, ARGV[1])
local latest = redis.call('ZREVRANGE', KEYS[1], 0, 0, 'WITHSCORES')
redis.call('EXPIREAT', KEYS[1], tonumber(latest[2]))
return now
"""


class AccessKeyLimit(RuntimeError):
    """This namespace has reached its limit of active client credentials."""


class _Grant(BaseModel):
    model_config = ConfigDict(
        extra="forbid", strict=True, revalidate_instances="always"
    )

    name: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=80)
    ]
    scopes: list[str]

    @field_validator("scopes")
    @classmethod
    def _client_scopes(cls, scopes: list[str]) -> list[str]:
        unique = set(scopes)
        if not unique or len(unique) != len(scopes) or not unique <= CLIENT_SCOPES:
            raise ValueError("Provide one or more distinct client permissions")
        return scopes


class KeyRequest(_Grant):
    """Only administrators may issue a client key."""

    scopes: list[str] = Field(default_factory=lambda: [SUBMIT])
    ttl_seconds: int = Field(default=86400, ge=60, le=31536000)


class _StoredKey(_Grant):
    id: str
    created_by: str
    created_at: int
    expires_at: int
    digest: str = Field(pattern=r"^[0-9a-f]{64}$", exclude=True, repr=False)

    def principal(self) -> Principal:
        return Principal(
            f"key:{self.id}", frozenset(self.scopes), "key", self.expires_at
        )


def _decode(key_id: str, raw: bytes | str | None) -> _StoredKey | None:
    if raw is None:
        return None
    try:
        record = _StoredKey.model_validate_json(raw)
    except ValidationError:
        logger.warning("Rejected invalid access key record for ID %s", key_id)
        return None
    if record.id != key_id or record.expires_at <= time.time():
        return None
    return record


class AccessKeys:
    """Keep only digests in Redis and recheck revocation on every request."""

    def __init__(self, db: Redis, namespace: str) -> None:
        self._db = db
        self._index = f"{namespace}:access_keys"

    def _key(self, key_id: str) -> str:
        return f"{self._index}:{key_id}"

    async def issue(self, spec: KeyRequest, created_by: str) -> dict:
        spec = KeyRequest.model_validate(spec)
        secret = secrets.token_bytes(32)
        key_id = secrets.token_hex(16)
        metadata = dict(
            id=key_id, name=spec.name, scopes=spec.scopes, created_by=created_by
        )
        stored = json.dumps({**metadata, "digest": hashlib.sha256(secret).hexdigest()})
        now = await self._db.eval(
            _ISSUE,
            2,
            self._index,
            self._key(key_id),
            key_id,
            spec.ttl_seconds,
            MAX_KEYS,
            stored,
        )
        if now == 0:
            raise AccessKeyLimit(f"At most {MAX_KEYS} active access keys are allowed")
        if now == -1:
            raise RuntimeError("Access key ID already exists")
        return {
            **metadata,
            "created_at": now,
            "expires_at": now + spec.ttl_seconds,
            "key": f"guk_{key_id}_{secret.hex()}",
        }

    async def list_keys(self) -> list[dict]:
        members = await self._db.zrange(self._index, 0, MAX_KEYS - 1)
        ids = []
        for member in members:
            if isinstance(member, bytes):
                member = member.decode("ascii", "replace")
            if isinstance(member, str) and _ID.fullmatch(member):
                ids.append(member)
        if not ids:
            return []
        rows = await self._db.mget([self._key(key_id) for key_id in ids])
        result = [
            record.model_dump()
            for key_id, raw in zip(ids, rows, strict=True)
            if (record := _decode(key_id, raw)) is not None
        ]
        return sorted(result, key=lambda row: row["created_at"], reverse=True)

    async def revoke(self, key_id: str) -> bool:
        if not _ID.fullmatch(key_id):
            return False
        async with self._db.pipeline(transaction=True) as pipe:
            pipe.delete(self._key(key_id))
            pipe.zrem(self._index, key_id)
            deleted, _ = await pipe.execute()
        return bool(deleted)

    async def authenticate(self, token: str) -> Principal | None:
        match = _TOKEN.fullmatch(token)
        if not match:
            return None
        key_id, suffix = match.groups()
        record = _decode(key_id, await self._db.get(self._key(key_id)))
        digest = hashlib.sha256(bytes.fromhex(suffix)).hexdigest()
        if not secrets.compare_digest(digest, record.digest if record else "0" * 64):
            return None
        return record.principal() if record else None

    async def lookup(self, key_id: str) -> Principal | None:
        """Refresh a previously authenticated session using its trusted key ID."""
        if not _ID.fullmatch(key_id):
            return None
        record = _decode(key_id, await self._db.get(self._key(key_id)))
        return record.principal() if record else None
