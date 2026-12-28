"""Use fake Redis by default or a dedicated namespace on the integration server."""

import asyncio
import hashlib
import json
import os
import re
import uuid

import fakeredis
import pytest
from pydantic import ValidationError
from redis.asyncio import Redis

from gpu_utilizer.api import access_keys
from gpu_utilizer.api.access_keys import AccessKeyLimit, AccessKeys, KeyRequest
from gpu_utilizer.api.permissions import CLIENT_SCOPES, Principal


@pytest.fixture
async def key_store():
    namespace = f"gpu_utilizer:test:{uuid.uuid4().hex}"
    url = os.getenv("GPU_UTILIZER_TEST_REDIS_URL")
    async with Redis.from_url(url) if url else fakeredis.FakeAsyncRedis() as db:
        try:
            yield db, namespace, AccessKeys(db, namespace)
        finally:
            owned = [key async for key in db.scan_iter(match=f"{namespace}:*")]
            if owned:
                await db.delete(*owned)


async def test_issue_discloses_secret_only_once_and_revoke_is_immediate(key_store):
    db, namespace, store = key_store
    issued = await store.issue(KeyRequest(name="  Тест  "), "static:admin")
    token = issued.pop("key")
    assert re.fullmatch(r"guk_[0-9a-f]{32}_[0-9a-f]{64}", token)
    _, key_id, suffix = token.split("_")
    assert issued == {
        "id": key_id,
        "name": "Тест",
        "scopes": ["jobs:submit"],
        "created_by": "static:admin",
        "created_at": issued["created_at"],
        "expires_at": issued["created_at"] + 86400,
    }
    index = f"{namespace}:access_keys"
    key = f"{index}:{key_id}"
    assert await db.zrange(index, 0, -1) == [key_id.encode()]
    raw = await db.get(key)
    assert suffix.encode() not in raw
    assert json.loads(raw) == {
        **issued,
        "digest": hashlib.sha256(bytes.fromhex(suffix)).hexdigest(),
    }
    assert 0 < await db.ttl(key) <= 86400
    assert 0 < await db.ttl(index) <= 86400

    replica = AccessKeys(db, namespace)
    assert await replica.list_keys() == [issued]
    principal = Principal(
        f"key:{key_id}", frozenset({"jobs:submit"}), "key", issued["expires_at"]
    )
    assert await replica.authenticate(token) == principal
    assert await store.lookup(key_id) == principal
    assert (
        await store.authenticate(token[:-1] + ("0" if token[-1] != "0" else "1"))
        is None
    )
    assert await store.authenticate(token + "\n") is None
    other = AccessKeys(db, f"{namespace}:other")
    assert await other.authenticate(token) is None
    assert await other.list_keys() == []
    assert not await other.revoke(key_id)
    assert await replica.revoke(key_id)
    assert await store.authenticate(token) is None
    assert await store.lookup(key_id) is None
    assert not await store.revoke(key_id)
    assert await store.list_keys() == []


@pytest.mark.parametrize(
    "fields",
    [
        {"name": "  "},
        {"name": "x" * 81},
        {"scopes": ["gpu:admin"]},
        {"scopes": ["jobs:submit", "gpu:admin"]},
        {"scopes": ["jobs:read", "jobs:read"]},
        {"scopes": []},
        {"scopes": ["*"]},
        {"created_by": "admin"},
        {"ttl_seconds": 59},
        {"ttl_seconds": 31536001},
        {"ttl_seconds": "86400"},
    ],
)
def test_reject_invalid_request(fields):
    with pytest.raises(ValidationError):
        KeyRequest.model_validate({"name": "demo", **fields})


async def test_mutated_request_cannot_escalate_permissions(key_store):
    _, _, store = key_store
    spec = KeyRequest(name="demo")
    spec.scopes.append("gpu:admin")
    with pytest.raises(ValidationError):
        await store.issue(spec, "admin")
    assert await store.list_keys() == []


async def test_corrupt_rows_and_untrusted_ids_fail_closed(key_store, caplog):
    db, namespace, store = key_store
    issued = await store.issue(KeyRequest(name="demo"), "admin")
    key_id, token = issued["id"], issued["key"]
    index = f"{namespace}:access_keys"
    key = f"{index}:{key_id}"
    original = json.loads(await db.get(key))
    for fields in ({"id": "wrong"}, {"expires_at": 1}, {"scopes": ["gpu:admin"]}):
        await db.set(key, json.dumps(original | fields))
        assert await store.authenticate(token) is None
        assert await store.lookup(key_id) is None
        assert await store.list_keys() == []
    assert "Rejected invalid access key" in caplog.text
    assert original["digest"] not in caplog.text

    bad_id = f"{key_id}:other"
    await db.zadd(index, {bad_id: issued["expires_at"], b"\xff": 1})
    await db.set(f"{index}:{bad_id}", json.dumps(original | {"id": bad_id}))
    assert await store.lookup(bad_id) is None
    assert not await store.revoke(bad_id)
    assert await db.exists(f"{index}:{bad_id}")
    assert await store.list_keys() == []


async def test_atomic_limit_and_expired_slot_reuse(monkeypatch, key_store):
    db, namespace, store = key_store
    monkeypatch.setattr(access_keys, "MAX_KEYS", 2)
    spec = KeyRequest(name="demo", scopes=sorted(CLIENT_SCOPES), ttl_seconds=60)
    attempts = await asyncio.gather(
        *(store.issue(spec, "admin") for _ in range(5)), return_exceptions=True
    )
    assert sum(isinstance(result, AccessKeyLimit) for result in attempts) == 3
    first, second = [result for result in attempts if isinstance(result, dict)]
    assert len(await store.list_keys()) == 2
    assert first["scopes"] == sorted(CLIENT_SCOPES)
    index = f"{namespace}:access_keys"
    # Simulate Redis TTL expiry while the sorted set retains the expired ID.
    await db.expireat(f"{index}:{first['id']}", 1)
    await db.zadd(index, {first["id"]: 1})
    assert await store.authenticate(first["key"]) is None
    assert await store.lookup(first["id"]) is None
    assert await store.authenticate(second["key"])
    assert len(await store.list_keys()) == 1
    await store.issue(KeyRequest(name="replacement", ttl_seconds=31536000), "admin")
    assert len(await store.list_keys()) == 2
    assert await db.ttl(index) > 86400
