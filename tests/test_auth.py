"""Cross-transport authorization and actual browser session round trips."""

import base64
import hashlib
import json
import time
from contextlib import asynccontextmanager
from urllib.parse import parse_qs, urlsplit

import fakeredis
import grpc
import httpx
import jwt
import jwt.algorithms
import pytest
from cryptography.hazmat.primitives.asymmetric import rsa
from fastapi.routing import APIRoute
from pydantic import ValidationError

from gpu_utilizer import GPUTask, GPUUtilizer
from gpu_utilizer.api import identity
from gpu_utilizer.api.auth_http import ProtectedRoute
from gpu_utilizer.api.permissions import PUBLIC
from gpu_utilizer.api.server import create_app
from gpu_utilizer.api.v1 import jobs_pb2 as pb
from gpu_utilizer.api.v1.jobs_pb2_grpc import JobsStub
from gpu_utilizer.config import Settings
from gpu_utilizer.core import queue_manager

CSRF = {"X-GPU-CSRF": "1"}
JOB = {"task": {"model": "demo"}}
ADMIN = "test-admin-only"
SESSION = "__Host-gpu_session"


def bearer(token):
    return {"Authorization": f"Bearer {token}"}


@pytest.fixture
def service(tmp_path, monkeypatch):
    for name in Settings.model_fields:
        if name.startswith(("oidc_", "teleport_", "auth_")) or name in {
            "api_key",
            "admin_api_key",
            "allow_unauthenticated",
        }:
            monkeypatch.delenv(name.upper(), raising=False)
    redis = fakeredis.FakeServer()
    monkeypatch.setattr(
        queue_manager.redis_async,
        "from_url",
        lambda *args, **kwargs: fakeredis.FakeAsyncRedis(server=redis),
    )

    @asynccontextmanager
    async def start(**kwargs):
        cfg = Settings(
            _env_file=None,
            api_only=True,
            grpc_host="127.0.0.1",
            grpc_port=0,
            grpc_enabled=True,
            gpu_ids=[],
            artifact_root=str(tmp_path),
            **kwargs,
        )
        app = create_app(cfg)
        async with (
            app.router.lifespan_context(app),
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="https://test"
            ) as client,
        ):
            yield client, f"grpc://127.0.0.1:{app.state.server.grpc_port}", app

    return start


async def test_default_deny_and_all_routes_marked(service):
    async with service() as (web, url, app):
        paths = {
            route.path: route for route in app.routes if isinstance(route, APIRoute)
        }
        for route in paths.values():
            assert isinstance(route, ProtectedRoute)
            assert hasattr(route.endpoint, "__gpu_scope__")
        assert {
            path for path, r in paths.items() if r.endpoint.__gpu_scope__ == PUBLIC
        } == {
            "/health",
            "/login",
            "/auth/config",
            "/auth/logout",
            "/auth/oidc/login",
            "/auth/oidc/callback",
        }
        assert (await web.get("/health")).status_code == 200
        assert (await web.get("/")).headers["location"] == "/login"
        assert (await web.get("/login")).status_code == 200
        assert not (await web.get("/auth/config")).json()["configured"]
        for path in ("/status", "/docs", "/openapi.json", "/redoc", "/admin/keys"):
            assert (await web.get(path)).status_code == 401
        for path in ("/jobs", "/jobs/batch", "/artifacts", "/results"):
            response = await web.post(path, content=b"malformed")
            assert response.status_code == 401
            assert response.headers["www-authenticate"] == "Bearer"
        async with grpc.aio.insecure_channel(url.removeprefix("grpc://")) as channel:
            rpc = JobsStub(channel)
            assert await rpc.Health(pb.Empty())
            with pytest.raises(grpc.aio.AioRpcError) as denied:
                await rpc.Submit(pb.Submission())
            assert denied.value.code() == grpc.StatusCode.UNAUTHENTICATED


async def test_explicit_development_mode(service):
    async with service(allow_unauthenticated=True) as (web, url, _):
        assert (await web.get("/")).status_code == 200
        me = (await web.get("/auth/me")).json()
        assert (
            me["method"] == "disabled" and me["can_admin"] and not me["can_manage_keys"]
        )
        assert (await web.post("/jobs", json=JOB)).status_code == 200
        assert (await web.post("/admin/keys", json={"name": "bad"})).status_code == 403
        async with GPUUtilizer(url) as sdk:
            assert await sdk.submit(GPUTask(model="demo"))
            with pytest.raises(grpc.aio.AioRpcError) as denied:
                await sdk.list_keys()
            assert denied.value.code() == grpc.StatusCode.PERMISSION_DENIED


async def test_static_client_never_inherits_admin_and_duplicate_headers_rejected(
    service,
):
    async with service(api_key="normal") as (web, url, app):
        headers = bearer("normal")
        assert (await web.get("/auth/me", headers=headers)).json()["can_admin"] is False
        assert (await web.get("/dead", headers=headers)).status_code == 403
        assert (
            await web.post("/admin/keys", headers=headers, json={"name": "bad"})
        ).status_code == 403
        repeated = [("authorization", "Bearer normal")] * 2
        assert (await web.post("/jobs", headers=repeated, json=JOB)).status_code == 401
        async with grpc.aio.insecure_channel(url.removeprefix("grpc://")) as channel:
            rpc = JobsStub(channel)
            with pytest.raises(grpc.aio.AioRpcError) as denied:
                await rpc.Status(pb.Empty(), metadata=repeated)
            assert denied.value.code() == grpc.StatusCode.UNAUTHENTICATED

        @app.get("/new")
        async def unmarked():
            return {}

        assert (await web.get("/new", headers=headers)).status_code == 403


async def test_submit_only_key_and_revocation(service):
    async with service(admin_api_key=ADMIN) as (web, url, _):
        result = await web.post(
            "/admin/keys", headers=bearer(ADMIN), json={"name": "ci"}
        )
        assert result.status_code == 201
        key = result.json()
        assert key["scopes"] == ["jobs:submit"]
        for field in ("api_key", "admin_api_key"):
            client_settings = Settings(_env_file=None, **{field: key["key"]})
            with pytest.raises(ValueError, match="client environment only"):
                create_app(client_settings)
        headers = bearer(key["key"])
        assert (await web.post("/jobs", headers=headers, json=JOB)).status_code == 200
        assert (
            await web.post("/jobs/batch", headers=headers, json=[JOB])
        ).status_code == 200
        for method, path in (
            ("GET", "/"),
            ("GET", "/jobs"),
            ("POST", "/artifacts"),
            ("DELETE", "/jobs/id"),
            ("GET", "/admin/keys"),
            ("GET", "/jobs/id/result"),
            ("POST", "/auth/session"),
        ):
            assert (
                await web.request(method, path, headers=headers | CSRF)
            ).status_code == 403
        async with GPUUtilizer(url, api_key=key["key"]) as sdk:
            assert await sdk.submit(GPUTask(model="demo"))
            assert (
                await web.delete("/admin/keys/" + key["id"], headers=bearer(ADMIN))
            ).status_code == 204
            assert (
                await web.post("/jobs", headers=headers, json=JOB)
            ).status_code == 401
            with pytest.raises(grpc.aio.AioRpcError) as denied:
                await sdk.submit(GPUTask(model="demo"))
            assert denied.value.code() == grpc.StatusCode.UNAUTHENTICATED


async def test_browser_session_csrf_rotation_logout_and_replay(service):
    async with service(admin_api_key=ADMIN) as (web, _, app):
        assert (
            await web.post("/auth/session", headers=bearer(ADMIN))
        ).status_code == 403
        login = await web.post("/auth/session", headers=bearer(ADMIN) | CSRF)
        assert login.json() == {"authenticated": True}
        assert ADMIN not in login.headers["set-cookie"]
        for flag in ("Secure", "HttpOnly", "SameSite=lax", "Path=/"):
            assert flag in login.headers["set-cookie"]
        session = web.cookies[SESSION]
        db = app.state.server.auth.db
        records = await db.keys("*:auth:session:*")
        assert len(records) == 1
        raw = str(await db.get(records[0]))
        assert session not in raw and ADMIN not in raw
        assert (await web.get("/")).status_code == 200
        assert (await web.get("/docs")).status_code == 200
        assert (await web.get("/openapi.json")).json()["security"] == [{"Bearer": []}]
        assert (await web.get("/auth/me")).json()["can_admin"]
        assert (
            await web.get("/admin/keys", headers=bearer("invalid"))
        ).status_code == 401
        for unsafe in ({}, CSRF | {"Sec-Fetch-Site": "cross-site"}):
            assert (
                await web.post("/admin/keys", headers=unsafe, json={"name": "bad"})
            ).status_code == 403
            assert (await web.post("/auth/logout", headers=unsafe)).status_code == 403
        assert (
            await web.post("/admin/keys", headers=CSRF, json={"name": "ok"})
        ).status_code == 201
        await web.post("/auth/session", headers=bearer(ADMIN) | CSRF)
        new = web.cookies[SESSION]
        assert session != new and not await db.exists(records[0])
        assert (await web.post("/auth/logout", headers=CSRF)).status_code == 204
        assert SESSION not in web.cookies
        assert (
            await web.get("/auth/me", headers={"cookie": f"{SESSION}={new}"})
        ).status_code == 401


async def test_browser_rechecks_issued_keys_and_static_settings(service):
    async with service(admin_api_key=ADMIN) as (web, url, app):
        async with GPUUtilizer(url, api_key=ADMIN) as admin:
            issued = await admin.issue_key("dashboard", scopes=["jobs:read"])
            assert (
                await web.post("/auth/session", headers=bearer(issued["key"]) | CSRF)
            ).status_code == 200
            assert (await web.get("/auth/me")).json()["can_submit"] is False
            assert (await web.post("/jobs", headers=CSRF, json=JOB)).status_code == 403
            assert await admin.revoke_key(issued["id"])
            assert (await web.get("/auth/me")).status_code == 401
        await web.post("/auth/session", headers=bearer(ADMIN) | CSRF)
        app.state.server.settings.admin_api_key = "rotated"
        assert (await web.get("/auth/me")).status_code == 401


@pytest.mark.parametrize(
    "config",
    [
        {"allow_unauthenticated": True, "api_key": "secret"},
        {
            "allow_unauthenticated": True,
            "oidc_issuer": "https://id.test",
            "oidc_audience": "gpu",
        },
        {"admin_api_key": "same", "api_key": "same"},
        {"oidc_issuer": "http://id.test", "oidc_audience": "gpu"},
        {
            "oidc_issuer": "https://id.test",
            "oidc_audience": "gpu",
            "oidc_client_id": "gpu",
            "oidc_redirect_uri": "https://test/auth/oidc/callback",
        },
        {"oidc_client_id": "panel"},
        {"teleport_issuer": "cluster"},
        {
            "teleport_issuer": "cluster",
            "teleport_jwks_url": "https://proxy.test/keys",
            "teleport_audience": "gpu",
            "teleport_role_scopes": {"team": ["invalid"]},
        },
    ],
)
def test_invalid_auth_settings(service, config):
    with pytest.raises(ValidationError):
        Settings(_env_file=None, **config)


async def test_signed_sso_oauth_and_teleport(service, monkeypatch):
    issuer = "https://id.test"
    rsa_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    public = json.loads(jwt.algorithms.RSAAlgorithm.to_jwk(rsa_key.public_key()))
    now = int(time.time())

    def sign(aud, **claims):
        return jwt.encode(
            {
                "iss": issuer,
                "sub": "alice",
                "aud": aud,
                "exp": now + 120,
                "iat": now,
                **claims,
            },
            rsa_key,
            algorithm="RS256",
        )

    flow = {}

    async def provider(url, data=None, auth=None):
        if url == issuer + "/.well-known/openid-configuration":
            return {
                "issuer": issuer,
                "authorization_endpoint": issuer + "/authorize",
                "token_endpoint": issuer + "/token",
                "jwks_uri": issuer + "/jwks",
            }
        if url in {issuer + "/jwks", "https://proxy.test/keys"}:
            return {"keys": [public]}
        assert data is not None
        assert url == issuer + "/token" and data["code"] == "sample"
        proof = hashlib.sha256(data["code_verifier"].encode()).digest()
        assert (
            base64.urlsafe_b64encode(proof).decode().rstrip("=")
            == flow["code_challenge"]
        )
        return {
            "id_token": sign("panel", nonce=flow["nonce"], groups=["staff"]),
            "access_token": "sensitive",
            "token_type": "Bearer",
        }

    monkeypatch.setattr(identity, "_request", provider)
    async with service(
        oidc_issuer=issuer,
        oidc_audience="gpu",
        oidc_client_id="panel",
        oidc_redirect_uri="https://test/auth/oidc/callback",
        oidc_group_scopes={"staff": ["gpu:admin"]},
        teleport_issuer="cluster",
        teleport_jwks_url="https://proxy.test/keys",
        teleport_audience="https://test",
        teleport_role_scopes={"team": ["jobs:read"]},
    ) as (web, url, _):
        token = sign("gpu", scope="jobs:submit")
        assert (
            await web.post("/jobs", json=JOB, headers=bearer(token))
        ).status_code == 200
        assert (await web.get("/auth/me", headers=bearer(token))).status_code == 403
        async with GPUUtilizer(url, api_key=token) as sdk:
            assert await sdk.submit(GPUTask(model="demo"))
        assert (
            await web.get("/auth/me", headers=bearer(sign("panel", scope="gpu:admin")))
        ).status_code == 401
        assertion = {
            "Teleport-Jwt-Assertion": sign(
                "https://test", iss="cluster", roles=["team"]
            )
        }
        assert (await web.get("/auth/me", headers=assertion)).json()[
            "method"
        ] == "teleport"
        assert (await web.get("/admin/keys", headers=assertion)).status_code == 403
        login = await web.get("/auth/oidc/login")
        assert login.status_code == 303
        flow.update(
            {
                k: v[0]
                for k, v in parse_qs(urlsplit(login.headers["location"]).query).items()
            }
        )
        assert flow["code_challenge_method"] == "S256"
        cookie = web.cookies["__Host-gpu_flow"]
        callback = "/auth/oidc/callback?code=sample&state=" + flow["state"]
        assert (await web.get(callback + "bad")).status_code == 401
        web.cookies.clear()
        assert (await web.get(callback)).status_code == 401
        headers = {"Cookie": "__Host-gpu_flow=" + cookie}
        response = await web.get(callback, headers=headers)
        assert response.status_code == 303 and response.headers["location"] == "/"
        assert (await web.get(callback, headers=headers)).status_code == 401
        me = (await web.get("/auth/me")).json()
        assert me["method"] == "oidc" and me["subject"] == "alice" and me["can_admin"]
        assert (
            await web.get("/auth/me", headers={"Teleport-Jwt-Assertion": "fake"})
        ).status_code == 401
