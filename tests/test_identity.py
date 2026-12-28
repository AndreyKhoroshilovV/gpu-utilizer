"""Use real signatures and mock the provider's HTTPS endpoints."""

import asyncio
from base64 import b64decode, urlsafe_b64encode
from functools import partial
from hashlib import sha256
from time import time
from urllib.parse import parse_qs

import httpx
import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import ec, rsa
from jwt.algorithms import ECAlgorithm, RSAAlgorithm

from gpu_utilizer.api import identity
from gpu_utilizer.api.identity import IdentityProvider
from gpu_utilizer.api.permissions import AuthUnavailable, InvalidCredential, Principal
from gpu_utilizer.config.settings import Settings

ISSUER = "https://id.example.org/tenant/"
DISCOVERY = ISSUER + ".well-known/openid-configuration"
KEYS = ISSUER + "keys"
TOKEN = ISSUER + "token"
TELEPORT_KEYS = "https://cluster.example.org/.well-known/jwks.json"
APP = "http://127.0.0.1:8000"
VERIFIER = "dBjftJeZ4CVP-mB92K27uhbUJU1p1r_wW1gFWFOEjXk"  # RFC 7636, appendix B


@pytest.fixture(scope="module")
def key():
    return rsa.generate_private_key(public_exponent=65537, key_size=2048)


@pytest.fixture
def cfg():
    return Settings(
        _env_file=None,
        oidc_issuer=ISSUER,
        oidc_audience="api",
        oidc_client_id="panel",
        oidc_client_secret="s:e +",
        oidc_redirect_uri=APP + "/auth/oidc/callback",
        oidc_groups_claim="teams",
        oidc_group_scopes={"readers": ["jobs:read"]},
        teleport_issuer="cluster",
        teleport_audience=APP,
        teleport_jwks_url=TELEPORT_KEYS,
        teleport_role_scopes={"ops": ["gpu:admin"]},
    )


@pytest.fixture
def remote(key, monkeypatch):
    public = RSAAlgorithm.to_jwk(key.public_key(), as_dict=True)
    routes = {
        DISCOVERY: {
            "issuer": ISSUER,
            "authorization_endpoint": ISSUER + "authorize?tenant=1",
            "token_endpoint": TOKEN,
            "jwks_uri": KEYS,
        },
        KEYS: {"keys": [dict(public, kid="one", use="sig")]},
        TELEPORT_KEYS: {"keys": [public]},
        TOKEN: {"token_type": "Bearer", "access_token": "api-token"},
    }
    calls = []

    def handle(request):
        calls.append(request)
        value = routes[str(request.url)]
        if isinstance(value, Exception):
            raise value
        if isinstance(value, httpx.Response):
            return value
        return httpx.Response(200, json=value)

    client = partial(httpx.AsyncClient, transport=httpx.MockTransport(handle))
    monkeypatch.setattr(identity.httpx, "AsyncClient", client)
    return routes, calls


@pytest.fixture
def claims():
    now = int(time())
    return dict(iss=ISSUER, aud="api", sub="alice", exp=now + 120, iat=now - 1)


@pytest.fixture
def login(claims):
    return dict(claims, aud=["panel"], azp="panel", nonce="unique", teams=["readers"])


async def test_disabled_provider_rejects_jwt_without_network(remote):
    provider = IdentityProvider(Settings(_env_file=None))
    assert await provider.access_token("unexpected") is None
    assert await provider.teleport("unexpected") is None
    with pytest.raises(AuthUnavailable):
        await provider.authorize_url("state", "unique", VERIFIER)
    assert not remote[1]


async def test_access_scopes_come_only_from_scope_and_configured_jwks(
    cfg, key, claims, remote
):
    cfg.oidc_jwks_url = KEYS
    claims.update(
        scope="jobs:read jobs:submit invalid",
        roles=["ops"],
        teams=["readers"],
        scp=["gpu:admin"],
    )
    token = jwt.encode(claims, key, "RS256", headers={"kid": "one", "typ": "at+jwt"})
    principal = await IdentityProvider(cfg).access_token(token)
    assert principal == Principal(
        "alice", frozenset({"jobs:read", "jobs:submit"}), "oauth", claims["exp"]
    )
    assert [str(call.url) for call in remote[1]] == [KEYS]


async def test_es256_with_discovery_and_isolated_teleport_keys(cfg, remote, claims):
    signing = ec.generate_private_key(ec.SECP256R1())
    remote[0][KEYS] = {"keys": [ECAlgorithm.to_jwk(signing.public_key(), as_dict=True)]}
    provider = IdentityProvider(cfg)
    token = jwt.encode(claims, signing, "ES256")
    assert await provider.access_token(token) == Principal(
        "alice", frozenset(), "oauth", claims["exp"]
    )
    with pytest.raises(InvalidCredential):
        await provider.teleport(
            jwt.encode(dict(claims, iss="cluster", aud=APP), signing, "ES256")
        )
    assert [str(call.url) for call in remote[1]] == [DISCOVERY, KEYS]


@pytest.mark.parametrize(
    "changes",
    [
        {"iss": "https://id.example.org/tenant"},
        {"aud": "panel"},
        {"aud": ["panel", "api"]},
        {"sub": ""},
        {"exp": 1},
        {"exp": None},
        {"exp": "9999999999"},
        {"iat": 9999999999},
        {"nbf": 9999999999},
        {"nbf": {}},
        {"token_use": "id"},
        {"scope": ["gpu:admin"]},
    ],
)
async def test_invalid_claims_rejected(cfg, key, claims, remote, changes):
    token = jwt.encode(dict(claims, **changes), key, "RS256")
    with pytest.raises(InvalidCredential):
        await IdentityProvider(cfg).access_token(token)


async def test_unsupported_jwt_rejected_before_fetching_keys(cfg, claims, key, remote):
    provider = IdentityProvider(cfg)
    for token in (
        "malformed",
        jwt.encode(claims, "", "none"),
        jwt.encode(claims, "a" * 32, "HS256"),
        jwt.encode(claims, key, "RS256", headers={"typ": "id+jwt"}),
    ):
        with pytest.raises(InvalidCredential):
            await provider.access_token(token)
    assert not remote[1]


async def test_teleport_accepts_kidless_assertions_during_rotation(cfg, key, remote):
    old = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    remote[0][TELEPORT_KEYS]["keys"].insert(
        0, RSAAlgorithm.to_jwk(old.public_key(), as_dict=True)
    )
    now = int(time())
    claims = dict(
        iss="cluster",
        aud=[APP],
        sub="alice",
        username="alice",
        nbf=now - 10,
        exp=now + 120,
        scope="gpu:admin",
        traits={"roles": ["ops"]},
    )
    provider = IdentityProvider(cfg)
    for roles, expected in (([], set()), (["admin"], set()), (["ops"], {"gpu:admin"})):
        token = jwt.encode(dict(claims, roles=roles), key, "RS256")
        assert await provider.teleport(token) == Principal(
            "alice", frozenset(expected), "teleport", now + 120
        )
    for changes in ({"roles": "ops"}, {"iss": "other"}, {"aud": ["other"]}):
        with pytest.raises(InvalidCredential):
            await provider.teleport(jwt.encode(dict(claims, **changes), key, "RS256"))
    assert [str(call.url) for call in remote[1]] == [TELEPORT_KEYS]


async def test_key_rotation_and_unknown_kid_refresh_limit(
    cfg, key, claims, remote, monkeypatch
):
    routes, calls = remote
    clock = 0.0
    monkeypatch.setattr(identity, "monotonic", lambda: clock)
    provider = IdentityProvider(cfg)

    async def verify(kid):
        token = jwt.encode(claims, key, "RS256", headers={"kid": kid})
        return await provider.access_token(token)

    assert await verify("one")
    clock += 35
    routes[KEYS]["keys"][0]["kid"] = "two"
    await asyncio.gather(*(verify("two") for _ in range(5)))
    for kid in ("one", "three", "four"):
        with pytest.raises(InvalidCredential):
            await verify(kid)
    assert [str(call.url) for call in calls] == [DISCOVERY, KEYS, KEYS]
    routes[KEYS] = httpx.ConnectError("unavailable")
    clock += 35
    with pytest.raises(AuthUnavailable):
        await verify("unknown")
    assert await verify("two")
    clock += 301
    with pytest.raises(AuthUnavailable):
        await verify("two")


async def test_signature_and_key_use_checked(cfg, key, claims, remote):
    routes, _ = remote
    unknown = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    token = jwt.encode(claims, unknown, "RS256", headers={"kid": "one"})
    with pytest.raises(InvalidCredential):
        await IdentityProvider(cfg).access_token(token)
    routes[KEYS]["keys"][0]["use"] = "enc"
    with pytest.raises(AuthUnavailable):
        await IdentityProvider(cfg).access_token(jwt.encode(claims, key, "RS256"))


async def test_login_uses_pkce_nonce_client_auth_and_only_mapped_groups(
    cfg, remote, login, key
):
    routes, calls = remote
    provider = IdentityProvider(cfg)
    url = httpx.URL(await provider.authorize_url("state", "unique", VERIFIER))
    assert str(url).startswith(ISSUER + "authorize?")
    assert dict(url.params) == {
        "tenant": "1",
        "scope": "openid profile",
        "response_type": "code",
        "client_id": "panel",
        "redirect_uri": cfg.oidc_redirect_uri,
        "state": "state",
        "nonce": "unique",
        "code_challenge_method": "S256",
        "code_challenge": "E9Melhoa2OwvFrEMTJguCHaoeK1t8URWbuGJSstw-cM",
    }
    digest = sha256(b"api-token").digest()[:16]
    login.update(
        at_hash=urlsafe_b64encode(digest).rstrip(b"=").decode(),
        scope="gpu:admin",
        roles=["ops"],
    )
    routes[TOKEN]["id_token"] = jwt.encode(login, key, "RS256")
    principal = await provider.exchange("one-time-code", "unique", VERIFIER)
    assert principal == Principal(
        "alice", frozenset({"jobs:read"}), "oidc", login["exp"]
    )
    assert [str(call.url) for call in calls] == [DISCOVERY, TOKEN, KEYS]
    post = calls[1]
    assert post.method == "POST"
    assert (
        b64decode(post.headers["Authorization"].removeprefix("Basic "))
        == b"panel:s%3Ae+%2B"
    )
    assert parse_qs(post.content.decode()) == {
        "grant_type": ["authorization_code"],
        "code": ["one-time-code"],
        "code_verifier": [VERIFIER],
        "redirect_uri": [cfg.oidc_redirect_uri],
    }


@pytest.mark.parametrize("secret", [None, "private"])
async def test_public_pkce_or_client_secret_post(cfg, key, login, remote, secret):
    cfg.oidc_client_secret = secret
    routes, calls = remote
    routes[DISCOVERY]["token_endpoint_auth_methods_supported"] = [
        "client_secret_post",
        "none",
    ]
    routes[TOKEN]["id_token"] = jwt.encode(dict(login, teams=["ops"]), key, "RS256")
    assert not (await IdentityProvider(cfg).exchange("code", "unique", VERIFIER)).scopes
    assert "authorization" not in calls[1].headers
    data = parse_qs(calls[1].content.decode())
    assert data["client_id"] == ["panel"]
    assert data.get("client_secret") == ([secret] if secret else None)


@pytest.mark.parametrize(
    "changes",
    [
        {"nonce": "wrong"},
        {"nonce": None},
        {"aud": "api"},
        {"aud": ["panel", "other"]},
        {"azp": "other"},
        {"at_hash": "wrong"},
        {"iat": None},
        {"exp": 1},
        {"token_use": "access"},
        {"teams": "readers"},
    ],
)
async def test_id_token_is_bound_to_login(cfg, login, key, remote, changes):
    login.update(changes)
    if login["iat"] is None:
        del login["iat"]
    remote[0][TOKEN]["id_token"] = jwt.encode(login, key, "RS256")
    with pytest.raises(InvalidCredential):
        await IdentityProvider(cfg).exchange("code", "unique", VERIFIER)


@pytest.mark.parametrize(
    "changes",
    [
        {"issuer": ISSUER.rstrip("/")},
        {"authorization_endpoint": "http://id.example.org/insecure"},
        {"authorization_endpoint": "https://user:pass@id.example.org/authorize"},
        {"code_challenge_methods_supported": ["plain"]},
    ],
)
async def test_discovery_validates_metadata_before_redirect(cfg, remote, changes):
    remote[0][DISCOVERY].update(changes)
    with pytest.raises(AuthUnavailable):
        await IdentityProvider(cfg).authorize_url("state", "unique", VERIFIER)


async def test_discovery_cannot_send_credentials_over_plain_http(
    cfg, key, claims, remote
):
    routes, calls = remote
    routes[DISCOVERY].update(
        token_endpoint="http://id.example.org/token",
        jwks_uri="http://id.example.org/keys",
    )
    provider = IdentityProvider(cfg)
    with pytest.raises(AuthUnavailable):
        await provider.exchange("code", "unique", VERIFIER)
    with pytest.raises(AuthUnavailable):
        await provider.access_token(jwt.encode(claims, key, "RS256"))
    assert [str(call.url) for call in calls] == [DISCOVERY]


@pytest.mark.parametrize(
    "failure, error",
    [
        (httpx.Response(400, json={"error": "invalid_grant"}), InvalidCredential),
        (httpx.Response(400, json={"error": "invalid_client"}), AuthUnavailable),
        (httpx.Response(200, text="secret"), InvalidCredential),
        (httpx.Response(200, json=[]), InvalidCredential),
        (httpx.Response(200, json={"id_token": "secret"}), InvalidCredential),
        (
            httpx.Response(307, headers={"location": "https://redirect.example.org"}),
            AuthUnavailable,
        ),
        (httpx.Response(502, text="secret"), AuthUnavailable),
        (httpx.ConnectError("secret"), AuthUnavailable),
    ],
)
async def test_token_failures_never_echo_secrets_or_follow_redirects(
    cfg, remote, failure, error
):
    remote[0][TOKEN] = failure
    with pytest.raises(error) as caught:
        await IdentityProvider(cfg).exchange("secret-code", "unique", VERIFIER)
    assert "secret" not in str(caught.value)
    assert [str(call.url) for call in remote[1]] == [DISCOVERY, TOKEN]
