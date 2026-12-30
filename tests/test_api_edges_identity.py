"""Malformed provider metadata, bounded verification and retry behavior."""

from unittest.mock import AsyncMock, Mock

import httpx
import pytest

from gpu_utilizer.api import identity
from gpu_utilizer.api.permissions import AuthUnavailable, InvalidCredential
from gpu_utilizer.launcher import _PrivateSettings as Settings


@pytest.fixture
def provider():
    return identity.IdentityProvider(
        Settings(
            oidc_client_id="web",
            oidc_client_secret="unused",
            oidc_issuer="https://id.invalid",
            oidc_redirect_uri="https://ui.invalid/auth/oidc/callback",
        )
    )


async def test_failure_cooldown_does_not_block_another_source(monkeypatch):
    fetch = AsyncMock(side_effect=[AuthUnavailable, {"state": "ok"}])
    monkeypatch.setattr(identity, "_request", fetch)
    cache = identity._Cache(lambda x: x)
    for _ in range(2):
        with pytest.raises(AuthUnavailable):
            await cache.get("https://id.invalid/old")
    fetch.assert_awaited_once()
    assert await cache.get("https://id.invalid/new") == {"state": "ok"}


@pytest.mark.parametrize(
    "keys",
    [
        "invalid",
        [
            {"key_ops": ["issue"]},
            {"kty": "mismatch"},
            {"kty": "RSA", "alg": "RS512"},
            {"kty": "RSA"},
        ],
    ],
)
def test_provider_without_usable_signing_keys_is_unavailable(keys):
    with pytest.raises(AuthUnavailable):
        identity._keys({"keys": keys})


def test_reject_oversized_tokens_and_unbounded_verification():
    with pytest.raises(InvalidCredential):
        identity._header("x" * 65537, "oidc")
    with pytest.raises(InvalidCredential):
        identity._decode(
            "unused", {"alg": "RS256"}, [Mock(algorithm_name="RS256")] * 9, "iss", "aud"
        )


async def test_missing_issuer_and_invalid_browser_state_fail_before_discovery(
    provider, monkeypatch
):
    discovery = AsyncMock()
    monkeypatch.setattr(provider, "_discovery", discovery)
    with pytest.raises(AuthUnavailable):
        await provider._verify("token", "oidc", None, "aud")
    with pytest.raises(InvalidCredential):
        await provider.authorize_url("state", "nonce", "short")
    with pytest.raises(InvalidCredential):
        await provider.authorize_url("", "nonce", "v" * 43)
    with pytest.raises(InvalidCredential):
        await provider.exchange("", "nonce", "v" * 43)
    discovery.assert_not_awaited()


@pytest.mark.parametrize("methods", ["client_secret_basic", []])
async def test_unusable_authentication_methods_never_send_client_secret(
    provider, monkeypatch, methods
):
    request = AsyncMock()
    monkeypatch.setattr(identity, "_request", request)
    monkeypatch.setattr(
        provider,
        "_discovery",
        AsyncMock(
            return_value={
                "token_endpoint_auth_methods_supported": methods,
                "token_endpoint": "https://id.invalid/token",
            }
        ),
    )
    with pytest.raises(AuthUnavailable):
        await provider.exchange("code", "nonce", "v" * 43)
    request.assert_not_awaited()


@pytest.mark.parametrize("url", [None, "https://id.invalid/login"])
async def test_missing_or_unparseable_authorization_endpoint(
    provider, monkeypatch, url
):
    monkeypatch.setattr(
        provider, "_discovery", AsyncMock(return_value={"authorization_endpoint": url})
    )
    monkeypatch.setattr(httpx, "URL", Mock(side_effect=httpx.InvalidURL("bad")))
    with pytest.raises(AuthUnavailable):
        await provider.authorize_url("state", "nonce", "v" * 43)
