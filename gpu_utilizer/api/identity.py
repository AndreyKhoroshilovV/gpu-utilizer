"""Verify OAuth access tokens, OIDC authorization codes and Teleport assertions."""

from __future__ import annotations

import asyncio
import re
from base64 import urlsafe_b64encode
from collections.abc import Callable
from hashlib import sha256
from secrets import compare_digest
from time import monotonic
from typing import Any, Generic, TypeVar
from urllib.parse import quote_plus

import httpx
import jwt

from ..config.settings import Settings, validate_auth_url
from .permissions import SCOPES, AuthUnavailable, InvalidCredential, Principal

_Document = dict[str, Any]
_T = TypeVar("_T")
_JWT_TYPES = ("jwt", "application/jwt")
_ACCESS_TYPES = (*_JWT_TYPES, "at+jwt", "application/at+jwt")


def _endpoint(value: object) -> str:
    if not isinstance(value, str) or not value:
        raise AuthUnavailable
    try:
        validate_auth_url(value)
    except ValueError:
        raise AuthUnavailable from None
    return value


async def _request(
    url: str, data: dict[str, str] | None = None, auth: httpx.BasicAuth | None = None
) -> _Document:
    """Keep secrets in POST bodies or Basic auth, never follow redirects."""
    try:
        async with httpx.AsyncClient(
            timeout=5.0, follow_redirects=False, trust_env=False
        ) as client:
            response = await client.request(
                "GET" if data is None else "POST", url, data=data, auth=auth
            )
    except (httpx.HTTPError, httpx.InvalidURL, ValueError, OSError):
        raise AuthUnavailable from None
    if response.status_code != 200 and not (
        data is not None and response.status_code == 400
    ):
        raise AuthUnavailable
    malformed = AuthUnavailable if data is None else InvalidCredential
    try:
        result = response.json()
    except (ValueError, RecursionError):
        raise malformed from None
    if not isinstance(result, dict):
        raise malformed
    if data is not None and (response.status_code == 400 or "error" in result):
        if result.get("error") in (
            "invalid_client",
            "unauthorized_client",
            "invalid_scope",
            "unsupported_grant_type",
        ):
            raise AuthUnavailable
        raise InvalidCredential
    return result


class _Cache(Generic[_T]):
    """One bounded slot per metadata source. Coalesce concurrent key refreshes."""

    def __init__(self, parse: Callable[[_Document], _T]) -> None:
        self.parse = parse
        self.lock = asyncio.Lock()
        self.url = ""
        self.value: _T | None = None
        self.expires = self.retry = 0.0

    async def get(self, url: str, *, refresh: bool = False) -> _T:
        if (
            self.url == url
            and not refresh
            and self.value is not None
            and monotonic() < self.expires
        ):
            return self.value
        async with self.lock:
            now = monotonic()
            if self.url != url:
                self.url, self.value, self.retry = url, None, 0.0
            if (
                self.value is not None
                and now < self.expires
                and (not refresh or now < self.retry)
            ):
                return self.value
            if now < self.retry:
                raise AuthUnavailable
            try:
                self.value = self.parse(await _request(url))
            except AuthUnavailable:
                self.retry = monotonic() + 5.0
                raise
            self.expires = monotonic() + 300.0
            self.retry = monotonic() + 30.0
            return self.value


def _keys(document: _Document) -> list[jwt.PyJWK]:
    """Only public signing keys with a known key type and matching algorithm."""
    raw_keys = document.get("keys")
    if not isinstance(raw_keys, list):
        raise AuthUnavailable
    keys = []
    for raw in raw_keys:
        if not isinstance(raw, dict) or raw.get("use", "sig") != "sig" or "d" in raw:
            continue
        ops = raw.get("key_ops", ["verify"])
        if not isinstance(ops, list) or "verify" not in ops:
            continue
        if raw.get("kty") == "RSA":
            algorithm = "RS256"
        elif raw.get("kty") == "EC" and raw.get("crv") == "P-256":
            algorithm = "ES256"
        else:
            continue
        if raw.get("alg", algorithm) != algorithm:
            continue
        try:
            keys.append(jwt.PyJWK.from_dict(raw, algorithm))
        except (jwt.PyJWTError, TypeError, ValueError, OverflowError, AttributeError):
            continue
    if not keys:
        raise AuthUnavailable
    return keys


def _header(token: str, method: str) -> _Document:
    if not token.isascii() or len(token) > 65536:
        raise InvalidCredential
    try:
        header = jwt.get_unverified_header(token)
    except (jwt.PyJWTError, ValueError, RecursionError):
        raise InvalidCredential from None
    algorithms = ("RS256",) if method == "teleport" else ("RS256", "ES256")
    types = _ACCESS_TYPES if method == "oauth" else _JWT_TYPES
    if (
        header.get("alg") not in algorithms
        or str(header.get("typ", "JWT")).lower() not in types
        or "crit" in header
        or "b64" in header
        or ("kid" in header and not header["kid"])
    ):
        raise InvalidCredential
    return header


def _decode(
    token: str,
    header: _Document,
    keys: list[jwt.PyJWK],
    issuer: str,
    audience: str,
) -> _Document | None:
    """Allow a bounded overlap of signing keys for Teleport's kid-less JWTs."""
    kid = header.get("kid")
    matches = [
        key
        for key in keys
        if key.algorithm_name == header["alg"] and (kid is None or key.key_id == kid)
    ]
    if len(matches) > 8:
        raise InvalidCredential
    for key in matches:
        try:
            claims = jwt.decode(
                token,
                key,
                algorithms=[key.algorithm_name],
                issuer=issuer,
                audience=audience,
                options={
                    "require": ["iss", "aud", "sub", "exp"],
                    "enforce_minimum_key_length": True,
                },
            )
        except jwt.InvalidSignatureError:
            continue
        except (jwt.PyJWTError, TypeError, ValueError, OverflowError, RecursionError):
            raise InvalidCredential from None
        if not claims["sub"].strip() or any(
            type(claims[name]) is not int
            for name in ("iat", "nbf", "exp")
            if name in claims
        ):
            raise InvalidCredential
        return claims
    return None


def _mapped(values: object, mapping: dict[str, list[str]]) -> frozenset[str]:
    if not isinstance(values, list) or not all(isinstance(v, str) for v in values):
        raise InvalidCredential
    return SCOPES.intersection(scope for v in values for scope in mapping.get(v, []))


def _digest(text: str, *, half: bool = False) -> str:
    digest = sha256(text.encode("ascii")).digest()
    return urlsafe_b64encode(digest[:16] if half else digest).rstrip(b"=").decode()


class IdentityProvider:
    """Use only the configured issuer and its metadata for key discovery."""

    def __init__(self, cfg: Settings) -> None:
        self.cfg = cfg
        self._metadata = _Cache[_Document](lambda value: value)
        self._oidc_keys = _Cache(_keys)
        self._teleport_keys = _Cache(_keys)

    async def _discovery(self) -> _Document:
        issuer = _endpoint(self.cfg.oidc_issuer)
        doc = await self._metadata.get(
            issuer.rstrip("/") + "/.well-known/openid-configuration"
        )
        if doc.get("issuer") != issuer:
            raise AuthUnavailable
        return doc

    async def _verify(
        self, token: str, method: str, issuer: str | None, audience: str
    ) -> _Document:
        if not issuer:
            raise AuthUnavailable
        header = _header(token, method)
        if method == "teleport":
            cache = self._teleport_keys
            url = _endpoint(self.cfg.teleport_jwks_url)
        else:
            cache = self._oidc_keys
            url = _endpoint(
                self.cfg.oidc_jwks_url or (await self._discovery()).get("jwks_uri")
            )
        keys = await cache.get(url)
        claims = _decode(token, header, keys, issuer, audience)
        if claims is None:
            # Rotation, including providers that omit kid. The cooldown is shared
            # across all key IDs, so random IDs cannot trigger a request per JWT.
            updated = await cache.get(url, refresh=True)
            if updated is not keys:
                claims = _decode(token, header, updated, issuer, audience)
        if claims is None:
            raise InvalidCredential
        return claims

    async def access_token(self, token: str) -> Principal | None:
        cfg = self.cfg
        if not cfg.oidc_audience:
            return None
        claims = await self._verify(token, "oauth", cfg.oidc_issuer, cfg.oidc_audience)
        aud = claims["aud"]
        scope = claims.get("scope", "")
        if (
            cfg.oidc_client_id in ([aud] if isinstance(aud, str) else aud)
            or claims.get("token_use", "access") != "access"
            or not isinstance(scope, str)
        ):
            raise InvalidCredential
        return Principal(
            claims["sub"], SCOPES.intersection(scope.split(" ")), "oauth", claims["exp"]
        )

    async def teleport(self, token: str) -> Principal | None:
        cfg = self.cfg
        if not cfg.teleport_audience:
            return None
        claims = await self._verify(
            token, "teleport", cfg.teleport_issuer, cfg.teleport_audience
        )
        scopes = _mapped(claims.get("roles", []), cfg.teleport_role_scopes)
        return Principal(claims["sub"], scopes, "teleport", claims["exp"])

    def _client(self, nonce: str, verifier: str) -> tuple[str, str]:
        cfg = self.cfg
        if not cfg.oidc_client_id or "openid" not in cfg.oidc_scopes.split():
            raise AuthUnavailable
        if (
            not nonce
            or not nonce.isascii()
            or not re.fullmatch(r"[a-zA-Z0-9._~-]{43,128}", verifier)
        ):
            raise InvalidCredential
        return cfg.oidc_client_id, _endpoint(cfg.oidc_redirect_uri)

    async def authorize_url(self, state: str, nonce: str, verifier: str) -> str:
        client_id, redirect = self._client(nonce, verifier)
        if not state:
            raise InvalidCredential
        doc = await self._discovery()
        methods = doc.get("code_challenge_methods_supported", ["S256"])
        if not isinstance(methods, list) or "S256" not in methods:
            raise AuthUnavailable
        try:
            endpoint = httpx.URL(_endpoint(doc.get("authorization_endpoint")))
        except httpx.InvalidURL:
            raise AuthUnavailable from None
        return str(
            endpoint.copy_merge_params(
                {
                    "response_type": "code",
                    "client_id": client_id,
                    "redirect_uri": redirect,
                    "scope": self.cfg.oidc_scopes,
                    "state": state,
                    "nonce": nonce,
                    "code_challenge": _digest(verifier),
                    "code_challenge_method": "S256",
                }
            )
        )

    async def exchange(self, code: str, nonce: str, verifier: str) -> Principal:
        cfg = self.cfg
        client_id, redirect = self._client(nonce, verifier)
        if not code:
            raise InvalidCredential
        doc = await self._discovery()
        data = {
            "grant_type": "authorization_code",
            "redirect_uri": redirect,
            "code": code,
            "code_verifier": verifier,
        }
        auth = None
        if cfg.oidc_client_secret:
            methods = doc.get(
                "token_endpoint_auth_methods_supported", ["client_secret_basic"]
            )
            if not isinstance(methods, list):
                raise AuthUnavailable
            if "client_secret_basic" in methods:
                auth = httpx.BasicAuth(
                    quote_plus(client_id), quote_plus(cfg.oidc_client_secret)
                )
            elif "client_secret_post" in methods:
                data.update(client_id=client_id, client_secret=cfg.oidc_client_secret)
            else:
                raise AuthUnavailable
        else:
            data["client_id"] = client_id
        result = await _request(_endpoint(doc.get("token_endpoint")), data, auth)
        token, access = result.get("id_token"), result.get("access_token")
        if (
            not isinstance(token, str)
            or not isinstance(access, str)
            or not access
            or not access.isascii()
            or str(result.get("token_type")).lower() != "bearer"
        ):
            raise InvalidCredential
        claims = await self._verify(token, "oidc", cfg.oidc_issuer, client_id)
        if (
            "iat" not in claims
            or claims.get("token_use", "id") != "id"
            or claims["aud"] not in (client_id, [client_id])
            or claims.get("azp", client_id) != client_id
            or not isinstance(claims.get("nonce"), str)
            or not claims["nonce"].isascii()
            or not compare_digest(claims["nonce"], nonce)
            or ("at_hash" in claims and claims["at_hash"] != _digest(access, half=True))
        ):
            raise InvalidCredential
        scopes = _mapped(claims.get(cfg.oidc_groups_claim, []), cfg.oidc_group_scopes)
        return Principal(claims["sub"], scopes, "oidc", claims["exp"])
