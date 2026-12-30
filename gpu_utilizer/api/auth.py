"""Authentication shared by the two transports and server-side browser sessions."""

from __future__ import annotations

import hashlib
import hmac
import json
import re
import secrets
import time
from typing import TYPE_CHECKING

from redis.asyncio import Redis

from .access_keys import AccessKeys, is_issued_key
from .identity import IdentityProvider
from .permissions import (
    ADMIN,
    CLIENT_SCOPES,
    SCOPES,
    AuthUnavailable,
    InvalidCredential,
    Principal,
)
from .tenancy import identity_key

if TYPE_CHECKING:
    from .server import GPUUtilizerServer


def _digest(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def _same(given: str, expected: str | None) -> bool:
    return bool(expected) and hmac.compare_digest(
        given.encode(), (expected or "").encode()
    )


class AccessControl:
    """Stateless checks for bearer tokens and Redis-backed revocable sessions."""

    def __init__(self, service: GPUUtilizerServer) -> None:
        self.service = service
        self.cfg = service.settings
        # CLI and server share Settings. Only client processes may put an
        # issued credential into API_KEY. Treating it as a static server key
        # would bypass both revocation and its original scope restrictions.
        if is_issued_key(self.cfg.api_key) or is_issued_key(self.cfg.admin_api_key):
            raise ValueError("Issued API keys belong in the client environment only")
        self.identity = IdentityProvider(self.cfg)
        self.prefix = f"{self.cfg.namespace}:auth:"

    @property
    def db(self) -> Redis:
        if self.service.queue_manager is None:
            raise AuthUnavailable
        return self.service.queue_manager.db

    @property
    def keys(self) -> AccessKeys:
        return AccessKeys(self.db, self.cfg.namespace)

    async def bearer(self, authorization: str) -> Principal:
        """Validate one Authorization value. A rejected credential never falls back."""
        cfg = self.cfg
        if cfg.allow_unauthenticated:
            return Principal("development", SCOPES, "disabled")
        scheme, _, token = authorization.partition(" ")
        if (
            not cfg.auth_configured
            or scheme.lower() != "bearer"
            or not token
            or len(token) > 16384
            or not token.isascii()
            or any(c.isspace() for c in token)
        ):
            raise InvalidCredential
        if _same(token, cfg.admin_api_key):
            return Principal("static:admin", frozenset({ADMIN}), "key")
        if _same(token, cfg.api_key):
            return Principal("static:client", CLIENT_SCOPES, "key")
        principal = None
        if token.startswith("guk_"):
            principal = await self.keys.authenticate(token)
        elif cfg.oidc_audience:
            principal = await self.identity.access_token(token)
        if principal is None:
            raise InvalidCredential
        return principal

    def _binding(self, session: str, identity: Principal) -> str:
        # A settings change invalidates previously established browser privileges.
        # Redis alone never receives the session secret or a reusable API credential.
        cfg = self.cfg
        source: object
        if identity.method == "oidc":
            source = (
                cfg.oidc_issuer,
                cfg.oidc_client_id,
                cfg.oidc_groups_claim,
                cfg.oidc_group_scopes,
            )
        elif identity.subject == "static:admin":
            source = cfg.admin_api_key
        elif identity.subject == "static:client":
            source = cfg.api_key
        else:
            source = identity.subject
        value = json.dumps(
            [
                source,
                identity.subject,
                identity.method,
                sorted(identity.scopes),
                cfg.tenant_mode,
                cfg.tenant_bindings.get(identity_key(identity)),
            ],
            sort_keys=True,
        )
        return hmac.digest(session.encode(), value.encode(), "sha256").hex()

    async def login(self, identity: Principal) -> tuple[str, int]:
        """Rotate the browser identifier and cap the lifetime at token expiry."""
        if identity.method not in {"key", "oidc"}:
            raise InvalidCredential
        ttl = self.cfg.auth_session_ttl
        if identity.expires_at is not None:
            ttl = min(ttl, identity.expires_at - int(time.time()))
        if ttl <= 0:
            raise InvalidCredential
        session = secrets.token_urlsafe(32)
        row = {
            "subject": identity.subject,
            "scopes": sorted(identity.scopes),
            "method": identity.method,
            "binding": self._binding(session, identity),
        }
        await self.db.set(
            self.prefix + "session:" + _digest(session), json.dumps(row), ex=ttl
        )
        return session, ttl

    async def session(self, session: str) -> Principal:
        if not self.cfg.auth_configured or not re.fullmatch(
            r"[a-zA-Z0-9_-]{43}", session
        ):
            raise InvalidCredential
        raw = await self.db.get(self.prefix + "session:" + _digest(session))
        if not raw:
            raise InvalidCredential
        row = json.loads(raw)
        principal = Principal(row["subject"], frozenset(row["scopes"]), row["method"])
        if not _same(row["binding"], self._binding(session, principal)):
            raise InvalidCredential
        if principal.method == "key" and principal.subject.startswith("key:"):
            current = await self.keys.lookup(principal.subject[4:])
            if current is None:
                raise InvalidCredential
            return current
        return principal

    async def logout(self, session: str) -> None:
        if session:
            await self.db.delete(self.prefix + "session:" + _digest(session))

    async def start_oidc(self) -> tuple[str, str]:
        """Bind state to a second, browser-only secret and keep the verifier private."""
        state = secrets.token_urlsafe(32)
        browser = secrets.token_urlsafe(32)
        nonce = secrets.token_urlsafe(32)
        verifier = secrets.token_urlsafe(64)
        url = await self.identity.authorize_url(state, nonce, verifier)
        await self.db.set(
            self.prefix + "flow:" + _digest(browser + ":" + state),
            json.dumps([nonce, verifier]),
            ex=300,
        )
        return url, browser

    async def finish_oidc(self, browser: str, state: str, code: str) -> Principal:
        if not browser or not state or not code:
            raise InvalidCredential
        raw = await self.db.getdel(
            self.prefix + "flow:" + _digest(browser + ":" + state)
        )
        if not raw:
            raise InvalidCredential
        nonce, verifier = json.loads(raw)
        user = await self.identity.exchange(code, nonce, verifier)
        if user is None:
            raise InvalidCredential
        return user
