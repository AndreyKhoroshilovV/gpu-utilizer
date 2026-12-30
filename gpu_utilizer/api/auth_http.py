"""HTTP permission checks, browser sessions, SSO and admin key management."""

from __future__ import annotations

from collections.abc import Callable, Coroutine
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.openapi.docs import get_redoc_html, get_swagger_ui_html
from fastapi.responses import FileResponse, RedirectResponse, Response
from fastapi.routing import APIRoute

from .access_keys import AccessKeyLimit, KeyRequest
from .auth import AccessControl
from .cluster import decode_payload
from .permissions import (
    ADMIN,
    CANCEL,
    PUBLIC,
    READ,
    SUBMIT,
    AuthUnavailable,
    InvalidCredential,
    Principal,
    requires,
)
from .tenancy import Forbidden, NotFound

_WEB = Path(__file__).resolve().parents[1] / "web" / "templates"


def _secure(request: Request) -> bool:
    """Only direct loopback development may use plain HTTP cookies by default."""
    override = request.app.state.server.settings.auth_cookie_secure
    if override is not None:
        return bool(override)
    return request.url.scheme == "https" or request.url.hostname not in {
        "127.0.0.1",
        "localhost",
        "::1",
    }


def _cookie(request: Request, name: str) -> str:
    return ("__Host-" if _secure(request) else "") + "gpu_" + name


def _check_browser(request: Request) -> None:
    # Browsers cannot set this header from a form or a simple cross-origin fetch.
    # It is deliberately absent from the CORS allowlist.
    if request.headers.get("x-gpu-csrf") != "1" or request.headers.get(
        "sec-fetch-site"
    ) not in {None, "same-origin", "none"}:
        raise HTTPException(403, "Same-origin request required")


async def _authenticate(request: Request, auth: AccessControl) -> Principal:
    if auth.cfg.allow_unauthenticated:
        return await auth.bearer("")
    bearer = request.headers.getlist("authorization")
    if bearer:
        if len(bearer) != 1:
            raise InvalidCredential
        return await auth.bearer(bearer[0])
    if request.method not in {"GET", "HEAD", "OPTIONS"} and (
        request.cookies.get(_cookie(request, "session"))
        or "teleport-jwt-assertion" in request.headers
    ):
        _check_browser(request)
    assertions = request.headers.getlist("teleport-jwt-assertion")
    if assertions:
        if len(assertions) != 1:
            raise InvalidCredential
        principal = await auth.identity.teleport(assertions[0])
        if principal is None:
            raise InvalidCredential
        return principal
    return await auth.session(request.cookies.get(_cookie(request, "session"), ""))


class ProtectedRoute(APIRoute):
    """Enforce the endpoint's grant before reading or validating a request body."""

    def get_route_handler(self) -> Callable[[Request], Coroutine[Any, Any, Response]]:
        handler = super().get_route_handler()
        scope = getattr(self.endpoint, "__gpu_scope__", ADMIN)

        async def route(request: Request) -> Response:
            service = request.app.state.server
            try:
                if scope != PUBLIC:
                    user = await _authenticate(request, service.auth)
                    if not user.allows(scope):
                        raise HTTPException(403, f"Missing permission: {scope}")
                    request.state.principal = user
                    request.state.can_admin = user.allows(ADMIN)
                    request.state.access = service.tenancy.access(user)
                if request.method == "POST" and (
                    self.path in {"/jobs", "/jobs/batch", "/results"}
                    or self.path.startswith("/cluster/")
                ):
                    if (
                        not service.is_running
                        or not service.scheduler
                        or not service.scheduler.is_running
                        or service.scheduler.lost_ownership.is_set()
                    ):
                        raise HTTPException(503, "Service unavailable")
                    body = bytearray()
                    async for chunk in request.stream():
                        if len(body) + len(chunk) > service.settings.max_request_bytes:
                            raise HTTPException(413, "Request too large")
                        body.extend(chunk)
                    request._body = bytes(body)
                    if self.path.startswith("/cluster/"):
                        try:
                            request._json = decode_payload(request._body)
                        except ValueError as exc:
                            raise HTTPException(400, str(exc)) from None
                response = await handler(request)
            except RequestValidationError as exc:
                if not self.path.startswith("/cluster/"):
                    raise
                # Preserve the cluster API's 400 contract without echoing input.
                issue = exc.errors()[0]
                field = ".".join(map(str, issue["loc"]))
                raise HTTPException(400, f"{field}: {issue['msg']}") from None
            except InvalidCredential:
                if self.path == "/":
                    return RedirectResponse(
                        "/login", status_code=303, headers={"Cache-Control": "no-store"}
                    )
                raise HTTPException(
                    401, "Unauthorized", headers={"WWW-Authenticate": "Bearer"}
                ) from None
            except AuthUnavailable:
                raise HTTPException(503, "Authentication unavailable") from None
            except Forbidden as exc:
                raise HTTPException(403, str(exc)) from None
            except NotFound as exc:
                raise HTTPException(404, str(exc)) from None
            response.headers["Cache-Control"] = "no-store"
            response.headers["Referrer-Policy"] = "no-referrer"
            response.headers["X-Content-Type-Options"] = "nosniff"
            if self.path in {"/", "/login"}:
                response.headers["Content-Security-Policy"] = (
                    "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
                    "img-src 'self' data:; object-src 'none'; frame-ancestors 'none'; "
                    "base-uri 'none'; form-action 'self'"
                )
            return response

        return route


async def _login(
    auth: AccessControl, request: Request, response: Response, user: Principal
) -> None:
    if not user.allows(READ):
        raise HTTPException(403, "Dashboard access requires jobs:read")
    auth.service.tenancy.access(user)
    name = _cookie(request, "session")
    await auth.logout(request.cookies.get(name, ""))
    token, ttl = await auth.login(user)
    response.set_cookie(
        name, token, max_age=ttl, httponly=True, secure=_secure(request), samesite="lax"
    )


def register_auth(api: FastAPI, auth: AccessControl) -> None:
    """Register browser routes and expose only explicit public entry points."""
    cfg = auth.cfg

    @api.get("/login", include_in_schema=False)
    @requires(PUBLIC)
    async def login_page() -> FileResponse:
        return FileResponse(_WEB / "login.html")

    @api.get("/auth/config", include_in_schema=False)
    @requires(PUBLIC)
    async def auth_config() -> dict:
        return {
            "oidc": bool(cfg.oidc_client_id),
            "teleport": bool(cfg.teleport_issuer),
            "configured": cfg.auth_configured or cfg.allow_unauthenticated,
        }

    @api.get("/auth/me")
    @requires(READ)
    async def whoami(request: Request) -> dict:
        user: Principal = request.state.principal
        access = request.state.access
        bound = access.binding is not None
        return {
            "subject": user.subject,
            "method": user.method,
            "scopes": sorted(user.scopes),
            "can_admin": user.allows(ADMIN),
            "can_submit": user.allows(SUBMIT) and (not access.strict or bound),
            "can_cancel": user.allows(CANCEL),
            "can_manage_keys": user.allows(ADMIN) and not cfg.allow_unauthenticated,
            "can_view_cluster": user.allows(ADMIN) and not cfg.allow_unauthenticated,
            "can_use_groups": not access.strict or bound,
            "tenant_mode": cfg.tenant_mode,
            "project_ids": access.binding.project_ids if bound else [],
        }

    @api.post("/auth/session", include_in_schema=False)
    @requires(READ)
    async def login(request: Request, response: Response) -> dict:
        _check_browser(request)
        if (
            "authorization" not in request.headers
            or request.state.principal.method != "key"
        ):
            raise InvalidCredential
        await _login(auth, request, response, request.state.principal)
        return {"authenticated": True}

    @api.post("/auth/logout", status_code=204, include_in_schema=False)
    @requires(PUBLIC)
    async def logout(request: Request) -> Response:
        _check_browser(request)
        name = _cookie(request, "session")
        await auth.logout(request.cookies.get(name, ""))
        response = Response(status_code=204)
        for cookie in (name, _cookie(request, "flow")):
            response.delete_cookie(cookie, secure=_secure(request), httponly=True)
        return response

    @api.get("/auth/oidc/login", include_in_schema=False)
    @requires(PUBLIC)
    async def oidc_login(request: Request) -> Response:
        if not cfg.oidc_client_id:
            raise HTTPException(404, "SSO is not configured")
        target, browser = await auth.start_oidc()
        response = RedirectResponse(target, status_code=303)
        response.set_cookie(
            _cookie(request, "flow"),
            browser,
            max_age=300,
            httponly=True,
            secure=_secure(request),
            samesite="lax",
        )
        return response

    @api.get("/auth/oidc/callback", include_in_schema=False)
    @requires(PUBLIC)
    async def callback(request: Request) -> Response:
        if not cfg.oidc_client_id:
            raise HTTPException(404, "SSO is not configured")
        query = request.query_params
        if (
            "error" in query
            or any(len(query.getlist(k)) != 1 for k in ("code", "state"))
            or query.get("iss", cfg.oidc_issuer) != cfg.oidc_issuer
        ):
            raise InvalidCredential
        name = _cookie(request, "flow")
        user = await auth.finish_oidc(
            request.cookies.get(name, ""), query["state"], query["code"]
        )
        response = RedirectResponse("/", status_code=303)
        response.delete_cookie(name, secure=_secure(request), httponly=True)
        await _login(auth, request, response, user)
        return response

    def key_management() -> None:
        if cfg.allow_unauthenticated:
            raise HTTPException(403, "Key management requires authentication")

    @api.post("/admin/keys", status_code=201)
    @requires(ADMIN)
    async def issue_key(spec: KeyRequest, request: Request) -> dict:
        key_management()
        try:
            return await auth.keys.issue(spec, request.state.principal.subject)
        except AccessKeyLimit:
            raise HTTPException(409, "Too many active keys") from None

    @api.get("/admin/keys")
    @requires(ADMIN)
    async def list_keys() -> dict:
        key_management()
        return {"keys": await auth.keys.list_keys()}

    @api.delete("/admin/keys/{key_id}", status_code=204)
    @requires(ADMIN)
    async def revoke_key(key_id: str) -> Response:
        key_management()
        if not await auth.keys.revoke(key_id):
            raise HTTPException(404, "Key not found")
        return Response(status_code=204)

    @api.get("/openapi.json", include_in_schema=False)
    @requires(READ)
    async def openapi() -> dict:
        schema = api.openapi()
        schema.setdefault("components", {}).setdefault("securitySchemes", {})[
            "Bearer"
        ] = {
            "type": "http",
            "scheme": "bearer",
            "description": "GPU Utilizer API key or OAuth access token",
        }
        schema["security"] = [{"Bearer": []}]
        schema["paths"]["/health"]["get"]["security"] = []
        return schema

    @api.get("/docs", include_in_schema=False)
    @requires(READ)
    async def docs() -> Response:
        return get_swagger_ui_html(
            openapi_url="/openapi.json", title="GPU Utilizer API"
        )

    @api.get("/redoc", include_in_schema=False)
    @requires(READ)
    async def redoc() -> Response:
        return get_redoc_html(openapi_url="/openapi.json", title="GPU Utilizer API")
