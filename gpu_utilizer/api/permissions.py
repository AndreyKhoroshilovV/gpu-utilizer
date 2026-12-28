"""Common permissions for HTTP, gRPC and the dashboard."""

from dataclasses import dataclass
from typing import Callable, TypeVar

READ = "jobs:read"
SUBMIT = "jobs:submit"
CANCEL = "jobs:cancel"
UPLOAD = "artifacts:write"
ADMIN = "gpu:admin"
SCOPES = frozenset({READ, SUBMIT, CANCEL, UPLOAD, ADMIN})
CLIENT_SCOPES = SCOPES - {ADMIN}
PUBLIC = "public"
F = TypeVar("F", bound=Callable)


class InvalidCredential(Exception):
    """Authentication was unsuccessful. Never echo credentials to callers."""


class AuthUnavailable(Exception):
    """An authentication backend could not validate the request."""


@dataclass(frozen=True)
class Principal:
    """Identity and grants established on the server for one request."""

    subject: str
    scopes: frozenset[str]
    method: str
    expires_at: int | None = None

    def allows(self, scope: str) -> bool:
        return scope in SCOPES and (ADMIN in self.scopes or scope in self.scopes)


def requires(scope: str) -> Callable[[F], F]:
    """Mark a FastAPI endpoint for enforcement by the protected route class."""
    if scope not in SCOPES and scope != PUBLIC:
        raise ValueError(f"Unknown permission {scope}")

    def mark(endpoint: F) -> F:
        vars(endpoint)["__gpu_scope__"] = scope
        return endpoint

    return mark
