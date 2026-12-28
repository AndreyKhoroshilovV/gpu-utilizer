"""Shared settings for the web process and independent GPU agents."""

from functools import lru_cache
from typing import Annotated, Literal
from urllib.parse import urlsplit

from pydantic import Field, PositiveInt, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from ..api.permissions import SCOPES
from ..utils.devices import mig_selector


def validate_auth_url(url: str) -> None:
    """Require TLS outside loopback and reject ambiguous endpoint URLs."""
    target = urlsplit(url)
    local = target.hostname in {"localhost", "127.0.0.1", "::1"}
    if (
        not target.hostname
        or target.username is not None
        or target.fragment
        or target.port == 0
        or "\\" in url
        or any(c.isspace() or ord(c) < 32 for c in url)
        or not (target.scheme == "https" or (target.scheme == "http" and local))
    ):
        raise ValueError("Authentication endpoints require HTTPS outside loopback")


class Settings(BaseSettings):
    """Case-insensitive environment variables, e.g. GPU_IDS='[0,1]'."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        hide_input_in_errors=True,
    )

    redis_url: str = Field(default="redis://localhost:6379", repr=False)
    namespace: str = Field(default="gpu_utilizer:v2", min_length=1)
    redis_max_connections: PositiveInt = 20
    max_queue_size: PositiveInt = 10000
    max_scheduled_size: PositiveInt = 10000
    max_request_bytes: PositiveInt = 16 * 1024 * 1024
    max_result_bytes: PositiveInt = 8 * 1024 * 1024
    webhook_urls: list[str] = Field(default_factory=list)
    webhook_secret: str | None = Field(default=None, repr=False)
    dead_letter_queue_size: PositiveInt = 1000
    result_ttl: PositiveInt = 86400
    lease_ttl: float = Field(default=30.0, gt=0)
    reap_interval: float = Field(default=10.0, gt=0)
    retry_backoff: float = Field(default=1.0, ge=0)
    user_limit: PositiveInt | None = None
    team_limit: PositiveInt | None = None
    project_limit: PositiveInt | None = None
    handler_limits: dict[str, PositiveInt] = Field(default_factory=dict)

    gpu_ids: list[int] = Field(default_factory=lambda: [0])
    mig_uuid: str | None = None
    gpu_hourly_rates: dict[
        Annotated[int, Field(ge=0)], Annotated[float, Field(ge=0, allow_inf_nan=False)]
    ] = Field(default_factory=dict)
    max_workers: PositiveInt = 4
    min_workers: int = Field(default=0, ge=0)
    auto_scaling: bool = True
    scale_up_threshold: PositiveInt = 2
    scale_down_threshold: PositiveInt = 5
    agent_id: str | None = None
    api_only: bool = False
    shutdown_grace: float = Field(default=30.0, ge=0)
    handler_modules: list[str] = Field(default_factory=list)
    vram_reserve_mb: int = Field(default=256, ge=0)
    model_cache_mb: int = Field(default=0, ge=0)
    model_cpu_cache_mb: int = Field(default=0, ge=0)
    mps_mode: Literal["inherit", "auto", "required"] = "inherit"
    mps_pipe_directory: str | None = Field(default=None, min_length=1)
    mps_active_thread_percentage: int | None = Field(default=None, ge=1, le=100)
    model_warmup: dict[str, str] = Field(default_factory=dict)
    scheduling_policy: Literal["priority", "sjf", "fair_share"] = "priority"
    queues: list[str] | None = None
    strict_telemetry: bool = False
    persist_profiles: bool = True
    adaptive_scheduling: bool = True
    predictive_warmup: bool = True
    enable_preemption: bool = True
    zombie_timeout: PositiveInt = 300

    artifact_root: str = ".gpu-artifacts"
    worker_cpu_threads: PositiveInt | None = None
    shared_memory_threshold_bytes: int = Field(default=1024 * 1024, ge=0)
    artifact_ttl: int = Field(default=0, ge=0)
    max_artifact_mb: PositiveInt = 512
    host: str = "127.0.0.1"
    port: int = Field(default=8000, gt=0, le=65535)
    grpc_enabled: bool = True
    grpc_host: str = "127.0.0.1"
    grpc_port: int = Field(default=50051, ge=0, le=65535)
    grpc_cert_file: str | None = None
    grpc_key_file: str | None = None
    workers: PositiveInt = 1
    log_level: str = "INFO"
    log_format: str = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    allow_unauthenticated: bool = False
    auth_session_ttl: int = Field(default=28800, ge=60, le=86400)
    auth_cookie_secure: bool | None = None
    oidc_issuer: str | None = None
    oidc_audience: str | None = None
    oidc_jwks_url: str | None = None
    oidc_client_id: str | None = None
    oidc_client_secret: str | None = Field(default=None, repr=False)
    oidc_redirect_uri: str | None = None
    oidc_scopes: str = "openid profile"
    oidc_groups_claim: str = "groups"
    oidc_group_scopes: dict[str, list[str]] = Field(default_factory=dict)
    teleport_issuer: str | None = None
    teleport_audience: str | None = None
    teleport_jwks_url: str | None = None
    teleport_role_scopes: dict[str, list[str]] = Field(default_factory=dict)
    api_key: str | None = Field(default=None, repr=False)
    admin_api_key: str | None = Field(default=None, repr=False)
    cors_origins: list[str] = Field(default_factory=list)
    enable_metrics: bool = True
    debug: bool = False
    reload: bool = False

    @model_validator(mode="after")
    def validate_auth(self) -> "Settings":
        """Fail on partial provider configuration or conflicting access policies."""
        for credential in (self.api_key, self.admin_api_key):
            if credential and (
                not credential.isascii()
                or not credential.isprintable()
                or any(c.isspace() for c in credential)
            ):
                raise ValueError("API keys must be printable ASCII without whitespace")
        for endpoint in (
            self.oidc_issuer,
            self.oidc_jwks_url,
            self.oidc_redirect_uri,
            self.teleport_jwks_url,
        ):
            if endpoint:
                validate_auth_url(endpoint)
        if self.oidc_issuer and urlsplit(self.oidc_issuer).query:
            raise ValueError("OIDC_ISSUER must not contain a query")
        if self.oidc_client_id:
            if not self.oidc_redirect_uri or "openid" not in self.oidc_scopes.split():
                raise ValueError(
                    "Dashboard SSO needs OIDC_REDIRECT_URI and openid scope"
                )
            callback = urlsplit(self.oidc_redirect_uri)
            if not callback.path.endswith("/auth/oidc/callback") or callback.query:
                raise ValueError("OIDC_REDIRECT_URI must end with /auth/oidc/callback")
            if self.oidc_audience == self.oidc_client_id:
                raise ValueError("OIDC_AUDIENCE must differ from OIDC_CLIENT_ID")
        elif (
            self.oidc_redirect_uri or self.oidc_client_secret or self.oidc_group_scopes
        ):
            raise ValueError("Set OIDC_CLIENT_ID for dashboard SSO")
        if self.oidc_issuer:
            if not self.oidc_client_id and not self.oidc_audience:
                raise ValueError("Set OIDC_CLIENT_ID or OIDC_AUDIENCE")
        elif self.oidc_client_id or self.oidc_audience or self.oidc_jwks_url:
            raise ValueError("Set OIDC_ISSUER")
        teleport = (
            self.teleport_issuer,
            self.teleport_audience,
            self.teleport_jwks_url,
        )
        if (any(teleport) or self.teleport_role_scopes) and not all(teleport):
            raise ValueError("Teleport needs an issuer, audience and JWKS URL")
        for mapping in (self.oidc_group_scopes, self.teleport_role_scopes):
            if any(
                not name.strip() or not set(scopes) <= SCOPES
                for name, scopes in mapping.items()
            ):
                raise ValueError("Invalid group, role or access scope")
        if self.allow_unauthenticated and self.auth_configured:
            raise ValueError(
                "Remove credentials and SSO before enabling ALLOW_UNAUTHENTICATED"
            )
        return self

    @property
    def auth_configured(self) -> bool:
        """Whether the deployment has at least one trusted identity source."""
        return bool(
            self.api_key
            or self.admin_api_key
            or self.oidc_issuer
            or self.teleport_issuer
        )

    @field_validator("queues")
    @classmethod
    def validate_queues(cls, queues: list[str] | None) -> list[str] | None:
        """Reject empty allowlists and blank queue names."""
        if queues is not None and (not queues or any(not v.strip() for v in queues)):
            raise ValueError("QUEUES must contain at least one non-empty queue name")
        return queues

    @model_validator(mode="after")
    def validate_pool(self) -> "Settings":
        """Validate resource limits, access keys and device selection together."""
        for endpoint in self.webhook_urls:
            target = urlsplit(endpoint)
            if (
                target.scheme not in {"https", "http"}
                or not target.hostname
                or target.username is not None
                or target.fragment
            ):
                raise ValueError(
                    "WEBHOOK_URLS requires complete HTTP(S) URLs without credentials or fragments"
                )
        if self.admin_api_key and self.admin_api_key == self.api_key:
            raise ValueError("ADMIN_API_KEY and API_KEY must differ")
        if self.mig_uuid is not None:
            self.mig_uuid = mig_selector(self.mig_uuid, self.gpu_ids)
        if bool(self.grpc_cert_file) != bool(self.grpc_key_file):
            raise ValueError("Set both GRPC_CERT_FILE and GRPC_KEY_FILE")
        if not self.api_only and not self.gpu_ids:
            raise ValueError("An execution agent needs at least one GPU ID")
        if len(set(self.gpu_ids)) != len(self.gpu_ids) or any(
            g < 0 for g in self.gpu_ids
        ):
            raise ValueError(
                "GPU_IDS must contain distinct non-negative device indices"
            )
        if self.mps_mode == "inherit" and (
            self.mps_pipe_directory is not None
            or self.mps_active_thread_percentage is not None
        ):
            raise ValueError("MPS overrides require MPS_MODE=auto or required")
        if self.min_workers > self.max_workers:
            raise ValueError("MIN_WORKERS cannot exceed MAX_WORKERS")
        if not self.api_only and len(self.gpu_ids) > self.max_workers:
            raise ValueError("Set MAX_WORKERS to at least the number of GPU_IDS")
        return self

    def queue_options(self) -> dict:
        """Extract the Redis and retention settings consumed by the queue."""
        return self.model_dump(
            include={
                "redis_url",
                "namespace",
                "max_queue_size",
                "max_scheduled_size",
                "max_request_bytes",
                "max_result_bytes",
                "webhook_urls",
                "dead_letter_queue_size",
                "result_ttl",
                "lease_ttl",
                "reap_interval",
                "retry_backoff",
                "user_limit",
                "team_limit",
                "project_limit",
                "handler_limits",
            }
        )

    def worker_options(self) -> dict:
        """Pass the same child settings to embedded and standalone agents."""
        return self.model_dump(
            include={
                "artifact_root",
                "model_cache_mb",
                "model_cpu_cache_mb",
                "mps_mode",
                "mps_pipe_directory",
                "mps_active_thread_percentage",
                "model_warmup",
                "shared_memory_threshold_bytes",
                "worker_cpu_threads",
            }
        )

    def scheduler_options(self) -> dict:
        """Select settings that apply to execution and admission."""
        return self.model_dump(
            include={
                "gpu_hourly_rates",
                "mig_uuid",
                "queues",
                "strict_telemetry",
                "persist_profiles",
                "adaptive_scheduling",
                "predictive_warmup",
            }
        )


@lru_cache
def get_settings() -> Settings:
    """Load the process configuration once."""
    return Settings()
