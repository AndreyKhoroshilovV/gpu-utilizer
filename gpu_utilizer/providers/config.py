"""Strict, credential-free configuration for optional cluster control."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

Name = Annotated[str, Field(pattern=r"^[a-z0-9][a-z0-9-]{0,62}$")]
Seconds = Annotated[float, Field(ge=0)]


class ResourceConfig(BaseModel):
    """One existing VM, one dedicated StatefulSet or one static server."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    name: Name
    provider: Literal["static", "aws", "gcp", "kubernetes"] = "static"
    server_id: str = Field(min_length=1, max_length=255)
    resource_id: str = Field(default="", max_length=255)
    region: str = ""
    project: str = ""
    zone: str = ""
    namespace: Name = "default"
    context: str | None = None
    group: str = "default"
    gpu_count: int = Field(default=1, ge=1)
    capacity_rps: float | None = Field(default=None, gt=0)
    hourly_rate: float | None = Field(default=None, ge=0)
    startup_s: Seconds = 120
    min_billing_s: Seconds = 60
    reserved: bool = False
    dedicated: bool = False
    allow_start: bool = False
    allow_stop: bool = False

    @model_validator(mode="after")
    def validate_resource(self) -> ResourceConfig:
        if self.provider == "static":
            if self.allow_start or self.allow_stop:
                raise ValueError("Static servers only support logical drain/resume")
            return self
        if not self.resource_id:
            raise ValueError("Specify the existing resource_id")
        if self.provider == "aws" and not self.region:
            raise ValueError("EC2 requires region")
        if self.provider == "gcp" and not (self.project and self.zone):
            raise ValueError("Compute Engine requires project and zone")
        if self.allow_stop and not (self.dedicated and self.allow_start):
            raise ValueError("Stopping requires a dedicated, restartable resource")
        return self

    @property
    def identity(self) -> tuple:
        if self.provider == "aws":
            return self.provider, self.region, self.resource_id
        if self.provider == "gcp":
            return self.provider, self.project, self.zone, self.resource_id
        if self.provider == "kubernetes":
            return self.provider, self.context, self.namespace, self.resource_id
        return self.provider, self.server_id


class ConsolidationConfig(BaseModel):
    """Logical consolidation and physical control have separate opt-ins."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    enabled: bool = False
    dry_run: bool = True
    manage_cloud: bool = False
    interval_s: float = Field(default=15, ge=1)
    min_active: int = Field(default=1, ge=0)
    group_min: dict[str, Annotated[int, Field(ge=0)]] = Field(default_factory=dict)
    headroom: float = Field(default=0.25, ge=0, le=5)
    hysteresis: float = Field(default=0.10, ge=0, lt=1)
    max_migrations: int = Field(default=1, ge=1, le=256)
    max_operations: int = Field(default=1, ge=1, le=32)
    cooldown_s: Seconds = 60
    min_active_s: Seconds = 300
    min_idle_s: Seconds = 180
    telemetry_ttl_s: float = Field(default=15, gt=0)
    min_confidence: float = Field(default=0.65, ge=0, le=1)
    cpu_limit: float = Field(default=90, gt=0, le=100)
    retry_s: float = Field(default=15, ge=1)
    max_attempts: int = Field(default=3, ge=1, le=10)
    resources: list[ResourceConfig] = Field(default_factory=list, max_length=256)

    @model_validator(mode="after")
    def unique_resources(self) -> ConsolidationConfig:
        for field in ("name", "server_id", "identity"):
            if len({getattr(r, field) for r in self.resources}) != len(self.resources):
                raise ValueError(f"Duplicate managed resource {field}")
        return self
