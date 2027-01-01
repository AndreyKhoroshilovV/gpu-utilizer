"""Server-side resource authorization shared by HTTP, SSE and gRPC."""

from __future__ import annotations

import asyncio
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Annotated, Any, Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    field_validator,
    model_validator,
)

from ..artifacts import ArtifactStore, job_references
from ..core.objectives import LIMITS
from ..handlers import resolve_handler_name
from ..models.task import GPUTask, QueueName
from .permissions import ADMIN, READ, Principal

if TYPE_CHECKING:
    from ..config.settings import Settings
    from ..core.queue_manager import QueueManager


class Forbidden(Exception):
    """The authenticated principal cannot perform this action."""


class NotFound(Exception):
    """Indistinguishable absent and inaccessible resources."""


Name = Annotated[str, StringConstraints(min_length=1, pattern=r"\S")]
_JOB_ID = re.compile(r"job_[a-f0-9]{32}")


def identity_key(user: Principal) -> str:
    """Keep external subjects separate from key IDs and other providers."""
    return user.subject if user.method == "key" else f"{user.method}:{user.subject}"


class ObjectiveRange(BaseModel):
    """Inclusive bounds on a numeric objective requested by a client."""

    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    min: float | None = Field(default=None, ge=0)
    max: float | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def ordered(self) -> Self:
        if self.min is None and self.max is None:
            raise ValueError("An SLO range needs min or max")
        if self.min is not None and self.max is not None and self.min > self.max:
            raise ValueError("SLO min cannot exceed max")
        return self

    def accepts(self, value: float) -> bool:
        return (self.min is None or value >= self.min) and (
            self.max is None or value <= self.max
        )


class Binding(BaseModel):
    """An operator's grant for a verified identity. Never parsed from a job."""

    model_config = ConfigDict(extra="forbid", strict=True)
    tenant_id: Name = Field(max_length=128)
    user_id: Name
    team_id: Name | None = None
    project_ids: list[Name] = Field(default_factory=list)
    queues: list[QueueName] = Field(default_factory=lambda: ["default"])
    models: list[Name] = Field(default_factory=list)
    handlers: list[Name] = Field(default_factory=list)
    webhook_urls: list[Name] = Field(default_factory=list)
    service_classes: list[Name] = Field(default_factory=list)
    scheduling: list[Name] = Field(default_factory=list)
    priorities: list[Annotated[int, Field(ge=0, le=4)]] | None = None
    preemption_policies: list[Literal["never", "allow", "cooperative"]] | None = None
    slo_limits: dict[str, ObjectiveRange] | None = None

    @field_validator("slo_limits")
    @classmethod
    def known_limits(
        cls, limits: dict[str, ObjectiveRange] | None
    ) -> dict[str, ObjectiveRange] | None:
        if limits is not None and not set(limits).issubset(LIMITS):
            raise ValueError("Unknown numeric SLO field")
        return limits

    def _check_scheduling(self, task: GPUTask) -> None:
        if self.priorities is not None and int(task.priority) not in self.priorities:
            raise Forbidden("Priority is outside the configured grant")
        if (
            task.preemption_policy is not None
            and self.preemption_policies is not None
            and task.preemption_policy not in self.preemption_policies
        ):
            raise Forbidden("Preemption policy is outside the configured grant")
        if self.slo_limits is not None:
            for name in LIMITS:
                value = getattr(task, name)
                bounds = self.slo_limits.get(name)
                if value is not None and (bounds is None or not bounds.accepts(value)):
                    raise Forbidden("SLO is outside the configured grant")

    @property
    def allowed_projects(self) -> tuple[str | None, ...]:
        return tuple(self.project_ids) or (None,)

    def owns(self, row: dict) -> bool:
        return (
            row.get("tenant_id") == self.tenant_id
            and row.get("user_id") == self.user_id
            and row.get("team_id") == self.team_id
            and row.get("project_id") in self.allowed_projects
        )

    def owner(self, project_id: str | None) -> dict[str, str | None]:
        if project_id is None and len(self.project_ids) == 1:
            project_id = self.project_ids[0]
        if project_id not in self.allowed_projects:
            raise Forbidden("Project is not permitted or must be specified")
        return {
            "tenant_id": self.tenant_id,
            "team_id": self.team_id,
            "user_id": self.user_id,
            "project_id": project_id,
        }

    def bind(self, task: GPUTask) -> GPUTask:
        owner = self.owner(task.project_id)
        if any(getattr(task, k) not in (None, v) for k, v in owner.items()):
            raise Forbidden("Job owner does not match the authenticated identity")
        if any(not _JOB_ID.fullmatch(dep) for dep in task.depends_on):
            raise ValueError("Unknown job dependency")
        self._check_scheduling(task)
        if (
            task.queue not in self.queues
            or task.model not in self.models
            or resolve_handler_name(task) not in self.handlers
            or (
                task.callback_url is not None
                and task.callback_url not in self.webhook_urls
            )
            or (
                task.service_class is not None
                and task.service_class not in self.service_classes
            )
            or (task.scheduling is not None and task.scheduling not in self.scheduling)
        ):
            raise Forbidden("Task is outside the configured grant")
        return task.model_copy(update=owner)


def _check_artifacts(
    store: ArtifactStore, refs: set[str], renew: bool, strict: bool
) -> None:
    """Validate all references before admitting any part of the batch."""
    for url in refs:
        try:
            if renew:
                store.renew(url)
            else:
                store.size(url)
        except (ValueError, FileNotFoundError):
            if strict:
                raise NotFound("Artifact not found") from None


@dataclass(frozen=True)
class Access:
    """The caller's resource boundary after transport scope checks."""

    principal: Principal | None
    binding: Binding | None
    strict: bool
    store: ArtifactStore
    renew_artifacts: bool = False

    def _required(self) -> Binding:
        if self.binding is None:
            raise Forbidden("This operation requires a tenant binding")
        return self.binding

    def artifacts(self, project: str | None) -> ArtifactStore:
        if not self.strict:
            return self.store
        grant = self._required()
        if project is None and grant.project_ids:
            project = grant.project_ids[0]
        return self.store.for_owner(**grant.owner(project))

    async def prepare(
        self, jobs: list[tuple[GPUTask, Any]]
    ) -> list[tuple[GPUTask, Any]]:
        if not self.strict:
            if any(task.tenant_id is not None for task, _ in jobs):
                raise Forbidden("tenant_id requires multi_tenant mode")
            if not self.renew_artifacts:
                return jobs
            bound = jobs
        else:
            grant = self._required()
            bound = [(grant.bind(task), data) for task, data in jobs]
        refs: dict[str | None, set[str]] = {}
        for task, data in bound:
            for url in job_references(task, data):
                if self.strict or url.startswith("artifact://"):
                    refs.setdefault(task.project_id, set()).add(url)
        for project, urls in refs.items():
            await asyncio.to_thread(
                _check_artifacts,
                self.artifacts(project),
                urls,
                self.renew_artifacts,
                self.strict,
            )
        return bound

    async def check(
        self, q: QueueManager, ids: list[str], *, schedules: bool = False
    ) -> None:
        # Job IDs are server-generated and never reused. Authorize the complete
        # page before reading results or opening a subscription for any job.
        if not self.strict:
            return
        if len(ids) > 256:
            raise ValueError("At most 256 jobs per request")
        if any(not _JOB_ID.fullmatch(jid) for jid in ids):
            raise NotFound("Job not found")
        if self.binding is None and self.principal and self.principal.allows(ADMIN):
            return
        grant = self._required()
        rows = await q.ownership(ids, schedules=schedules)
        if len(rows) != len(ids) or any(
            row is None or not grant.owns(row) for row in rows
        ):
            raise NotFound("Job not found")

    def _owners(self) -> list[dict[str, str | None]]:
        if not self.strict:
            return [{}]
        binding = self._required()
        return [binding.owner(p) for p in binding.allowed_projects]

    async def recent(self, q: QueueManager, limit: int) -> list[dict]:
        if (
            not self.strict
            or self.binding is None
            and self.principal
            and self.principal.allows(ADMIN)
        ):
            return await q.get_recent_jobs(limit=limit)
        rows = []
        for owner in self._owners():
            rows.extend(await q.get_recent_jobs(limit=limit, **owner))
        rows.sort(key=lambda row: row["submitted_at"], reverse=True)
        return rows[:limit]

    async def group(self, q: QueueManager, group_id: str) -> list[dict]:
        rows = []
        for owner in self._owners():
            rows.extend(await q.get_group(group_id, **owner))
        return rows

    async def cancel_group(self, q: QueueManager, group_id: str) -> int:
        count = 0
        for owner in self._owners():
            count += await q.cancel_group(group_id, **owner)
        return count


class TenantPolicy:
    """Compile the deployment's bindings once, then apply them per request."""

    def __init__(self, cfg: Settings, store: ArtifactStore):
        self.strict = cfg.tenant_mode == "multi_tenant"
        self.diagnostics = ADMIN if self.strict else READ
        self.store = store
        self.renew_artifacts = cfg.artifact_ttl > 0
        self.bindings: dict[str, Binding] = {}
        if self.strict:
            if cfg.allow_unauthenticated:
                raise ValueError("multi_tenant requires authentication")
            for name, spec in cfg.tenant_bindings.items():
                grant = Binding.model_validate(spec)
                if not set(grant.webhook_urls) <= set(cfg.webhook_urls):
                    raise ValueError("Tenant webhook URLs must be in WEBHOOK_URLS")
                if len(set(grant.project_ids)) != len(grant.project_ids):
                    raise ValueError("Tenant project IDs must be unique")
                self.bindings[name] = grant

    def access(self, user: Principal | None) -> Access:
        grant = None
        if self.strict and user is not None:
            grant = self.bindings.get(identity_key(user))
            if grant is None and not user.allows(ADMIN):
                raise Forbidden("No tenant binding for this identity")
        return Access(user, grant, self.strict, self.store, self.renew_artifacts)

    def permits_delivery(self, row: dict, url: str) -> bool:
        """Recheck the destination in case an operator removed a grant."""
        return not self.strict or any(
            grant.owns(row) and url in grant.webhook_urls
            for grant in self.bindings.values()
        )
