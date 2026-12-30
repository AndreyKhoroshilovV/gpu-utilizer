"""Typed administration commands shared by the SDK, HTTP and gRPC."""

from __future__ import annotations

import json
from typing import Annotated, Any, ClassVar, Generic, Literal, Self, TypeVar, cast

from pydantic import BaseModel, ConfigDict, Field, model_validator

from ..core.accounting import AccountingSettings
from ..core.accounting import Budget as Budget
from ..core.objectives import Objectives
from ..core.objectives import Policy as _Policy

Mode = Literal["auto", "local", "cluster"]
Strategy = Literal[
    "balanced", "latency", "throughput", "cost", "energy", "consolidation"
]
Period = Literal["hour", "day", "month"]
Dimension = Literal[
    "cluster",
    "server",
    "agent",
    "gpu",
    "worker",
    "handler",
    "queue",
    "model",
    "version",
    "tenant",
    "user",
    "team",
    "project",
]
Identifier = Annotated[str, Field(min_length=1, max_length=512, pattern=r"\S")]


def decode_payload(raw: bytes) -> dict:
    """Reject ambiguous JSON control documents before either transport dispatches."""

    def unique(pairs: list[tuple[str, object]]) -> dict:
        result = dict(pairs)
        if len(result) != len(pairs):
            raise ValueError("Duplicate command field")
        return result

    try:
        data = json.loads((raw or b"{}").decode("utf-8"), object_pairs_hook=unique)
    except (ValueError, RecursionError):
        raise ValueError("Expected UTF-8 JSON with unique object keys") from None
    if not isinstance(data, dict):
        raise ValueError("Expected a JSON object")
    return data


class Policy(_Policy):
    model_config = ConfigDict(strict=True)


class Report(BaseModel):
    """Keep additional diagnostics and provider-specific fields intact."""

    model_config = ConfigDict(extra="allow", allow_inf_nan=False)


class CapacityReport(Report):
    servers: int
    active_gpus: int
    idle_gpus: int
    free_slots: int
    queued: int
    throughput: float | None
    capacity_rps: float | None
    memory_total: int | None
    memory_free: int | None
    hourly_rate: float | None


class Device(Report):
    agent_id: str
    device_uuid: str
    server_id: str
    gpu_id: int
    state: str
    telemetry_ok: bool
    free_slots: int
    updated_at: float
    name: str | None = None
    memory_total: int | None = None
    memory_free: int | None = None
    throughput: float | None = None
    capacity_rps: float | None = None
    hourly_rate: float | None = None
    utilization: float | None = None
    queues: list[str] | None = None


class Agent(Report):
    agent_id: str
    server_id: str | None = None
    hostname: str | None = None
    inventory: list[Device] = Field(default_factory=list)


class StatusReport(Report):
    agents: int
    devices: list[Device]
    capacity: CapacityReport
    timestamp: float


class AgentReport(Report):
    agents: list[Agent]


class DeviceReport(Report):
    devices: list[Device]


class Candidate(Report):
    agent_id: str
    device_uuid: str
    gpu_id: int
    width: int
    predicted_ms: float | None
    cost: float | None
    confidence: float
    warm: bool
    components: dict[str, float | bool | None]


class Exclusion(Report):
    agent_id: str
    device_uuid: str
    reason: str


class Decision(Report):
    agent_id: str
    device_uuid: str | None
    gpu_id: int
    timestamp: float
    strategy: str
    reason: str
    considered: int
    batch_limit: int
    estimated_ms: float | None
    candidates: list[Candidate]
    alternatives: list[Exclusion]
    rejected: dict[str, int]


class DecisionReport(Report):
    decisions: list[Decision]


class Explanation(Report):
    job_id: str
    sampled: bool
    decision: Decision | None


class PolicyReport(Report):
    mode: Mode
    strategy: Strategy
    slo: dict[str, Policy]


class Window(Report):
    scope: str
    samples: int
    targets: Policy
    p50_ms: float | None
    p95_ms: float | None
    p99_ms: float | None
    compliance: float
    throughput: float
    error_rate: float
    error_budget: float | None
    violations: int
    breached: bool | None


class AgentSLO(Report):
    agent_id: str
    windows: list[Window] = Field(default_factory=list)
    violations: int | None = None
    predicted: int | None = None


class SLOReport(Report):
    policies: dict[str, Policy]
    slo: list[AgentSLO]


class Horizon(Report):
    seconds: int
    jobs: float
    scheduled: int
    rps: float
    actual_mae: float | None = None
    actual_wape: float | None = None


class AgentForecast(Report):
    agent_id: str
    enabled: bool | None = None
    confidence: float | None = None
    periodic_reserved_rps: float | None = Field(
        default=None,
        description="Estimated jobs per second held for compatible periodic work.",
    )
    observed_history: list[int | None] = Field(default_factory=list)
    schedule_truncated: bool | None = None
    horizons: list[Horizon] = Field(default_factory=list)


class ForecastReport(Report):
    forecast: list[AgentForecast]


class Consumption(Report):
    jobs: int | None = None
    completed: int | None = None
    gpu_seconds: float | None = None
    allocation_seconds: float | None = None
    rental_cost_usd: float | None = None
    allocated_cost_usd: float | None = None
    unallocated_cost_usd: float | None = None
    unpriced_seconds: float | None = None
    estimated_energy_joules: float | None = None


class UsageRow(Consumption):
    value: str
    tenant_id: str | None = None


class UsageReport(Report):
    by: Dimension
    period: Period
    start: int
    total: int
    offset: int
    totals: Consumption
    rows: list[UsageRow]


class Balance(Report):
    queued: int | None = None
    running: int | None = None
    reserved_mb: int | None = None
    reserved_cost: float | None = None
    active_gpus: int | None = None


class BudgetReport(AccountingSettings):
    model_config = ConfigDict(extra="allow")
    balances: dict[str, Balance]
    balance_keys: list[str] = Field(default_factory=list)
    pending_repairs: int
    alerts: list[dict]


class Event(Report):
    timestamp: float
    job_id: str
    attempt_id: str | None = None
    dispatch_id: str | None = None
    labels: dict
    values: Consumption


class EventReport(Report):
    events: list[Event]


class CSVReport(Report):
    csv: str


class RepairReport(Report):
    repaired: int


class ProviderInfo(Report):
    name: str
    capabilities: list[str]


class Resource(Report):
    name: str
    provider: str
    server_id: str
    gpu_count: int
    state: str
    ready: bool | None
    hourly_rate: float | None


class Action(Report):
    action: str
    resource: str | None = None
    agent_id: str | None = None
    device_uuid: str | None = None
    reason: str | None = None
    estimated_load_ms: float | None = None
    estimated_load_usd: float | None = None


class Infrastructure(Report):
    enabled: bool
    dry_run: bool
    leader: bool
    reason: str
    active_gpus: int | None
    idle_gpus: int | None
    desired_gpus: int | None
    providers: list[ProviderInfo]
    resources: list[Resource]
    actions: list[Action]
    counters: dict[str, int]


class ProviderResult(Report):
    resource: str
    action: Literal["start", "stop"]
    dry_run: bool
    result: Literal["planned", "requested"]


class DeviceResult(Report):
    id: str
    agent_id: str
    device_uuid: str
    action: Literal["drain", "resume"]
    at: float
    status: Literal["queued", "busy"]


class OverviewReport(Report):
    replicas: list[dict[str, Any]] = Field(default_factory=list)
    agents: list[Agent]
    devices: list[Device]
    capacity: CapacityReport
    decisions: list[Decision]
    policies: PolicyReport
    slo: list[AgentSLO]
    forecast: list[AgentForecast]
    usage: UsageReport
    budgets: BudgetReport
    providers: Infrastructure


Reply = TypeVar("Reply", bound=BaseModel)


class Command(BaseModel, Generic[Reply]):
    """One typed operation on the existing Cluster JSON transport."""

    model_config = ConfigDict(
        extra="forbid", strict=True, allow_inf_nan=False, frozen=True
    )
    operation: ClassVar[str]
    response: ClassVar[type[BaseModel]]

    def payload(self) -> dict:
        return self.model_dump(mode="json", exclude_unset=True)

    def parse(self, data: dict) -> Reply:
        return cast(Reply, self.response.model_validate(data))


class Status(Command[StatusReport]):
    operation = "status"
    response = StatusReport


class Overview(Command[OverviewReport]):
    operation = "overview"
    response = OverviewReport


class Agents(Command[AgentReport]):
    operation = "agents"
    response = AgentReport


class Devices(Command[DeviceReport]):
    operation = "devices"
    response = DeviceReport


class Capacity(Command[CapacityReport]):
    operation = "capacity"
    response = CapacityReport


class Decisions(Command[DecisionReport]):
    operation = "decisions"
    response = DecisionReport


class Explain(Command[Explanation]):
    operation = "explain"
    response = Explanation
    job_id: str = Field(pattern=r"^job_[a-f0-9]{32}$")


class Policies(Command[PolicyReport]):
    operation = "policies"
    response = PolicyReport


class _Patch(Command[Reply], Generic[Reply]):
    @model_validator(mode="after")
    def check_fields(self) -> Self:
        if not self.model_fields_set or any(
            getattr(self, k) is None for k in self.model_fields_set
        ):
            raise ValueError("Provide at least one setting and omit unchanged fields")
        return self


class SetPolicy(_Patch[PolicyReport]):
    """Update named settings. An explicit slo object replaces the full ruleset."""

    operation = "set-policy"
    response = PolicyReport
    mode: Mode | None = None
    strategy: Strategy | None = None
    slo: dict[str, Policy] | None = None

    @model_validator(mode="after")
    def check_rules(self) -> Self:
        if self.slo is not None:
            Objectives(self.payload()["slo"])
        return self


class SLO(Command[SLOReport]):
    operation = "slo"
    response = SLOReport


class Budgets(Command[BudgetReport]):
    operation = "budgets"
    response = BudgetReport


class SetBudgets(_Patch[BudgetReport]):
    """Omit unchanged fields. An explicit budgets list replaces all rules."""

    operation = "set-budgets"
    response = BudgetReport
    enabled: bool | None = None
    retention_days: int | None = Field(default=None, ge=1, le=3650)
    cost_allocation: (
        Literal[
            "equal",
            "proportional_to_items",
            "proportional_to_estimated_compute",
            "proportional_to_measured_resources",
        ]
        | None
    ) = None
    budgets: list[Budget] | None = Field(default=None, max_length=10000)

    @model_validator(mode="after")
    def check_rules(self) -> Self:
        if self.enabled is False and self.budgets:
            raise ValueError("Remove budgets before disabling accounting")
        AccountingSettings.model_validate(self.payload())
        return self


class _Page(Command[Reply], Generic[Reply]):
    offset: int = Field(default=0, ge=0)
    limit: int = Field(default=100, ge=1, le=1000)
    at: float | None = Field(default=None, ge=0, le=253402300799)


class _Usage(_Page[Reply], Generic[Reply]):
    period: Period = "month"
    by: Dimension = "cluster"
    tenant_id: str | None = None
    team_id: str | None = None
    user_id: str | None = None
    project_id: str | None = None


class Usage(_Usage[UsageReport]):
    operation = "usage"
    response = UsageReport


class Cost(_Usage[UsageReport]):
    operation = "cost"
    response = UsageReport


class CSV(_Usage[CSVReport]):
    operation = "csv"
    response = CSVReport


class Events(_Page[EventReport]):
    operation = "events"
    response = EventReport


class Reconcile(Command[RepairReport]):
    operation = "reconcile"
    response = RepairReport


class Forecast(Command[ForecastReport]):
    operation = "forecast"
    response = ForecastReport
    minutes: float | None = Field(
        default=None, json_schema_extra={"enum": [0.5, 1, 5, 15, None]}
    )

    @model_validator(mode="after")
    def check_horizon(self) -> Self:
        if self.minutes not in (None, 0.5, 1, 5, 15):
            raise ValueError("Expected 0.5, 1, 5 or 15 minutes")
        return self


class Providers(Command[Infrastructure]):
    operation = "providers"
    response = Infrastructure


class Provider(Command[ProviderResult]):
    """Preview a lifecycle action for one allowlisted resource by default."""

    operation = "provider"
    response = ProviderResult
    resource: Identifier
    action: Literal["start", "stop"]
    dry_run: bool = True


class Consolidate(Command[Infrastructure]):
    """Preview consolidation by default. Applying also requires server permission."""

    operation = "consolidate"
    response = Infrastructure
    dry_run: bool = True


class Drain(Command[DeviceResult]):
    operation = "drain"
    response = DeviceResult
    agent_id: Identifier
    device_uuid: Identifier


class Resume(Command[DeviceResult]):
    operation = "resume"
    response = DeviceResult
    agent_id: Identifier
    device_uuid: Identifier


COMMANDS = {
    cmd.operation: cmd
    for cmd in (
        Status,
        Overview,
        Agents,
        Devices,
        Capacity,
        Decisions,
        Explain,
        Policies,
        SetPolicy,
        SLO,
        Budgets,
        SetBudgets,
        Usage,
        Cost,
        CSV,
        Events,
        Reconcile,
        Forecast,
        Providers,
        Provider,
        Consolidate,
        Drain,
        Resume,
    )
}
