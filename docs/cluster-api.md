# Cluster administration API

[Русский](cluster-api.ru.md) · [Cluster setup](cluster.md) · [Access control](tenancy.md)

All commands require `gpu:admin`. The [Python command models](../gpu_utilizer/api/cluster.py) use the same fields over HTTP and gRPC. The server validates each request before the scheduler runs it. Use [Swagger UI](http://127.0.0.1:8000/docs) to inspect request fields, response types and allowed values for a local service.

## Read cluster state

Set `ADMIN_API_KEY` in the operator's environment. Use the address of a running service. For a remote server, use its authenticated TLS endpoint.

```python
import os

from gpu_utilizer import GPUUtilizer
from gpu_utilizer.api import cluster as c

with GPUUtilizer("grpc://127.0.0.1:50051", api_key=os.environ["ADMIN_API_KEY"]) as client:
    status = client.manage_sync(c.Status())
    print(status.capacity.servers, status.capacity.queued)
    for gpu in status.devices:
        print(gpu.agent_id, gpu.device_uuid, gpu.state, gpu.memory_free)
    usage = client.manage_sync(c.Usage(period="month", by="team"))
    for row in usage.rows:
        print(row.tenant_id, row.value, row.completed, row.rental_cost_usd)
    plan = client.manage_sync(c.Consolidate())
    print(plan.dry_run, plan.reason, plan.actions)
```

In an async function, call `await client.manage(c.Forecast(minutes=15))` inside `async with GPUUtilizer(...)`. The SDK infers the result type from the command. Missing measurements can be `None`. Use `report.model_dump(exclude_unset=True)` to retain the fields present in the response.

## Commands

HTTP accepts `POST /cluster/<operation>` with a JSON object. Empty read requests can omit the body. The gRPC method `gpu_utilizer.v1.Jobs/Cluster` takes the operation name and a UTF-8 JSON object in `ClusterRequest.payload_json`. The response is a UTF-8 JSON object in `Document.json`. Both transports accept the same administrator bearer credential. Existing `client.cluster("usage", by="team")` and `client.cluster_sync(...)` calls return dictionaries.

| Operation | Python command | Response |
| --- | --- | --- |
| `status`, `overview` | `Status()`, `Overview()` | `StatusReport`, `OverviewReport` |
| `agents`, `devices`, `capacity` | `Agents()`, `Devices()`, `Capacity()` | `AgentReport`, `DeviceReport`, `CapacityReport` |
| `decisions`, `explain` | `Decisions()`, `Explain(job_id=job_id)` | `DecisionReport`, `Explanation` |
| `policies`, `set-policy` | `Policies()`, `SetPolicy(strategy="latency")` | `PolicyReport` |
| `slo`, `forecast` | `SLO()`, `Forecast(minutes=5)` | `SLOReport`, `ForecastReport` |
| `budgets`, `set-budgets` | `Budgets()`, `SetBudgets(retention_days=90)` | `BudgetReport` |
| `usage`, `cost`, `csv` | `Usage()`, `Cost(by="model")`, `CSV(by="team")` | `UsageReport` for usage and cost, `CSVReport` for CSV |
| `events`, `reconcile` | `Events(limit=20)`, `Reconcile()` | `EventReport`, `RepairReport` |
| `providers`, `consolidate` | `Providers()`, `Consolidate()` | `Infrastructure` |
| `provider` | `Provider(resource="spare", action="start")` | `ProviderResult` |
| `drain`, `resume` | `Drain(agent_id=agent, device_uuid=uuid)`, `Resume(agent_id=agent, device_uuid=uuid)` | `DeviceResult` |

Cluster views mark device readings older than eight seconds or more than two seconds in the future as `stale`. These devices contribute zero free slots. Both the API and Prometheus exclude stale or unverified devices from active and idle GPU counts. The diagnostic HTTP `/agents` and gRPC `Agents` calls preserve the original timestamped readings.

Use the exact agent and UUID pair returned by `Devices()`. A queued device command still needs acknowledgement by the agent. Provider and consolidation requests default to `dry_run=True`. The server can enforce preview mode even when an operator requests a live change. An unsampled or expired placement has `decision=None`.

Omit unchanged policy and budget fields. Sending `slo` replaces **all** SLO rules. Sending `budgets` replaces **all** budget rules. Empty collections clear the corresponding rules. Use `c.Policy(...)` and `c.Budget(...)` for typed entries. Read the current settings first.

Usage and cost support UTC periods `hour`, `day`, `month`. The optional `at` is a Unix timestamp in seconds. Pages use an offset starting at zero and a limit of 1–1,000. The CLI also offers `gpu-util cluster overview`, `gpu-util cluster events --limit 20`, `gpu-util cost --by model --at 1798761600` and `gpu-util cluster reconcile`. Reconciliation retries pending accounting repairs.

Invalid parameters return HTTP 400 or gRPC `INVALID_ARGUMENT`. The SDK also catches malformed typed commands locally. Send JSON booleans for switches. Duplicate keys, unknown fields and requests above `MAX_REQUEST_BYTES` are rejected.
