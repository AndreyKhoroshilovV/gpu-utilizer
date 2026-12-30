# Distributed placement and service objectives

[Русский](cluster.ru.md) · [Architecture](../gpu_utilizer_architecture.md) · [Deployment](operations.md) · [Scale measurements](scale.md)

The Redis scheduler can place jobs across GPU servers. The local Python queue needs none of these settings.

## Deployment

Keep one durable Redis primary with Lua, persistence and enough memory for retained jobs, events and counters. Protect Redis and shared artifacts from clients. Install the same handler code and dependencies wherever an agent advertises a handler. Set `REDIS_URL`, `NAMESPACE` and `ARTIFACT_ROOT` consistently. The path must point to the same files on every host that handles binary inputs. Use synchronized clocks. Queue age starts at Redis enqueue time. Agents compare report timestamps to host time.

For a single RTX 3070 use `GPU_IDS=[0]`, `MAX_WORKERS=1` and `PLACEMENT_MODE=auto`. Set `ADMIN_API_KEY` through the service environment. Run `gpu-util serve`. For two GPUs in one process set `GPU_IDS=[0,1]` and `MAX_WORKERS=2` or higher. To split across servers run `gpu-util serve --api-only` on the API host and `gpu-util agent` on each GPU host. Set the following variables per host. The models and prices below illustrate configuration only.

| Host and device | AGENT_ID | SERVER_ID | GPU_IDS | GPU_HOURLY_RATES |
| --- | --- | --- | --- | --- |
| H100 80 GB | h100-a | rack-01 | `[0]` | `{"0":4.29}` |
| A100 40 GB | a100-a | rack-02 | `[0]` | `{"0":1.99}` |
| Two RTX 4090 | rtx-a | rack-03 | `[0,1]` | `{"0":0.69,"1":0.69}` |
| Owned RTX 3070 | office | tower | `[0]` | `{}` |

Use one stable `SERVER_ID` per physical host even when several containers run on it. Use a unique `AGENT_ID` per process. MIG requires explicit `MIG_UUID`, one process per slice and rates appropriate to the slice. Restrict workloads with `QUEUES=["vision","default"]`, `MODEL_VERSIONS={"encoder":["v2"]}` and `DEVICE_TENANTS={"0":["studio"]}`. An absent model entry allows any version. Device groups such as `DEVICE_GROUPS={"0":"large"}` support minimum capacity rules.

```mermaid
flowchart LR
  C[SDK or dashboard] --> A[HTTP and gRPC]
  A <-->|jobs and results| R[(Redis primary)]
  A --- B[(Shared artifacts)]
  R <-->|leases and reports| S1[Scheduler on server 1]
  R <-->|leases and reports| S2[Scheduler on server 2]
  S1 --> W1[Worker on GPU 0]
  S2 --> W2[Workers on GPU 0 and 1]
  W1 --- B
  W2 --- B
  A -. optional short controller lease .-> R
  A -. opt-in lifecycle .-> P[Provider SDK]
```

## How placement works

1. An agent renews its ownership once per second. A 15-second lease covers its identity and exclusive physical UUID or MIG allocation. The agent checks the reported device UUID against the lease on renewal, before warmup and after a claim. A different GPU at the same index stops dispatch and returns the claimed job to the queue. Check device mappings before restarting the agent. The compact inventory includes protocol, readiness, slots, handler limits, memory, model variants, capability, power and recent numerical profiles. A sorted change index and expiring in-process cache keep worker discovery off the per-job Redis path. Stable offers refresh within four seconds. Reports older than eight seconds or over two seconds in the future lose eligibility.
2. `local` keeps placement on the agent reading the queue. `auto` uses the single-agent path until peers appear. `cluster` forces ranking even for one agent. Jobs still need local admission. The scheduler rejects unsuitable hardware, missing telemetry, incompatible queues, tenants and versions, insufficient memory and busy or draining devices. An absent remote offer permits a local retry under local constraints. A GPU or MIG UUID lease requires live memory readings locally as well. Set `STRICT_TELEMETRY=true` on production workers to disable CPU development fallback even if NVML cannot identify a device at startup.
3. For eligible devices a measured service time at the batch width includes overlap between preparation, transfer, compute and finalization. Load, restoration, eviction and availability add overhead. Sparse samples reduce confidence. Cold-load and eviction estimates can be heuristic. For a known tariff, predicted USD per item is hourly price times estimated milliseconds divided by 3,600,000 and by batch width. Missing measurements stay unknown.
4. `balanced` considers switching time and favors warm models for incomplete profiles, `latency` minimizes elapsed time, `throughput` minimizes time per item, `cost` minimizes price per item and `consolidation` concentrates work on active GPUs. `energy` uses joules per item from at least three recent power readings. It estimates device power over time. Missing cost or energy comparisons fall back to `balanced`. Deadline risk takes precedence. Ties use agent ID and device UUID.
5. The preferred agent gets up to `PLACEMENT_GRACE_MS` (75 by default) before peers try local backfill. No work is reserved while waiting. The accepting agent reserves a worker, then Redis checks queue, device ownership, snapshot revision in distributed mode, admission limits and budgets atomically per item. One dispatch can accept a subset. Attempt tokens protect each result. A lost claim response leaves expiring attempts. Job execution is at least once under retries. Make external writes idempotent.

```mermaid
sequenceDiagram
  participant A as API
  participant R as Redis
  participant G as GPU agent
  participant W as Worker
  A->>R: Check owner and enqueue
  G->>R: Read queued metadata
  G->>G: Rank cached offers and reserve worker
  G->>R: Claim with lease, revision and limits
  alt Valid claim
    R-->>G: Attempt and payload
    G->>R: Recheck attempt and GPU ownership
    G->>W: Execute compatible items
    W-->>G: Results and measured phases
    G->>R: Settle usage and commit per attempt
    R-->>A: Notify result watchers
  else Conflict or stale revision
    G->>G: Release local reservation and rescan
  end
```

The first ranking checks every candidate against the request. The index stores immutable offers and builds the detailed timing breakdown only for explanations. A compatible change in the remaining time can reuse a previous order. A backward clock jump forces a new check, and a report from the future becomes eligible at the two-second boundary.

The next heartbeat publishes a new revision when a sensor crosses the 90 °C admission limit, the 10%, 75% or 95% GPU load boundaries, or the configured CPU limit. Redis rejects a distributed claim based on the previous revision. Temperatures and loads within the same range can wait for the regular refresh. Keep `cpu_limit` consistent across agents and controllers. For cold weights, the scheduler uses the largest declared size from the job, handler and registered model loader. A matching VRAM copy avoids the reload. A CPU copy still needs GPU memory.

### When waiting is faster than switching

For each candidate the scheduler adds the expected wait for the worker, process startup if needed, eviction, cold loading or RAM restoration, and measured batch service time. Service includes input preparation, transfer, execution and finalization with their actual overlap. The timing breakdown reports transfer separately for diagnosis. The job result field `model_restore_time` is the part of `model_load_time` spent restoring host weights, in seconds.

| Candidate | Wait | Cold load | Service | Finish |
|---|---:|---:|---:|---:|
| Busy GPU with the right model | 300 ms | 0 ms | 100 ms | **400 ms** |
| Idle GPU without the model | 0 ms | 800 ms | 80 ms | 880 ms |

When both estimates are known, the first option can win. The request stays in Redis. On wakeup the scheduler checks the live device, available VRAM and worker again. `MODEL_SWITCH_WAIT_MS` limits ordinary local waiting from enqueue (500 ms by default, 0 to disable). Job deadlines, queue limits and device access rules still apply. The peer grace period is separate.

With one idle process, ordinary priority scheduling can serve up to two batches ahead of a cold queue head. It normally looks at the next eight requests within a single queue, priority, tenant, team, project and service class. Deadline, SLO, fair-share and shortest-job scheduling keep their own ordering.

When A and B cannot fit together in the worker cache, loading a small B can force a costly reload of A. With adaptive scheduling enabled, the scheduler also considers the measured cost of restoring A from RAM or loading it again. The estimate includes any wait to fill the warm batch. Rechecking a batch while it collects consumes no extra turns.

### Worker specialization on one GPU

The scheduler tracks the last 16 successful batches with resident weights in each child by handler, model name, version and precision. This history breaks ties between equivalent placements and resets on process restart. If one worker is serving A, its sibling can run B immediately, including while A loads or commits results. To find a ready batch the scheduler may look up to two batch widths ahead (at least eight and at most 64 requests). The two-batch bypass limit still applies.

For ordinary priority jobs without an SLO or deadline, a backlog may outlast the initial wait. If the busy worker has recently served A and the idle worker would displace other weights to run A for the first time in its recent history, the scheduler can wait once at dispatch. This extra wait is bounded by the smaller of the estimated weight load or restore time and `MODEL_SWITCH_WAIT_MS`. Repeated scans cannot extend it. A value of zero disables this wait and queue reordering. No worker is pinned to a model.

### When device ownership changes

Before dispatch to a child process the scheduler checks the attempt and GPU lease together in Redis. If that reply is lost before execution, it tries to return the claim. If Redis is still unavailable, the lease timeout protects recovery. When retry backoff or a budget reset would delay work past its deadline, the scheduler wakes for the earlier deadline.

Redis checks the device owner again on attempt renewal, progress updates, checkpoints and result commits. A tariff change or a new report alone leaves running jobs intact. A worker that loses the GPU can surrender an unexpired claim without a result. It cannot renew the attempt or acknowledge completion. External handler side effects can still repeat.

Reacquiring the same agent ID and device UUID gives the agent a new token. An empty inventory withdraws the agent’s offers. Readers reload their inventory when the entire cluster turns over between polls. Before queuing an operator command, Redis checks the report revision and ownership of both the agent and the GPU. An agent ignores a command superseded before delivery.

Readers fetch each report together with its remaining Redis lifetime. If the report expires in transit, the device stays out of placement until the next check. A disconnect during pagination leaves the previous snapshot intact. With MIG, the shared lock on the physical card respects the longest lease among active partitions.

### Batch claims and results

If Redis applies a submission but its reply is lost, retrying the same Redis command returns the existing job ID while the job record exists. A fresh API call generates a new ID. Supply the same `idempotency_key` for retries of one logical submission.

Redis keeps one temporary key per claim command, even when every job was rejected. Its lifetime is the longer of 60 seconds and the lease duration rounded up to whole seconds. During that window, replaying the command returns only the original claims that are still valid. It cannot fill a newly available slot. The key contains no job payload.

One Redis command reserves up to 64 jobs. Wider batches use multiple commands in one pipeline. Each batch shares a `dispatch_id`. Each admitted member has its own quota checks, attempt token and lease. A rejected member keeps its position in the reply. A late claim reply that conflicts with a newer local attempt triggers a token check against Redis.

If you call `QueueManager.claim_tasks()` directly with several handlers, each handler gets an independent dispatch, batch slot and memory reservation. Treat `dispatch_id` as an opaque string. Save `queue.attempt_id(job_id)` at claim time and pass that value as `attempt=` to `complete_task()`. Reading the token again after processing could pick up a newer attempt. A result without either identifier cannot distinguish those attempts. The built-in scheduler carries the original token automatically.

Before committing results the scheduler verifies the count and order of worker replies, their job and task IDs, and attempt tokens when provided. A mismatch follows the normal retry policy with `WORKER_ERROR`. This check cannot detect a handler that shuffled values before the worker assigned the correct IDs. Handlers must return values in input order.

Each child process uses one dedicated thread for communication. A blocking pipe read leaves the shared thread pool available to terminate a stalled process. Include these threads when sizing the worker pool.

## Replica registry

Open **Model placement** in the dashboard or read `client.cluster_sync("overview")["replicas"]` with an administrator key. The same data is available through `POST /cluster/overview`. Each row groups a model by name, version and precision. Agent reports carry worker IDs and counts. User IDs stay local.

| Field | Interpretation |
|---|---|
| `gpu_replicas`, `cpu_copies` | Resident GPU copies and reported host copies. Workers mapping the same node cache count once. Unreferenced files are outside this inventory. |
| `active_users`, `active_jobs` | In-flight work. Each agent counts distinct identified users locally. The same user can count on multiple agents. |
| `demand_rps` | Estimated demand from recent workload share and scheduled arrivals, when available. |
| `restore_ms`, `create_ms` | Estimated cost to restore weights and to start an additional process with weights, respectively. Timing history takes precedence over size estimates. |
| `alternative_available`, `slo_risk` | Whether another ready replica supports the same workload and whether the estimated restore and execution times exceed the remaining response budget. Without timing history, the risk estimate uses the restore time alone. |

The agent also uses the replica ranking when a worker reaches its own `MODEL_CACHE_MB` limit while the GPU still has free memory. CUDA graph buffers can be released independently of pinned or requested weights. When multiple processes hold the same variant on one GPU, the scheduler compares waiting for a busy GPU copy with restoring an available host copy. A job with insufficient `max_queue_ms` left for the remote placement grace period can run locally right away.

Under pressure, the agent prefers to remove duplicates before the last eligible copy. It checks worker activity, the actual device, tenant and handler compatibility, and pinned or requested variants. A sibling can release one model without exiting. Admission then runs again against live VRAM. Fresh peer reports can break ties. Only the owning agent releases local weights. Existing process retirement and the bounded VRAM wait remain available if model eviction is insufficient.

## Objectives and forecasting

```python
from gpu_utilizer import gpu

@gpu(batch_size="auto", target_p95_ms=500, max_queue_ms=150, scheduling="latency")
def classify(inputs):
    return [int(value > 0) for value in inputs]
```

Register the module on the workers. Use the same options on `GPUTask` for direct submission. Local mode uses the latency budget to shorten batch collection. Central enforcement requires the server. An operator can set `SLO_POLICIES` or submit [a policy file](../examples/cluster-policy.json) with `gpu-util cluster configure policy examples/cluster-policy.json`. A policy update replaces the supplied top-level sections. Workers refresh the shared configuration on their next management tick. Keep static settings consistent on every replica.

Selectors apply in order, from `*` through `queue:`, `handler:`, `model:`, `team:`, `project:`, `tenant:`, `class:`, `tenant_team:` and `tenant_project:`. For the last two, encode each component separately and join them with `/`. For example, `tenant_team:acme/vision` selects the vision team at Acme. A later rule selects the strategy and overload response. The smallest latency, queue, price and error ceilings and the largest throughput floor apply. A preemption veto wins. Priority and fair-share turns still apply. The scheduler promotes aging jobs within a class and can shorten collection, shrink a batch, choose a faster device, start a worker when safe or request cooperative yield. A handler must support checkpointing.

For `gpu-util submit` and `gpu-util inference`, pass an absolute ISO 8601 timestamp such as `--deadline 2030-01-01T12:00:00Z`. A timestamp without an offset uses UTC. The separate `--timeout` option limits one attempt in seconds.

| Overload response | Result |
| --- | --- |
| `best_effort` | Dispatch without extra collection time when possible |
| `defer` | Recheck until `defer_ms` of queue age, then allow best effort |
| `fallback_queue` | Move once to the configured queue. Provision eligible workers there |
| `reject` | Commit a terminal `SLO_REJECTED` error for the queued job |

Each agent keeps a five-minute window of up to 1,024 samples per matching rule, with up to 512 active windows. A job contributes to all applicable windows and at most one overall violation. When no central rule matches, each distinct set of job targets gets its own window for that handler. Rows with the same `scope` can have different `targets`. Percentiles use nearest ranks. A breach verdict needs 20 samples. The confidence indicator saturates at 100. Compliance accounts for individual failures, deadlines, queue limits and latency targets. The controller reads the agents’ breach signals and policy thresholds even while the queue is empty. An SLO is an operating target. Use [hard budgets](accounting.md) for spending controls.

A rejected or expired job enters the statistics once the queue commits the outcome. A stale worker response cannot add a second violation. Only successful jobs count toward throughput. Compatible jobs can share a batch across different deadlines. The earliest deadline limits how long the batch may wait.

Redis checks the queue name and enqueue time before an agent can reject a job or send it to a fallback queue. A scan made before a release or retry cannot change a newly queued attempt. The agent that commits a blocked job's deadline failure records the miss. A scheduled job whose dependencies finish late must still fit the active queue limit.

### How many on-time responses are needed?

Set a response target on the server, for example `SLO_POLICIES='{"handler:upscale":{"target_p95_ms":350}}'`. Each agent computes the [Required Request Count from Torpor](https://www.usenix.org/system/files/atc25-yu.pdf#page=8) for every configured percentile. For target fraction p, n terminal outcomes and m on-time successes it reports the smallest whole number of additional successes required if the current samples stay in the window.

```text
RRC = max(0, ceil((p × n − m) / (1 − p)))
```

At 95%, one late response followed by 19 timely responses gives 19/20. With 93 on time out of 100, another 40 are needed. An on-time response must meet the queue and execution time target in total, the queue limit and any job deadline. Errors, committed refusals and expired jobs count as misses. Intermediate retries and cooperative yields do not add outcomes. Network and client delays are outside the agent timer.

The dashboard's SLO view and `windows[].rrc` show the largest requirement across a rule’s targets. `rrc_by_target` breaks it down into `timely` and `required` for each percentile. Prometheus exports the maximum across agents and scopes as `gpu_utilizer_cluster_slo_max_rrc`. Scopes can overlap.

Within a priority class the scheduler adapts [Torpor’s grouping algorithm](https://arxiv.org/pdf/2306.03622#page=17) to the rolling windows. It checks the share of compliant windows every five seconds of scheduling activity. A drop of more than four percentage points halves the share of total RRC allocated to the smallest deficits. A rise doubles it up to 100%. The agent exposes this share as `rrc_alpha` and the last selected boundary as `rrc_cutoff`. The time adjustment for a reachable goal is limited to 25% of its target and 100 ms. Hard deadlines and aging take precedence.

For a burst, the scheduler estimates how much longer each job can wait before its earliest reachable target, using the expected service time of one input. Queue limits count only time before the claim. A compatible batch gets earlier service when an available worker can accept it and the estimated cost in time is lower than for separate calls. This separate adjustment is capped at half the target. If a batch would finish late, the scheduler checks smaller widths against the response budget. It keeps a best-effort batch together when even a predicted singleton would miss. A late job can still join a compatible batch. After twice its shortest target, or five seconds at most, its lateness no longer pushes it behind reachable jobs.

### Forecasting demand

Enable `FORECAST_ENABLED=true` to sample 30 second arrival intervals and predict demand at 30, 60, 300 and 900 seconds. The estimator blends an exponential average with available daily and weekly observations and includes known delayed and recurring work. Redis counts all delayed jobs in each horizon. The estimator expands up to 4,096 periodic schedules and sets `schedule_truncated` if more remain. Model discovery samples the first 128 entries of each kind and tracks up to 64 workloads. Incomplete workload discovery sets `workloads_sampled`. Either flag blocks capacity reduction.

Overdue releases count until promotion. Missed intervals of one recurring schedule coalesce into one immediate run, then the interval starts again. Retries consume future capacity but an arrival recorded earlier counts only once when scoring accuracy. The rolling forecast includes releases at its endpoint. Scoring uses consecutive 30-second intervals with exclusive end times. If the last complete interval has no observer, confidence drops to zero.

Each horizon reports `samples`, `actual_mae` and `actual_wape` from complete observation periods. Missing counts appear as `null` in `observed_history`. A measured idle interval is zero. WAPE is undefined when the observed total is zero. Sparse history suppresses speculative work. Only trusted handlers that support warmup may preload on an idle worker with memory headroom. The scheduler tracks useful and wasted loads. Forecasts also feed worker scaling and the [consolidation controller](providers.md). Enable [CPU tuning](cpu-tuning.md) separately.

Forecast scoring follows Redis’s 30-second intervals. Starting partway through an interval excludes jobs that already arrived from future demand. A speculative load counts as useful when the same worker serves a cache hit for that model version within 90 seconds.

`periodic_reserved_rps` estimates the capacity in jobs per second needed for recurring workloads. Incomplete sampling returns `null`. Before shrinking, the controller checks throughput and memory on eligible devices. The estimate does not dedicate specific GPUs to a schedule.

## Operations

To [manage the cluster from Python](cluster-api.md), import `from gpu_utilizer.api import cluster as c`. Call `client.manage_sync(c.Status())` for cluster state or `await client.manage(c.Forecast(minutes=15))` for a 15-minute forecast. Both transports validate the same command fields.

Use an administrator credential for [Swagger](http://127.0.0.1:8000/docs), [dashboard](http://127.0.0.1:8000/) and [metrics](http://127.0.0.1:8000/metrics). The default client transport is gRPC. The SDK calls `client.cluster_sync("status")` or `await client.cluster("status")` share the `Jobs.Cluster` and HTTP `POST /cluster/{operation}` command contract. Set `GPU_UTIL_URL` for the CLI and supply `ADMIN_API_KEY` through a secret manager.

Use a separate operator process. The SDK needs the administrator key explicitly. Review [the example limits](../examples/cluster-budgets.json) before applying them with `gpu-util cluster configure budgets examples/cluster-budgets.json`. Use the `reconcile` operation after repairing a failed accounting bucket.

```python
import os
from gpu_utilizer import GPUUtilizer

with GPUUtilizer(os.environ["GPU_UTIL_URL"], api_key=os.environ["ADMIN_API_KEY"]) as admin:
    print(admin.cluster_sync("capacity"))
    print(admin.cluster_sync("events", offset=0, limit=25))
```

```shell
gpu-util cluster status
gpu-util cluster capacity
gpu-util cluster decisions
gpu-util explain JOB_ID
gpu-util slo status
gpu-util forecast --minutes 15
gpu-util usage --team vision --period month
gpu-util cost --by model
gpu-util budgets
gpu-util cluster consolidate --dry-run
gpu-util providers status
gpu-util cluster drain AGENT_ID DEVICE_UUID
gpu-util cluster resume AGENT_ID DEVICE_UUID
```

`PLACEMENT_SAMPLE_RATE=0.01` records about 1% of decisions, including those on a single agent. Sampling by job ID leaves placement unchanged. Set it to 1 for a short diagnostic run. A sampled decision is retained for one hour. Unsampled jobs have no explanation. A queued drain command expires after 30 seconds if undelivered and is bound to the current agent owner. Check device state before servicing the machine.

For Prometheus set `ENABLE_METRICS=true`. Store the key in a file readable only by the scraper. Terminate TLS for network access. The following example scrapes a loopback service.

```yaml
scrape_configs:
  - job_name: gpu-utilizer
    static_configs:
      - targets: ["127.0.0.1:8000"]
    authorization:
      type: Bearer
      credentials_file: /run/secrets/gpu-admin
```

New `gpu_utilizer_cluster_` series have fixed names. Decision percentiles show the slowest reporting agent at each quantile. The API returns detailed usage by owner. When OpenTelemetry is active, submission stores the W3C `traceparent` in the job hash. The sampled placement span uses the first available parent and links other distinct submitters in the same batch. Baggage stays out of Redis. Configure a tracer in both processes to export spans.

## Recovery after an interruption

After a network interruption, wait for a fresh report and check outstanding leases and failed attempts. Restart agents that lose ownership. An API restart leaves the queue in Redis. Loss of Redis data also loses the corresponding results, ownership and usage history. Keep an API-only controller available if agents can scale to zero. See [provider safeguards and Kubernetes](providers.md) and [Redis and GPU checks](ci.md).
