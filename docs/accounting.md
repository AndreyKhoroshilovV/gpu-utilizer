# GPU usage and budgets

[Русский](accounting.ru.md) · [Operations](operations.md)

The Redis queue can reserve resources before a worker starts and reconcile each attempt against observed usage. Enable this for one Redis namespace. Both accounting and budgets are off by default. Local execution without Redis has no distributed ledger.

## Enable accounting

Start the API and agents with the same trusted configuration. The first enabled process initializes Redis. Existing Redis rules take precedence on restart. A nonempty budget list enables accounting. Changing a local environment variable does not overwrite the live policy.

```dotenv
ACCOUNTING_ENABLED=true
ACCOUNTING_RETENTION_DAYS=90
COST_ALLOCATION=proportional_to_items
GPU_HOURLY_RATES={"0":0.69}
BUDGETS=[{"scope":"cluster","max_active_gpus":4},{"scope":"tenant","id":"acme","max_concurrent_jobs":6,"max_queued_jobs":80,"daily_spend":20.0,"policy":"hard_limit"}]
```

In an embedded admin process, use the connected `QueueManager` instance. The example replaces the entire budget list, keeps the allocation policy and reads the current UTC month.

```python
await queue.accounting.configure(budgets=[
    {"scope": "cluster", "max_active_gpus": 4},
    {"scope": "team", "id": "vision", "max_reserved_mb": 8192},
    {"scope": "team", "id": "vision", "tenant_id": "acme",
     "max_reserved_mb": 12288, "daily_spend": 10, "cold_start_seconds": 2.0},
    {"scope": "team", "id": "speech", "gpu_seconds_per_day": 3600,
     "policy": "defer_until_reset"},
])
status = await queue.accounting.status()
page = await queue.accounting.usage(period="month", by="model", team_id="vision")
csv_text = await queue.accounting.export(period="day", by="gpu")
```

Admin writes use optimistic concurrency. If another admin won, read current settings before submitting a replacement. To disable, call `configure(enabled=False, budgets=[])`. Existing reservations still settle. No historical measurements are invented. Enable accounting before admitting the first workload for complete queued and running counts. Drain outstanding work before switching a previously unmetered installation to hard quotas.

## What Redis guarantees

```mermaid
flowchart LR
  S[Submit] --> Q{Queue quota}
  Q -->|Accepted| P[Pending]
  P --> A{Lease and budget check}
  A -->|Reserved| R[Running attempt]
  R --> C[Settle once]
  C -->|Retry or yield| P
  C -->|Terminal| E[Result and usage]
  A -->|Deferred| P
```

The Lua operation that claims each job checks the placement fence, handler limits and configured budgets. Each scope counts a shared GPU once. Queued counts include dependencies and delayed work. Releases, cancellation, retries, yields and lease recovery return reservations. Returning existing work to the queue can temporarily exceed the new-submission limit.

A dispatch reserves the model and other fixed memory once per scope until its last member leaves that scope. Each accepted item adds its variable memory. For a 4,000 MiB model and four 100 MiB items, a 1,500 MiB budget admits none and 4,200 MiB admits two. With no fixed estimate, the entire planned batch reservation is treated as fixed. The same scope reserves the forecast duration and cost for a whole batch once. `max_cost_per_job` checks the whole forecast for each candidate because that job may run alone.

Each running attempt has a fenced token and a dispatch ID. Replaying a successful commit cannot charge it again. A new execution after a crash gets another attempt and may incur more cost. This does not make arbitrary handler side effects exactly once. An expired lease cannot provide missing device measurements. Unobserved attempts are marked explicitly.

## Limits and policy

Configure a `cluster` rule without an ID and use `id` for `tenant`, `team`, `project` and `user`. The last three scopes keep separate balances and quotas for the same ID in different tenants. A rule without `tenant_id` serves as a template for each tenant and for work without a tenant. A matching rule with `tenant_id` replaces the template for that ID in that tenant. Rules across different scopes apply together. Use only identities and estimates verified by the server. Keep Redis and this admin object private.

`status["balance_keys"]` lists the balance keys in budget order. The template key represents work without a tenant. Use `await queue.accounting.usage(by="team", tenant_id="acme")` to inspect one tenant. Rows grouped by team, project or user include `tenant_id` when available. Include it in external export keys.

| Limits | Admission behavior |
|---|---|
| `max_queued_jobs` | Checked at submission, including groups and periodic jobs |
| `max_concurrent_jobs`, `max_reserved_mb`, `max_active_gpus` | Counts live attempts, their predicted MiB and distinct device UUIDs |
| `gpu_seconds_per_hour`, `gpu_seconds_per_day`, `gpu_seconds_per_month` | Settled GPU time plus all current reservations and the proposed estimate |
| `max_cost_per_job` | Prior charges for this job plus the proposed attempt |
| `daily_spend`, `monthly_spend` | USD already allocated plus outstanding and proposed reservations |

`hard_limit` blocks a claim when an applicable estimate is missing or the limit would be exceeded. The job stays queued for another device or a later window. `defer_until_reset` schedules a retry at the UTC period boundary, or after one second for transient or unknown values. Both reject new submissions when the pending quota is full. `downgrade_priority` moves affected work to best effort. `soft_limit` and `notify_only` record the violation and allow execution. The job exposes `budget_reason`. At `threshold` (default 0.8), Redis publishes an alert on `<namespace>:account:alerts`. Identical alerts are suppressed for 60 seconds. Status retains the most recent 100.

When a new profile lacks a duration, set `cold_start_seconds` on a matching budget to allow an initial attempt. Redis takes the largest configured fallback across matching scopes, reserves it per job and records `cold_start_estimates`. Monetary limits still require a known rate. With no fallback, a strict time or spend limit can keep an unmeasured workload queued until an operator provides an estimate or a matching measured profile becomes available. A queued job may still expire at its deadline.

A cold load, a longer execution, a tariff change or missing telemetry can exceed a reservation. The ledger records observed overages and applies them to subsequent admissions. Idle and warmup overhead remain separate from per-job spending limits. Treat these limits as admission checks. They cannot guarantee an invoice ceiling.

With `downgrade_priority`, Redis checks the destination's active or scheduled capacity before accepting work. If the downgrade happens at claim time and `BEST_EFFORT` is full, the job stays in its original queue. When `budget_reason` is `device_meter:unavailable`, restore the damaged Redis device counter before retrying on that GPU. The job still has its place in the queue.

## Device time and cost

Budget deferral wakes a job at its deadline if that comes before the next retry. The scheduler can then expire it and release its queued slot. Keep Redis clocks synchronized across replicas. If a failover moves Redis time into a closed period, that balance stays closed. A hard limit for the affected period treats the estimate as unknown until time catches up. The device meter skips repeated wall time to avoid charging for the same interval twice.

Predictive model warmup opens and closes a metering interval at the worker call, even if it finishes between heartbeats. Overlapping warmups on one device count once. When jobs are active, their shares take precedence over warmup and idle cost. CPU admission waits and startup preloads before the agent begins metering are outside this warmup counter.

The agent advances a per-device meter at heartbeats, claims and exits. For an interval of length `dt`, a holder with weight `w` gets `dt × w / sum(active weights)` device seconds. Redis applies the previous hourly rate until the next sample. The interval ends at the last known lease or heartbeat deadline if contact is lost. Concurrent workers do not multiply physical rent. A device UUID must identify one billable device. Configure MIG rates for each separately billed slice to avoid charging a full card rate for each partition.

When an attempt crosses a UTC hour, the ledger retains the event total and hourly `parts`. The meter splits device time, sampled energy estimates and cost using the observed weights and rates in each interval. Worker totals such as GPU and CPU seconds are prorated by elapsed time. Counts and peaks belong to the completion hour. Daily and monthly reports use the same parts, and each live budget window receives its share at settlement. If an attempt crosses more than 744 hourly boundaries or a boundary reading has expired, the ledger assigns it to the settlement period and records `utc_split_incomplete`.

| Allocation policy | Weight and limitations |
|---|---|
| `equal` | One share per simultaneous job, regardless of input count |
| `proportional_to_items` | Request `batch_size`, assuming similar items |
| `proportional_to_estimated_compute` | Scheduler estimate in seconds, sensitive to prediction errors |
| `proportional_to_measured_resources` | Supplied measurement or previous GPU seconds × peak MiB for that handler, model, version, precision, input count and device. This is a historical proxy |

Missing weights fall back to item count and increment `weight_fallbacks`. Measured totals use the batch size at launch. Cancelling one of two jobs before launch leaves the running job with the full measurement. Cancelling after launch keeps its half share. Older worker results without a batch size use the admitted count. A single physical batch contributes fractional shares summing to one. `gpu_seconds` measures CUDA operations, which may overlap. `allocation_seconds` sums job durations. `device_seconds` counts shared billable wall time. Budget seconds use measured GPU time when available, otherwise the device share or elapsed time per member. `estimated_cost_usd` records predictions. `rental_cost_usd` includes `allocated_cost_usd` plus `unallocated_cost_usd` for idle, warmup and released claims. If `unpriced_seconds` is positive, monetary totals are partial. An unknown price differs from an explicit zero rate.

Peak RAM and VRAM are maxima. VRAM-seconds use peak MiB times elapsed seconds divided by batch width. Sampled power times elapsed time gives `estimated_energy_joules`. Only actual measurements populate `energy_joules`. Missing device, CPU or CUDA counters are not evidence of zero use.

A cooperative checkpoint records the attempt and its resource usage. When the job resumes, the new attempt gets its own identifier. A yield increments `yielded` and leaves the SLO error budget unchanged. Retries after actual failures still contribute to the failure window.

Live GPU ratios exclude completions on external LLM agents without a device. `gpu_seconds_per_job` uses the count of timed completions. A GPU agent that predates the timing counter uses its completed count as a fallback. The energy ratio requires a reading from every GPU agent. Missing measurements appear as unknown.

Reducing retention applies to new records. Existing daily indexes, aggregates and pending repairs keep their longer expiry. While reading an events page, the service drops references to expired records and fills the page from remaining entries.

## Reports and recovery

Reports count each Redis hash field once even if a concurrent resize repeats it during a scan. A report can include writes from different moments in the scan. Use a closed period after outstanding attempts settle for a reproducible export.

The repair queue tracks damaged usage rollups and daily event indexes separately. Rebuilding an index leaves the recorded charges untouched. An idle or warmup interval that fails to aggregate is saved for replay, so the next worker can still claim its job. A failed repair moves behind other pending repairs. Repair records expire with the configured retention. Restore damaged Redis keys before then.

`usage` accepts `period` of `hour`, `day` or `month`, a Unix timestamp `at`, `offset` and `limit` (1–1000). Group by `cluster`, `gpu`, `server`, `agent`, `worker`, `model`, `version`, `handler`, `queue`, `tenant`, `team`, `project` or `user`. Identity filters apply before totals. Redis scans only the requested bucket. In-progress charges appear when the attempt settles. Admin event pages are available through `await queue.accounting.events(at=..., offset=0, limit=100)`.

Rollups and event keys expire independently of jobs. Active reservations stay until settlement. Budget balances persist for at least 32 days after activity to cover month boundaries. Configure Redis persistence and a no-eviction memory policy. Losing committed Redis data loses its accounting history. If a damaged rollup prevents aggregation, the queue keeps the event and increments `pending_repairs`. Restore the affected bucket, then let the lease reaper retry or call `await queue.accounting.reconcile()`. The `UsageSink` protocol accepts an asynchronous `upsert(report)` through `export_to`. Key external records by bucket, dimension and value so exports are repeatable.

Run `python -m pytest tests/test_accounting.py`. Set `GPU_UTILIZER_TEST_REDIS_URL` to a test Redis for the second backend. Overlapping workers and changing rates use controlled meter intervals. These tests exercise Redis logic without claiming measurements from multiple physical GPUs or a cloud provider.
