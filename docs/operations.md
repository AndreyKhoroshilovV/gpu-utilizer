# Running the queue

[Русский](operations.ru.md)

[Quick start](../README.md) · [Dashboard](dashboard.md) · [CI and dual-GPU tests](ci.md) · [Benchmarks](benchmark.md) · [Backup, restore and rollback](recovery.md)

## Adaptive scheduling

Set `AUTO_SCALING=true` and `ADAPTIVE_SCHEDULING=true` to tune the process count per GPU. `MAX_WORKERS` caps the total process count per agent. Set `AUTO_SCALING=false` for manual control. With `AUTO_SCALING=true` and `ADAPTIVE_SCHEDULING=false`, the queue length determines the process count.

The scheduler measures jobs completed per second, batch duration and available VRAM. With enough traffic, it tries a neighboring process count. It reverts if adding a process fails to improve throughput, increases latency or exhausts spare memory. Short queues may provide too few samples. Model switches, warm-up and competing applications affect results. Process selection accounts for loading costs and prefers processes with the right weights already loaded. Shape, version and the [handler’s isolation policy](gpu-execution.md#sharing-a-batch) still apply.

The tuner excludes process startup and isolated cold loads. Under sustained demand, a worker can contribute after a cache hit or a recurring switch. For example, if the same process loads A, B and A again within its last 16 batches, subsequent swaps count toward service time. Model name, version and precision identify each variant. Idle periods and child restarts clear this history. A measurement starts once every worker on the device is ready.

In the last completed window, `switching_batches` counts batches that loaded or restored weights. `switch_fraction` is the share of summed batch service time spent on those operations. A high fraction can justify comparing a larger `MODEL_CACHE_MB` within the VRAM budget or a fixed worker count on the same inputs. Measure both time to first result and throughput after warm-up.

For a throughput-oriented queue, compare the default `MODEL_SWITCH_WAIT_MS=500` with `2000` on identical bursts. This is a [limit measured from enqueue](cluster.md), so a longer queue can exhaust it before a worker becomes available. Check p95 latency per model as well as total throughput. A longer allowance can delay requests for a cold model.

Before starting another worker on a GPU, the scheduler estimates how long the queue will take to drain at the measured rate. It compares that time with process startup and cold model warm-up. It counts compatible batches under the handler’s isolation policy and batch limits. If two workers would split a single batch of 16 jobs, estimated batch size falls from 16 to 8. The scheduler can skip that trial. After a trial it compares jobs per batch for the same mix of workloads and rolls back if the throughput gain fails to offset smaller batches.

Inspect `metrics.scheduling[agent_id].devices[gpu_id]`. The `probe` object shows `startup_ms`, `warmup_ms`, `backlog_ms`, `projected_batch_loss` and the decision. A decision of `cold_start` means the replica may arrive too late or the service rate is unknown. A decision of `batch_split` means the queued work would fragment. After a trial, `observed_batch_loss` reports the estimated fraction of batch width lost. A rollback for that reason is labeled `batch_fragmentation`.

### When one job cannot fit

An idle GPU may have more free VRAM than `VRAM_RESERVE_MB` and still be unable to admit a single job. With 1,220 MiB free, a 768 MiB reserve and 896 MiB of reclaimable weights, a job requiring 1,412 MiB is short by **64 MiB**. Adaptive scaling can retire an idle replica on that GPU while preserving `MIN_WORKERS` and the last worker on the device. At the minimum or with a fixed pool, workers release unused allocator blocks and can evict unpinned weights from a sibling. Admission checks memory again before dispatch.

`VRAM_STALL_TIMEOUT` defaults to **30 seconds**. The timer starts when a ready job first encounters a confirmed memory deficit on an idle GPU. If that deficit persists, the scheduler fails the job with `VRAM_UNAVAILABLE` on a subsequent scan. The error includes the shortfall in MiB. This consumes no execution attempt. For a shared queue, eligible agents must confirm the shortage under their current leases. Missing telemetry, busy devices and offline agents can delay a decision. Set the job’s `deadline` to bound total queue time across causes. The scheduling counters `vram_waiting`, `vram_trims` and `vram_failures` show current waits, completed cache trims and terminal failures.

### Profiles and model warm-up

`PERSIST_PROFILES=true` stores observations per device in Redis for seven days. Predictions use successful batches with matching profiles, including handler, model, version, shape and precision. Jobs with the same computation share observations across users, teams and projects even when they run separately. `memory="auto"` starts with a conservative estimate. Once enough samples accumulate, it uses the prediction with a safety margin. An explicit `memory_mb` sets a lower bound. An OOM introduces a separate batch limit. With `PREDICTIVE_WARMUP=true`, handlers with `warmup=True` and a registered `@gpu_model` can reserve a suitable idle process to load weights in advance. A fixed `MODEL_WARMUP` runs at the start of every process.

```python
from gpu_utilizer import gpu_task

@gpu_task(model="birefnet", queue="images", concurrency="auto",
          batch_size="auto", memory="auto", warmup=True)
def remove_background(ctx, images):
    return ctx.model().predict(images)
```

For this interface, register a `@gpu_model("birefnet", memory_mb=...)` loader returning an object with a `predict` method. An unnamed decorator uses the module and function names. Install the same module on the client and worker. With automatic batching, the function receives a list and must return one item per input. `tags={"precision":"fp16"}` and `tags={"precision":"fp32"}` produce separate model cache entries. The loader handles the actual weight conversion.

For a PyTorch pipeline, set `prepare`, `transfer=True` and `microbatch_size`. The preparation function returns one CPU tensor per job. The worker combines compatible tensors and transfers them to CUDA on a dedicated stream. The handler receives the prepared batch tensor. See the [image example](../examples/image_tasks.py). The reusable pinned memory budget `PINNED_POOL_MB` defaults to 64 MiB per process. Set it to zero to transfer without a pool. `SHARED_MEMORY_THRESHOLD_BYTES` enables shared memory between parent and child processes for large strings and byte sequences. The worker falls back to IPC if shared memory is unavailable. The child reconstructs ordinary Python objects.

For a side-effect-free model in `eval()`, you can call `ctx.cuda_graph(model, tensor)` explicitly under `torch.inference_mode()`. During capture, the first invocation warms up the model and calls `forward` again. Avoid side effects, data-dependent branching and CPU synchronization. The result must be a single CUDA tensor. Unsupported configurations fall back to a normal call. `CUDA_GRAPH_CACHE_SIZE=4` and `CUDA_GRAPH_CACHE_MB=256` limit each process's cache. Set `GPU_IMAGE_CUDA_GRAPHS=1` to enable graphs in the example. Monitor captures, replays and failures in `status.metrics`.

## Pipelines and notifications

```python
from gpu_utilizer import GPUUtilizer
from examples.jobs import square, sum_range

async def run():
    async with GPUUtilizer() as client:
        pipe = (square >> sum_range >> square).using(client)
        job = await pipe.adelay(3, retry_strategy="linear", retry_backoff=2)
        async for event in job.events(timeout=60):
            print(event["status"], event.get("progress"))
        return await job.aget()
```

`delay` and `adelay` register steps sequentially and return the final job. Redis stores the registered graph. Steps pass JSON or artifact references. The input handler on the next worker resolves the reference. Parent failure or cancellation puts dependent jobs in `DEPENDENCY_FAILED`. On partial submission, `SubmissionError.accepted` holds the IDs already registered. Reuse one stable idempotency key when resubmitting the same data. Protection lasts for the retention period. The key binds to the job contents and settings, excluding automatically assigned IDs and creation time.

`GPUUtilizer(max_retries=3)` allows up to three additional submission attempts after a transient transport failure. Every job in the affected page must have an explicit `idempotency_key`. A partial reply stops the submission. `SubmissionError.accepted` includes confirmed IDs from earlier pages even if preparing the next page fails. Set `max_retries=0` to disable retries and gRPC result stream reconnections. The stream resumes with the missing IDs only. The timeout for `Job.get()` or `JobGroup.aget()` includes binary downloads.

A deadline also applies while a job waits for a dependency, a scheduled release or an active queue slot. Redis wakes the next agent scan at the earliest deadline. Each scan expires up to 128 blocked jobs and releases their queue quotas. The job reports `DEADLINE_EXCEEDED` and its dependents report `DEPENDENCY_FAILED`. A step that never received its required input cannot be replayed independently. Restart at the source. When all agents are offline, expiry is processed at the next scan.

`retry_strategy`, `retry_backoff` and `retry_max_delay` control the delay between attempts in seconds. For attempt n, starting at 1, `exponential` uses a multiplier of 2ⁿ⁻¹, `linear` uses n, `fixed` uses 1 and `immediate` uses 0. `retry_max_delay` caps the delay at 60 seconds by default. A lost lease triggers immediate requeueing. Manually retrying a job from the DLQ creates a new job without the original deadline.

`register_middleware(before=..., after=...)` installs process-wide hooks when the worker module loads. `@gpu_task` accepts the same arguments. Synchronous or asynchronous `before(ctx, data)` runs before each input is prepared and `after(ctx, result)` runs after successful completion. Return values are ignored. Call `ctx.progress(0.5)` to report progress between 0 and 1. Writes require the current attempt token. `WatchJob` or `GET /jobs/{id}/events` streams the current state and subsequent updates. Frequent updates may be coalesced. Attempt history is stored separately.

`get_results` and `get_results_sync` fetch available results for up to 256 IDs. `wait_for_results`, `group.get()` and `group.aget()` paginate larger groups and restore input order, including duplicates. Over HTTP, use `POST /results?wait=30` with a JSON array of IDs. `group.cancel()`, `await group.acancel()` and `gpu-util group ID --cancel` cancel current jobs in the group. Cancel future scheduled runs separately.

If a combined `GetResults` response exceeds the 16 MiB gRPC message limit, the SDK splits the read into smaller requests under the same deadline. A single oversized result still fails. Use artifacts for large payloads. Queue admission limits return HTTP 429 or gRPC `RESOURCE_EXHAUSTED` on individual submissions. Splitting a read never resubmits work.

Use string keys for JSON results. Numeric class IDs become strings when stored. If two labels such as `3` and `"3"` would become the same key, only that job fails with `INVALID_RESULT`.

For a job with both `depends_on` and `repeat_every`, the recurring timer starts only after all prerequisites succeed and the initial scheduled time has arrived. Cancelling the schedule while waiting leaves the original job intact. A failed prerequisite prevents the series from starting. Skipped dependents stay out of the dead-letter queue so the original failure remains available for replay.

Clearing a priority takes one Redis snapshot of the ready list, then cancels jobs in pages of 256. Entries that another agent has claimed, requeued or moved since that snapshot are skipped. The snapshot takes memory proportional to the ready depth of that priority. Cancelling a retry clears the previous attempt's error and retry time from the current status. The history retains the error.

An invalid periodic template, including one that exceeds a newly configured request limit, produces a warning with the schedule ID. Agents wait 60 seconds before retrying it and continue processing other jobs. A missing template removes the schedule and releases its retention. Repeating `cancel_schedule` does not extend the original job's lifetime.

## Webhooks

Operators configure allowed destinations in `WEBHOOK_URLS`, for example `["https://example.org/jobs/complete"]`. The server requires an exact match. Set `callback_url` at submission. For a pipeline, it applies to the final step. The server records a notification in Redis when the job reaches a terminal state. Delivery uses HTTP POST without following redirects. The body contains job status and diagnostics. Fetch the result through the SDK using `job_id`.

An API replica leases the notification for 30 seconds using Redis time. Before each POST it reserves one of six attempts and saves the request body. Each HTTP request has a five-second overall timeout. After a failure the next retry is scheduled in 2, 4, 8, 16 or 32 seconds, respectively. If the replica stops during delivery, another can continue after the lease expires. The interrupted attempt still counts. A late reply to the previous owner cannot change the retry schedule.

Deduplicate by `Idempotency-Key` (job ID). Retries send the same bytes even if an operator has since replayed the job from the dead letter queue. With `WEBHOOK_SECRET` set, `X-GPU-Signature` contains the `sha256=` prefix and the hex-encoded HMAC-SHA256 of the body. Keep destination lists, access policies and secrets consistent across replicas. Allow for backlog and downtime when setting `RESULT_TTL`. Expiry or exhausted attempts can prevent delivery.

## Operator settings

By default, `MAX_REQUEST_BYTES` limits requests to 16 MiB and `MAX_RESULT_BYTES` limits individual results to 8 MiB. Use artifacts for large inputs and outputs. `MAX_ARTIFACT_MB=512` applies per file. Account for the gRPC message size limit as well. Prefer the `WatchResults` stream for many large results.

`RESULT_TTL` defaults to 86,400 seconds. Active schedules retain their templates until explicitly canceled. The dead letter queue retains retry data until retry or eviction. `DEAD_LETTER_QUEUE_SIZE` defaults to 1,000. The retention period limits attempt history and idempotency keys for ordinary jobs. If an earlier failure left a dependent step without a result, retry from the step that failed. Cleanup preserves referenced artifacts until pending dependencies have been processed.

* `QUEUES='["images","urgent"]'` or `gpu-util agent --queues images,urgent` restricts which queues an agent serves. With no list, the agent serves all queues. A matching handler is still required.
* Job access is restricted by default. Set `ADMIN_API_KEY` on the server or configure [OAuth 2.0, OIDC or Teleport](auth.md). Issue temporary keys with `jobs:submit` for submission. The static `API_KEY` grants client permissions only and cannot manage the pool, priorities or DLQ. Configure TLS and restrict network access for remote deployments. Permissions apply across the namespace.
* Once a scheduler leases a GPU or MIG UUID, losing reliable NVML memory readings blocks admission automatically. Set `STRICT_TELEMETRY=true` to require telemetry even when NVML cannot identify a device at startup. A process may still start to collect telemetry. For an existing partition, use `gpu-util agent --mig-uuid MIG-… --gpu-ids 0` with the full UUID. One agent reserves one GPU Instance. Its Compute Instances share VRAM. Agents coordinate device ownership across namespaces in the same Redis database. Separate databases or Redis servers cannot prevent overlapping reservations.
* `gpu-util admin drain 0 --timeout 120` blocks new placements on the local GPU and waits for active jobs. After a timeout, the GPU stays in maintenance mode. `gpu-util admin resume-gpu 0` allows new placements. These controls are available on an API server with an embedded pool. Stop a standalone agent with its normal shutdown signal and `SHUTDOWN_GRACE`.
* A positive `ARTIFACT_TTL` in seconds enables background cleanup. Allocate one `ARTIFACT_ROOT` directory per namespace. Cleanup checks published SHA-256 files and expired, abandoned uploads named `.gpu-utilizer-artifact-*.pending`. Active uploads are protected. Cleanup retries files held open on Windows on a later pass. References from existing job inputs and results protect files from deletion. References inside arbitrary JSON are untracked. At zero, the operator manages retention.
* `/telemetry?hours=1` and `await client.get_telemetry(24)` return snapshots and model events for an hour or a day. Sampling runs every 30 seconds. CPU, transfer, compute and queue request durations can overlap. Adding them would overstate elapsed time.
* Optional `GPU_HOURLY_RATES='{"0":0.5,"1":0.7}'` specifies your rates in USD per device-hour. Estimates include idle time and warm-up while an active device is leased. Cost per job requires rates for all devices. When multiple candidates have known rates and measurements, the scheduler considers cost per job. There is no provider billing integration.
* `gpu-util recommend docs/benchmark-python311-scaling.json --jobs 100000 --hourly-rate 0.5 --max-vram-mib 4096` compares measured scheduler configurations on one GPU. By default, it includes one cold start. `--warm` excludes that cost. `--max-p95-ms` filters configurations using latency measured in the original experiment. Estimates apply to that set of models and inputs.
