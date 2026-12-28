# Running the queue

[Русский](operations.ru.md)

[Quick start](../README.md) · [Dashboard](dashboard.md) · [CI and dual-GPU tests](ci.md) · [Benchmarks](benchmark.md)

## Adaptive scheduling

Set `AUTO_SCALING=true` and `ADAPTIVE_SCHEDULING=true` to tune the process count per GPU. `MAX_WORKERS` caps the total process count per agent. Set `AUTO_SCALING=false` for manual control. With `AUTO_SCALING=true` and `ADAPTIVE_SCHEDULING=false`, the queue length determines the process count.

The scheduler measures jobs completed per second, batch duration and available VRAM. With enough traffic, it tries a neighboring process count. It reverts if adding a process fails to improve throughput, increases latency or exhausts spare memory. Short queues may provide too few samples. Model switches, warm-up and competing applications affect results. Process selection accounts for loading costs and prefers processes with the right weights already loaded. Shape, owner and version constraints still apply.

`PERSIST_PROFILES=true` stores observations per device in Redis for seven days. Predictions use successful batches with matching profiles, including handler, model, version, shape and precision. `memory="auto"` starts with a conservative estimate. Once enough samples accumulate, it uses the prediction with a safety margin. An explicit `memory_mb` sets a lower bound. An OOM introduces a separate batch limit. With `PREDICTIVE_WARMUP=true`, handlers with `warmup=True` and a registered `@gpu_model` can reserve a suitable idle process to load weights in advance. A fixed `MODEL_WARMUP` runs at the start of every process.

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

`retry_strategy`, `retry_backoff` and `retry_max_delay` control the delay between attempts in seconds. For attempt n, starting at 1, `exponential` uses a multiplier of 2ⁿ⁻¹, `linear` uses n, `fixed` uses 1 and `immediate` uses 0. `retry_max_delay` caps the delay at 60 seconds by default. A lost lease triggers immediate requeueing. Manually retrying a job from the DLQ creates a new job without the original deadline.

`register_middleware(before=..., after=...)` installs process-wide hooks when the worker module loads. `@gpu_task` accepts the same arguments. Synchronous or asynchronous `before(ctx, data)` runs before each input is prepared and `after(ctx, result)` runs after successful completion. Return values are ignored. Call `ctx.progress(0.5)` to report progress between 0 and 1. Writes require the current attempt token. `WatchJob` or `GET /jobs/{id}/events` streams the current state and subsequent updates. Frequent updates may be coalesced. Attempt history is stored separately.

`get_results` and `get_results_sync` fetch available results for up to 256 IDs. `wait_for_results`, `group.get()` and `group.aget()` paginate larger groups and restore input order, including duplicates. Over HTTP, use `POST /results?wait=30` with a JSON array of IDs. `group.cancel()`, `await group.acancel()` and `gpu-util group ID --cancel` cancel current jobs in the group. Cancel future scheduled runs separately.

## Webhooks

Operators configure allowed destinations in `WEBHOOK_URLS`, for example `["https://example.org/jobs/complete"]`. The server requires an exact match. Set `callback_url` at submission. For a pipeline, it applies to the final step. The server records a notification in Redis when the job reaches a terminal state. Delivery uses HTTP POST without following redirects. The body contains job status and diagnostics. Fetch the result through the SDK using `job_id`. Delivery allows up to six attempts with increasing delays. Handle duplicates using `Idempotency-Key`. When `WEBHOOK_SECRET` is set, `X-GPU-Signature` contains the `sha256=` prefix followed by the hex-encoded HMAC-SHA256 of the body. Configure all API replicas with the same destination list, shared secret and a sufficiently long result retention period.

## Operator settings

By default, `MAX_REQUEST_BYTES` limits requests to 16 MiB and `MAX_RESULT_BYTES` limits individual results to 8 MiB. Use artifacts for large inputs and outputs. `MAX_ARTIFACT_MB=512` applies per file. Account for the gRPC message size limit as well. Prefer the `WatchResults` stream for many large results.

`RESULT_TTL` defaults to 86,400 seconds. Active schedules retain their templates until explicitly canceled. The dead letter queue retains retry data until retry or eviction. `DEAD_LETTER_QUEUE_SIZE` defaults to 1,000. The retention period limits attempt history and idempotency keys for ordinary jobs. If an earlier failure left a dependent step without a result, retry from the step that failed. Cleanup preserves referenced artifacts until pending dependencies have been processed.

* `QUEUES='["images","urgent"]'` or `gpu-util agent --queues images,urgent` restricts which queues an agent serves. With no list, the agent serves all queues. A matching handler is still required.
* Job access is restricted by default. Set `ADMIN_API_KEY` on the server or configure [OAuth 2.0, OIDC or Teleport](auth.md). Issue temporary keys with `jobs:submit` for submission. The static `API_KEY` grants client permissions only and cannot manage the pool, priorities or DLQ. Configure TLS and restrict network access for remote deployments. Permissions apply across the namespace.
* `STRICT_TELEMETRY=true` stops admitting jobs if reliable NVML memory readings become unavailable. A process may still start to collect telemetry. For an existing partition, use `gpu-util agent --mig-uuid MIG-… --gpu-ids 0` with the full UUID. One agent reserves one GPU Instance. Its Compute Instances share VRAM. Agents coordinate device ownership across namespaces in the same Redis database. Separate databases or Redis servers cannot prevent overlapping reservations.
* `gpu-util admin drain 0 --timeout 120` blocks new placements on the local GPU and waits for active jobs. After a timeout, the GPU stays in maintenance mode. `gpu-util admin resume-gpu 0` allows new placements. These controls are available on an API server with an embedded pool. Stop a standalone agent with its normal shutdown signal and `SHUTDOWN_GRACE`.
* A positive `ARTIFACT_TTL` in seconds enables background cleanup. Allocate one `ARTIFACT_ROOT` directory per namespace. Cleanup scans only files named with a SHA-256 digest. References from existing job inputs and results protect files from deletion. References inside arbitrary JSON are untracked. At zero, the operator manages retention.
* `/telemetry?hours=1` and `await client.get_telemetry(24)` return snapshots and model events for an hour or a day. Sampling runs every 30 seconds. CPU, transfer, compute and queue request durations can overlap. Adding them would overstate elapsed time.
* Optional `GPU_HOURLY_RATES='{"0":0.5,"1":0.7}'` specifies your rates in USD per device-hour. Estimates include idle time and warm-up while an active device is leased. Cost per job requires rates for all devices. When multiple candidates have known rates and measurements, the scheduler considers cost per job. There is no provider billing integration.
* `gpu-util recommend docs/benchmark-python311-scaling.json --jobs 100000 --hourly-rate 0.5 --max-vram-mib 4096` compares measured scheduler configurations on one GPU. By default, it includes one cold start. `--warm` excludes that cost. `--max-p95-ms` filters configurations using latency measured in the original experiment. Estimates apply to that set of models and inputs.
