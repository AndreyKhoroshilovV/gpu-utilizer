# Batches, CUDA streams and memory management

[Русский](gpu-execution.ru.md)

## Single-GPU example

[examples/spectrum.py](../examples/spectrum.py) finds the index of the spectral peak. The worker takes 1,024 samples per job, prepares tensors on CPU, transfers them to the GPU, applies a window function and computes the FFT. No external weights are needed. Install Redis and CUDA-enabled PyTorch. Configure [access keys](auth.md). For an isolated local experiment without keys, set `$env:ALLOW_UNAUTHENTICATED = "true"` in the server terminal if the environment and `.env` contain no access settings. From the project root, start the agent with the embedded API in PowerShell.

```powershell
$env:HANDLER_MODULES = '["examples.spectrum"]'
$env:MODEL_CACHE_MB = '1'
$env:MODEL_CPU_CACHE_MB = '2'
$env:MAX_WORKERS = '1'
uv run --extra pytorch gpu-util serve --host 127.0.0.1
```

Run the following code with the same interpreter in a second terminal.

```python
from math import sin, tau

from examples.spectrum import peak_bin

frames = [[sin(tau * k * i / 1024) for i in range(1024)] for k in range(10, 26)]
assert peak_bin.map(frames).get() == list(range(10, 26))
for version in ("hamming", "latest"):
    assert peak_bin.delay(frames[0], version=version).get() == 10
```

One process keeps every version in the same cache. Inspect `metrics` under [`/status`](http://127.0.0.1:8000/status). The `cuda_stream_batches` counter increases for batches using multiple compute streams. `model_offloads` and `model_restores` count weight transfers. `model_cpu_mb` sums declared sizes in host RAM across active processes. The same metrics appear at [`/metrics`](http://127.0.0.1:8000/metrics) and under **Performance**. Submit groups when benchmarking. Sequential `delay().get()` calls can leave only one job available to the scheduler.

## Sharing a batch

Set `batch_isolation` on the trusted worker registration. A submitter cannot enable sharing with an option or tag. Choose the widest scope within which every input can be processed independently.

Every policy keeps each batch within one `tenant_id`. The table lists the additional IDs that must match.

| `batch_isolation` | IDs that must match for a shared forward pass |
| --- | --- |
| `"user"` (default) | Team, project and user |
| `"project"` | Team and project |
| `"team"` | The same nonempty team. If absent, the full user rule applies. |
| `"shared"` | No additional IDs. Use only for handlers that can process different owners’ inputs independently within a tenant. |

```python
from gpu_utilizer import gpu_task


@gpu_task("numbers.double_shared", max_batch_size=16, batch_isolation="project")
def double_shared(ctx, values):
    return [value * 2 for value in values]
```

- Missing IDs compare equal. Populate them in the application when separation matters. They are accounting labels. API access is scoped to the namespace.
- You can also use `@gpu(batch_size=16, batch_isolation="project")` on the server. `batch_across_users=True` is shorthand for project scope. If workers for this handler on an agent disagree, the scheduler uses the default. The in-process development queue has no user IDs.
- Return one output for each input in order. With `@gpu_task`, `ctx` is the first job and `ctx.batch[i]` identifies input `i` in this microbatch. Never apply the first user's credentials or private model state to other inputs. Keep sharing disabled if outputs depend on other users' data. If a custom model or adapter changes resource use, identify the variant with a distinct model version or `batch_key` so it has its own performance profile.
- Redis checks each job's quotas separately. Each retains its result ID, deadline and cancellation state. One exception can fail a whole batch. In a batch with multiple owners the worker returns a generic error message to avoid forwarding another user's input. A caller can always set `allow_batching=False`.

### Batch and job limits

`@gpu(batch_size=16, concurrency=1)` admits one batch of up to 16 jobs. Use `max_concurrent_batches` to cap concurrent dispatches and `max_inflight_jobs` to cap the total number of jobs across them. Both work with `@gpu` and `@gpu_task`. Redis counts a batch once until its last job leaves the running state. A worker can split that batch into several microbatches without consuming extra dispatch slots. `HANDLER_LIMITS`, the handler's `max_concurrency` alias and the job's `concurrency_limit` all count individual jobs.

On Windows we queued 100 inputs through gRPC and Redis before resuming the queue. Each had a different `user_id` in one team and project. Two CPU workers ran a test handler with `batch_size=16` and `concurrency=1`. The default produced 100 singletons. Each opt-in policy produced six batches of 16 and one of four. Calls never overlapped and all 400 outputs matched their inputs. This checks [batch grouping](../tests/test_scheduler.py) and [Redis accounting](../tests/test_queue_redis.py), without measuring GPU speed.

## Reading and decoding on CPU

Use `decode` and `decode_workers` for a separate decoding stage. Set `max_preparing_batches` and `ready_queue_size` to bound the number of microbatches in preparation and the slots for prepared inputs. The [automatic tuning example](cpu-tuning.md) shows how workers share a host CPU budget. Total preparation time includes `gpu_utilizer_cpu_decode_seconds`.

For [image classification](../examples/image_tasks.py), the worker reads the artifact, decodes the JPEG and normalizes it before transferring tensors to the GPU. Use these `@gpu_task` options to control the pipeline within one dispatched batch.

| Option | Default | Effect |
|---|---:|---|
| `prepare_workers` | 1 | Use 1–16 threads per worker process for independent reads and CPU `prepare` calls. |
| `microbatch_size` | Handler limit | Split the batch into forwards of at most this many inputs. |
| `prefetch` | 1 | Prepare 0–4 upcoming microbatches. Zero disables lookahead. At most one extra host-to-device transfer is staged. |

Start with `prepare_workers=4` for large images and measure [the same files](load.md#parallel-input-preparation). With 16 jobs, `microbatch_size=4` and `prefetch=2`, at most 12 inputs can be in CPU preparation or waiting for their turn, including the current four. Extra decoded images use host memory. Consider the number of processes and the native threads used by each decoder.

With multiple preparation threads or deeper prefetch, `prepare` must be thread-safe and CPU-only. Access cached models in the main handler. A `before` hook keeps preparation sequential and caps lookahead at one microbatch. The worker preserves output order even when reads finish out of order. `cpu_prepare_seconds` counts overlapping intervals once and includes CPU staging. It can overlap compute time.

## Tune concurrency

1. Enable batching on the handler with `max_batch_size` or `batch_size="auto"`. Each task also has `max_batch_size` and `max_batch_wait_ms` limits. For batches above 32, raise the limit on both the handler and the task. Batches are capped at 1,024 compatible requests and constrained by VRAM, concurrency limits and the execution profile. The queue stops waiting if a member would miss its deadline. It checks each deadline again after reserving resources and before dispatch.
2. For independent PyTorch calls in `inference` mode set `transfer=True`, `cuda_streams=2` and a suitable `microbatch_size`. By default the worker divides maximum batch size by stream count, rounding up. CPU preparation must return dense tensors with identical shape and dtype and no gradients. Treat weights as read-only. Return one CUDA tensor per input. Defer `.item()` or `.cpu()` to `finalize`. Synchronizing inside the handler can eliminate overlap.
3. Start with one process. Compare throughput, p95 and peak memory at `cuda_streams=1` and `2`. With multiple streams `ctx.parallel_inference` is true and `ctx.cuda_graph` calls the model directly to avoid concurrent writes to graph buffers. Training and single-part batches run sequentially. Summed CUDA durations across streams can exceed wall time.
4. To tune process count, enable `AUTO_SCALING=true` and `ADAPTIVE_SCHEDULING=true` and raise `MAX_WORKERS`. Each process owns its weights. The tuner reassesses throughput and latency when the workload mix changes. Under VRAM pressure the agent can remove an idle replica between probes while preserving `MIN_WORKERS` and the last replica on each device. Inspect state and decision reasons at `metrics.scheduling[agent_id].devices[gpu_id]`. [Worker startup, batch efficiency and VRAM recovery](operations.md#adaptive-scheduling).
5. Declare weight sizes with `@gpu_model(memory_mb=...)`. Under memory pressure the worker releases graphs first, then selects infrequently used or inexpensive-to-reload models. With `MODEL_CPU_CACHE_MB` enabled, eligible weights with `.to(device)` move to host RAM. The least recently used copy leaves a full cache first. Pinning prevents automatic eviction. The model key includes version and precision. Limits use declared MiB **per process**. Allow headroom for the allocator, intermediate tensors and temporary copies. A zero CPU budget disables automatic offload. Manual `offload` remains available.

## Worker lifecycle and the model cache

A worker slot has two independent properties. `status` controls admission and `phase` describes what is alive in the child process. The dashboard and `/status` expose both. An idle process can be ready for CUDA with no model in VRAM.

| `phase` | Resources retained |
|---|---|
| `cold` | No live child with a completed startup handshake |
| `initialized` | Python runtime and registered handlers |
| `cuda_ready` | PyTorch CUDA context, reusable streams and thread pools |
| `warm` | At least one model resident on the device |
| `active` | A job is executing |

During automatic scale-down the default policy cools extra warm replicas halfway through `SCALE_DOWN_THRESHOLD` (minutes). It preserves the last warm process on each device and the minimum warm count when possible. The original process retirement timer continues running. Set `MODEL_IDLE_TIMEOUT_SECONDS=0` to skip cooling. A positive timeout applies to idle processes even at the `MIN_WORKERS` floor. Include the contexts in your memory budget. Explicit downsizing, draining or VRAM pressure can still remove a process immediately.

For example, keep one process running, release idle weights after 30 seconds, and retire extra processes after five minutes.

```dotenv
AUTO_SCALING=true
MIN_WORKERS=1
MODEL_IDLE_TIMEOUT_SECONDS=30
SCALE_DOWN_THRESHOLD=5
```

Cooling releases graph captures, keeps pinned weights and uses the configured `MODEL_CPU_CACHE_MB` for eligible weights. Remaining unpinned models are evicted. A later request can restore weights in the same process. Set `WORKER_CUDA_WARMUP=true` to initialize PyTorch CUDA and reusable streams during process startup. This is disabled by default. It leaves the worker initialized if CUDA is unavailable. A caller that owns an idle worker exclusively can use `await worker.initialize_cuda()` to create the PyTorch context and streams without a model, or `await worker.cool_down()` to release weights.

## Immutable inference weights

[ResNet18](../examples/image_tasks.py) separates a CPU weight provider from an empty module factory. This also works with a checkpoint in Safetensors format. The following example expects a task with version `v1` and a matching state dictionary. It needs NumPy, PyTorch with `load_state_dict(assign=True)` and the optional `safetensors` package.

```python
from gpu_utilizer import gpu_model

def read_weights(ctx):
    from safetensors.torch import load_file

    files = {"v1": "models/encoder-v1.safetensors"}
    return load_file(files[ctx.task.version], device="cpu")

@gpu_model("encoder", memory_mb=2048, weights=read_weights, weights_revision="export-1")
def build(ctx):
    import torch

    with torch.device("meta"):
        return torch.nn.Linear(32768, 16384, bias=False)
```

Use this only for immutable, dense CPU tensors shared by every caller of the registered variant. The module runs in evaluation mode with gradients disabled. Use ordinary loaders for training, mutable state, sparse or quantized tensors and models that require tied storage. Limit version selection to trusted checkpoints. The key includes the factory, `weights_revision`, model name, requested version and precision. Change the revision when the source or layout changes. Never derive shared weights from a job payload or tenant credentials.

The worker fixes `weights_revision` at model registration. The literal version `latest` does not track file changes. For a new checkpoint, change the revision and restart the workers that hold the old registration. Replacing a file in place does not update a running model.

When a handler calls `ctx.model(version="v2", precision="fp16")`, the factory and weight provider see the selected variant in their own context. The handler keeps the original job context. The worker checks that the module accepts the weights before publishing them in the shared cache. If this check fails, the next request can retry the provider.

- **One worker.** With `MODEL_CPU_CACHE_MB` enabled, a process keeps its CPU tensors during inference. The budget counts their backing storage even while a CUDA copy exists. Eviction drops the GPU copy without sending weights back to the CPU. The local LRU can free a host copy while the model remains on the GPU.
- **One node.** Set the same directory and budget for all trusted workers on the host. This mode takes precedence over local mirrors for immutable weights. Each CUDA process still owns its GPU tensors.

```dotenv
MODEL_SHARED_CACHE_MB=16384
MODEL_SHARED_CACHE_DIR=./private-weights
MODEL_STAGING_MB=16
```

Use a private local directory outside the artifact store. The default is `~/.cache/gpu-utilizer/weights`. The first worker publishes raw tensors and a versioned layout atomically. Concurrent readers and replacement workers reuse read-only `mmap` pages. Local files persist across restarts. The OS may reclaim pages under pressure. Linux deployments can use a suitably sized `tmpfs`. The shared limit covers published files including metadata. Allow extra RAM for cold loading and two reusable pinned buffers per process, **16 MiB total** by default. Zero staging uses synchronous transfers.

The LRU skips active readers. Workers can keep up to eight mappings open for one second after the last upload. An oversized variant or a full cache with no evictable space falls back to one uncached upload. The next request can reload from the provider. The worker reports `weight_source` as `local`, `shared` or `uncached` in model events. A host hit counts toward `model_restore_time`. For immutable weights, `ctx.models.offload(name)` returns `None` and `ctx.model()` restores the module. `evict` removes the worker's entry and leaves the shared files available.

Allow temporary disk space for the incoming weights. The cache writes a complete replacement before evicting other files. If the writer exits between publication and cleanup, the next cache startup or publication rechecks the budget.

A 64-bit checksum (the first eight bytes of SHA-256) covers the variant identifier, metadata length, metadata and weights. The worker verifies the staging file before publication and checks mapped bytes on acquisition, reuse and completion of a shared upload or streamed forward. This adds full reads of the mapped weights. Entries with invalid lengths, missing checksums or damaged contents require a trusted reload. A change detected during use fails that attempt. Keep the directory private. Anyone able to rewrite the cache can also recompute its checksum.

## Layer streaming

Use this opt-in path when a full model would displace other useful weights. Every forward uploads weights again. A small input can finish a layer before the next transfer starts. Keep the default full residency for a model that fits comfortably and runs often.

[The ResNet18 example](../examples/image_tasks.py) keeps residual stages intact and inserts the flatten operation before the classifier. Its worker settings for a 40 MiB weight window are shown below.

```dotenv
MODEL_SHARED_CACHE_MB=128
MODEL_STAGING_MB=16
GPU_IMAGE_STREAM_WINDOW_MB=40
GPU_IMAGE_STREAM_BLOCK_MB=0
```

For another model, register a plain PyTorch `nn.Sequential` on the meta device and a CPU provider returning its exact state dictionary, including persistent buffers. This six-layer example needs a provider returning six FP32 matrices named `0.weight` through `5.weight`. Use `ctx.model()(inputs)` with one tensor on the worker device.

```python
@gpu_model(
    "encoder", memory_mb=96, weights=read_weights, weights_revision="r1",
    stream_window_mb=32, stream_block_mb=0,
)
def build(ctx):
    import torch
    from torch import nn

    with torch.device("meta"):
        return nn.Sequential(*(nn.Linear(2048, 2048, bias=False) for _ in range(6)))
```

- `memory_mb` describes the complete weights. Admission reserves `stream_window_mb` on every forward. Leave the handler and job weight estimates unset or set them to the window. Higher explicit floors still apply. Budget activations and kernel workspaces separately.
- A direct child is indivisible and at least two children must have weights. The worker overlaps the next upload with the current compute on a separate CUDA stream. It waits when the pair would exceed the window and rejects a single oversized layer. Split that layer explicitly or increase the window.
- A positive `stream_block_mb` sets the target group size. Zero uses real forwards on this worker, skips the first timing and compares median latency over three samples per power of two from 1 to 64 MiB within the window. The selection is specific to input shape, dtype and device. An individual layer may be larger than the target. No extra inference requests are issued.
- Enable the shared or process-local CPU cache with room for the full state. Use immutable, independent weights and stateless layers with one tensor input and output. Tied weights, non-persistent buffers, training and CUDA graph replay are excluded. The optional streaming path needs PyTorch with `torch.func.functional_call`.
- Check the placement dashboard or `devices[].models[].streaming` in the [cluster overview](cluster.md#replica-registry). Compare `peak_weight_bytes`, `transfer_ms`, `compute_ms`, `overlap_ms`, `elapsed_ms` and `serial_fallbacks`. CUDA events measure overlapping intervals. End-to-end time also includes host preparation and synchronization.

## NVIDIA MPS on Linux

MPS lets processes share compute resources on one GPU concurrently. Use at least two active workers to test it. The operator manages the daemon separately using [NVIDIA's instructions](https://docs.nvidia.com/deploy/mps/latest/common-tasks.html). The agent connects as a client and never starts or stops the shared server.

| `MPS_MODE` | Worker behavior |
| --- | --- |
| `inherit` | Default. Keep the CUDA environment and skip the probe. Status is `unchecked`. |
| `auto` | Probe MPS. If the check cannot confirm availability, log a warning and start normally with status `unavailable`. |
| `required` | Abort startup if MPS is unavailable, including on Windows or when a required driver function is missing. |

This Linux example assumes a running daemon and shared connection directory.

```bash
export MPS_MODE=required
export MPS_PIPE_DIRECTORY=/tmp/nvidia-mps
export MPS_ACTIVE_THREAD_PERCENTAGE=50
export MIN_WORKERS=2 MAX_WORKERS=2
gpu-util agent --gpu-ids 0
```

Match the directory used by clients of your daemon. For MPS v3 this can be the server or namespace directory. The percentage caps client compute resources without reserving VRAM. Both parameters are optional. If omitted, [CUDA environment variables](https://docs.nvidia.com/deploy/mps/latest/appendix-environment-variables.html) apply.

Before importing handlers, the worker selects the device by UUID, verifies it against CUDA and queries `CU_DEVICE_ATTRIBUTE_MPS_ENABLED`. Device count or UUID mismatches stop startup even in `auto` mode. A confirmed connection appears as `enabled` in `workers[].worker_config.mps`, contributes to `metrics.mps_workers` and appears in **Workers**.

Forced termination needs access to `nvidia-cuda-mps-control` and the daemon's PID namespace. Before sending a termination signal, the agent tries to stop CUDA work for its PID through MPS v2 or v3 commands. It may still kill the process if the command is unavailable or times out. [NVIDIA warns about risks to other clients](https://docs.nvidia.com/deploy/mps/latest/when-to-use-mps.html). For planned maintenance, choose **Drain** and wait for jobs to finish.
