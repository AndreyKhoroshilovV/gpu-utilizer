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

## Tune concurrency

1. Enable batching on the handler with `max_batch_size` or `batch_size="auto"`. Each task also has `max_batch_size` and `max_batch_wait_ms` limits. For batches above 32, raise the limit on both the handler and the task. Batches are capped at 1,024 compatible requests and constrained by VRAM, concurrency limits and the execution profile. The queue stops waiting if a member would miss its deadline. It checks each deadline again after reserving resources and before dispatch.
2. For independent PyTorch calls in `inference` mode set `transfer=True`, `cuda_streams=2` and a suitable `microbatch_size`. By default the worker divides maximum batch size by stream count, rounding up. CPU preparation must return dense tensors with identical shape and dtype and no gradients. Treat weights as read-only. Return one CUDA tensor per input. Defer `.item()` or `.cpu()` to `finalize`. Synchronizing inside the handler can eliminate overlap.
3. Start with one process. Compare throughput, p95 and peak memory at `cuda_streams=1` and `2`. With multiple streams `ctx.parallel_inference` is true and `ctx.cuda_graph` calls the model directly to avoid concurrent writes to graph buffers. Training and single-part batches run sequentially. Summed CUDA durations across streams can exceed wall time.
4. To tune process count, enable `AUTO_SCALING=true` and `ADAPTIVE_SCHEDULING=true` and raise `MAX_WORKERS`. Each process owns its weights. The tuner reassesses throughput and latency when the workload mix changes. Under VRAM pressure the agent can remove an idle replica between probes while preserving `MIN_WORKERS` and the last replica on each device. Inspect state and decision reasons at `metrics.scheduling[agent_id].devices[gpu_id]`.
5. Declare weight sizes with `@gpu_model(memory_mb=...)`. Under memory pressure the worker releases graphs first, then selects infrequently used or inexpensive-to-reload models. With `MODEL_CPU_CACHE_MB` enabled, eligible weights with `.to(device)` move to host RAM. The least recently used copy leaves a full cache first. Pinning prevents automatic eviction. The model key includes version and precision. Limits use declared MiB **per process**. Allow headroom for the allocator, intermediate tensors and temporary copies. A zero CPU budget disables automatic offload. Manual `offload` remains available.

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
