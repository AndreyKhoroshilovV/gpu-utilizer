# RTX 3070 utilization with a mixed queue

[Русский](benchmark.ru.md)

This benchmark used three pretrained models, a local Redis instance and one NVIDIA GeForce RTX 3070 with 8 GiB of VRAM. Consider throughput, wait time and memory together when tuning the service. In the longer test with batches of eight, one warm process handled almost twice as many jobs per second as two FIFO processes despite lower average GPU utilization in NVML.

## What the benchmark measures

Windows, driver 610.88, Python 3.11.14, PyTorch 2.16.0+cu132, torchvision 0.29.2+cu132, Transformers 5.27.1 and Redis 8.12.2 on the same host. All models ran on CUDA in FP16.

Each round submits one job per model in a fixed order.

1. [ResNet-18](https://download.pytorch.org/models/resnet18-f37072fd.pth) receives a 3 × 224 × 224 tensor.
2. The [PyTorch super-resolution model](https://docs.pytorch.org/pytorch_sphinx_theme/advanced/super_resolution_with_caffe2.html) upscales a single 192 × 192 channel by a factor of three.
3. [Whisper Tiny](https://huggingface.co/openai/whisper-tiny/tree/main) processes an 80 × 3000 tensor. Only the encoder runs, without text decoding.

Each worker generates synthetic inputs on the CPU using the job number and a fixed seed. Timing includes preparation, transfer to the GPU, the forward pass, calculation and return of the output RMS and acknowledgment in Redis. The [handler](../scripts/bench_handlers.py) sends neither source images nor full output tensors over the network. The benchmark checks weights against SHA-256 digests and reads the eight super-resolution weight buffers only if the checksum matches. All eight buffers matched the PyTorch 2.6 loader output bit for bit.

Before timing starts, each model runs once on every existing process. A separate column shows warm-up time. All jobs enter the queue before the timer starts. A new process in `auto` starts during measurement. The `serial` mode uses the same worker process through direct IPC calls, skipping Redis claims and acknowledgments.

* Throughput equals completed jobs divided by time to the last acknowledgment. In `serial`, completion means the result has returned.
* p50 and p95 start at the common time when processing begins on the queued backlog. They include time spent waiting for earlier jobs. Measuring single HTTP request latency under steady load requires a separate test.
* The benchmark polls NVML roughly every 50 ms. Average utilization and peak observed VRAM usage cover the entire GPU, including the desktop. Background activity and the driver's averaging window can affect short runs. `gpu_seconds` sums intervals between CUDA Events in worker processes. These intervals can include waits and overlap across processes.
* The script checks the ID, model, status and a finite positive RMS for each result. It compares RMS against the first mode on the command line, `serial` in these reports. Tolerances are 2% relative or 0.001 absolute error. This checks the consistency of batched results. Recognition quality was outside the scope of this test.

## 384 jobs per mode

| Mode | Jobs/s | p50, ms | p95, ms | NVML, % | Used, MiB | Warm-up, s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `serial` | 127.91 | 1479.51 | 2852.72 | 27.25 | 2138 | 11.594 |
| `fifo2` | 153.69 | 1265.82 | 2387.85 | 30.63 | 2405 | 23.04 |
| `poll100` | 9.4 | 20481.23 | 38751.52 | 20.22 | 2166 | 11.523 |
| `event` | 96.68 | 2079.39 | 3793.9 | 20.65 | 2109 | 11.748 |
| `batch` | 41.49 | 4430.42 | 8761.13 | 20.11 | 2220 | 11.705 |
| `resident` | 236.76 | 872.09 | 1560.1 | 21.73 | 2265 | 11.299 |
| `auto` | 289.33 | 693.95 | 1273.43 | 24.3 | 2237 | 12.244 |

[Raw data](benchmark-python311.json). One run per mode. Values vary between runs.

* `serial` runs requests sequentially. In `fifo2`, two warm processes each take one job at a time from Redis.
* `poll100` simulates a limit of one request per 100 ms on a single process. This shows how the polling interval affects throughput.
* `event` runs the full scheduler with one process and no batching. For small requests, resource checks, claims and acknowledgments account for a noticeable share of elapsed time.
* `batch` collects up to eight jobs and unloads the model after every batch. Processing 48 batches required 48 weight loads. In `resident`, the same 48 batches used the warm cache without additional loads.
* `auto` starts with one warm process and can add a second. A short burst may end before the new process finishes loading the model.

## 1,536 jobs per mode with batches of up to eight

| Mode | Jobs/s | p50, ms | p95, ms | NVML, % | Used, MiB | Warm-up, s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `serial` | 128.83 | 5928.37 | 11302.24 | 33.03 | 2097 | 11.075 |
| `fifo2` | 150.64 | 5156.97 | 9756.65 | 36.19 | 2349 | 22.801 |
| `event` | 99.61 | 7460.08 | 14617.29 | 31.71 | 2098 | 11.352 |
| `resident` | 297.65 | 2616.17 | 4920.39 | 29.49 | 2261 | 11.223 |
| `auto` | 282.58 | 2640.07 | 5064.38 | 30.23 | 2564 | 11.323 |

[Raw data by process](benchmark-python311-steady.json). With autoscaling, the first process handled 1,528 jobs and the second handled eight. One warm process with batching achieved 297.65 jobs/s compared with 150.64 for two FIFO processes.

## 1,536 jobs with CPU preparation of the next microbatch

The scheduler dispatches up to 16 compatible jobs at a time. The worker splits the list into microbatches of up to eight. A separate thread prepares the second microbatch while the first is running. `pair` uses two warm processes with separate copies of the models.

| Mode | Jobs/s | p50, ms | p95, ms | NVML, % | Used, MiB | Warm-up, s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `serial` | 135.94 | 5699.23 | 10760.33 | 33.11 | 2129 | 11.383 |
| `resident` | 367.68 | 2226.06 | 3995.58 | 37.81 | 2293 | 11.337 |
| `pair` | 570.83 | 1359.65 | 2552.42 | 50.78 | 2768 | 22.802 |

[Raw data](benchmark-python311-pipeline.json). The two warm processes handled 624 and 912 jobs. Several factors changed from the previous table, including dispatch size, Redis request count and CPU/GPU overlap. To isolate the effect of overlap, vary only `--microbatch-size`.

## Choosing a process count for one GPU

We tested fixed pools of three and four warm processes with the same 1,536 jobs and 16/8 settings. In the [control run with model evictions](benchmark-python311-scaling.json), three processes achieved 752.08 jobs/s. With four processes, the scheduler reloaded models 32 times and throughput fell to 383.48 jobs/s. When the largest batch did not fit in memory, the scheduler evicted another model even when a smaller group would have fit.

Under memory pressure the scheduler first reduces the batch size and accounts for temporary reservations on a busy GPU. The [run with this strategy](benchmark-python311-admission.json) required no additional weight loads after warm-up.

| Mode | Jobs/s | p50, ms | p95, ms | NVML, % | Used, MiB | Warm-up, s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `serial` | 133.54 | 5763.92 | 10947.37 | 32.91 | 2152 | 11.306 |
| `fixed3` | 789.96 | 996.39 | 1843.24 | 66.92 | 3171 | 33.987 |
| `fixed4` | 720.89 | 927.3 | 2024.8 | 54.47 | 3760 | 45.861 |

In `fixed3` each process handled 512 jobs. The queue drained in 1.94 s after 33.99 s of warm-up. Adding a fourth process increased dispatches from 96 to 124 and reduced the average batch from 16 to 12.4 jobs. Throughput fell by 8.7%. These measurements describe a prefilled queue on this machine. A sustained stream may produce different utilization.

For a similar mix of small models on this GPU, start with `AUTO_SCALING=false`, `MAX_WORKERS=3` and handler settings `max_batch_size=16` and `microbatch_size=8`. For larger models, start with one process and check whether extra weight copies fit alongside activations. You can set `MODEL_WARMUP` for local `@gpu_model` loaders. The benchmark warm-up also includes a separate forward pass.

## Reproducing the benchmark

Run the commands in PowerShell from the project root. Use a compatible NVIDIA GPU and a separate Redis database. Without `--redis-url` the benchmark uses fakeredis from the dev group. Each mode allocates its own key prefix and cleans it up on completion.

```powershell
uv sync --locked --extra benchmark
$redis = 'redis://127.0.0.1:6379/15'
uv run --no-sync python -m scripts.gpu_benchmark --download-only
uv run --no-sync python -m scripts.gpu_benchmark --rounds 128 --redis-url $redis --output .bench-cache/short.json
uv run --no-sync python -m scripts.gpu_benchmark --rounds 512 --modes serial fifo2 event resident auto --redis-url $redis --output .bench-cache/steady.json
uv run --no-sync python -m scripts.gpu_benchmark --rounds 512 --batch-size 16 --microbatch-size 8 --modes serial resident pair --redis-url $redis --output .bench-cache/pipeline.json
uv run --no-sync python -m scripts.gpu_benchmark --rounds 512 --batch-size 16 --microbatch-size 8 --modes serial fixed3 fixed4 --redis-url $redis --output .bench-cache/scaling.json
```

`--gpu 0` selects the device. For a single model, use a filter such as `--models whisper`. The benchmark caches weights in `.bench-cache` and reuses them when available. `--download` combines download and execution.

After obtaining the weights, run the following end-to-end check of HTTP, Redis and PNG classification on the GPU.

```powershell
$env:GPU_UTILIZER_TEST_REDIS_URL = $redis
$env:GPU_UTILIZER_TEST_CUDA = '1'
uv run --no-sync python -m pytest
```

## Tuning the process count on an RTX 3070

In `tune` mode, the scheduler started with one process and received 6,144 jobs for ResNet-18, super-resolution and the Whisper Tiny encoder. The limit was four processes with a batch size of 16 and microbatch size of 8. See the [decision log, telemetry and run settings](benchmark-autotune.json).

| Processes | First window, jobs/s | Decision |
|---:|---:|---|
| 1 | 267 | Try 2 |
| 2 | 440 | Try 3 |
| 3 | 559 | Try 4 |
| 4 | 543 | Return to 3 |

The run finished with three processes at 663 jobs/s in the last window. Each configuration's first window is short. It helps select a process count for this mix, but other workloads may have different optima.

The benchmark pauses new placements while each additional replica warms up so every candidate still has work to do. The first process took 11.35 s to warm up before timing. Of the 43.67 s of processing time, 33.52 s went to starting and warming up the other processes. Including these costs, throughput was 141 jobs/s and average GPU utilization was 23.14%. For short workloads, warm-up costs can exceed the gains from parallelism.

```powershell
uv run --no-sync python -m scripts.gpu_benchmark --modes tune --models resnet18 superres whisper --rounds 2048 --batch-size 16 --microbatch-size 8 --redis-url redis://127.0.0.1:6379/15 --output docs/benchmark-autotune.json
```

### Testing automatic tuning under sustained traffic

In a [separate 90-second run](load-adaptive.json), the standard scheduler continued dispatching jobs while new processes started. The first process warmed up before submissions began. The others started as the pool grew. The stream alternated between ResNet-18, 3× super-resolution and the Whisper Tiny encoder. Up to 512 jobs were running or pending at a time.

The pool grew from one to four processes. Three processes delivered 438 jobs/s in the window that triggered the fourth process. The first recorded window after the fourth process warmed up showed 511 jobs/s. This run had no rollback. The windows are short and the result applies to this stream. It does not establish four processes as optimal for every workload.

The benchmark completed 39,232 jobs in 90.53 s, including time to drain accepted jobs. Average throughput was 433.34 jobs/s. P95 from the start of page submission to recording the response was 1,465 ms. NVML samples averaged 52.64% utilization and peak memory usage reached 3,671 MiB across the entire GPU. There were no OOMs or crash restarts.

```powershell
python -m scripts.load_benchmark --scenario stream --seconds 90 --workers 4 --adaptive --page 64 --window 8 --output docs/load-adaptive.json
```

## Testing the SDK over HTTP and gRPC

The SDK reads results in groups over both transports. A single shared server with three warm processes ran identical inputs in HTTP, gRPC, gRPC, HTTP order. The table shows two-run averages for 1,536 jobs per run. See the [batched read measurements](benchmark-sdk-batched.json).

| SDK transport | Submission and execution, s | Read completed group, s | Total, s | Jobs/s |
|---|---:|---:|---:|---:|
| HTTP | 2.339 | 0.306 | 2.645 | 581 |
| gRPC | 2.402 | 0.332 | 2.734 | 563 |

Sequential result retrieval was the main bottleneck. With the same batching behavior, the difference between transports was small relative to variation between the two runs. The SDK defaults to gRPC and supports server streaming while waiting for results.

### Control measurement with individual HTTP reads

One server with both transports, Redis and three warm processes ran on a single RTX 3070. Each run processed 1,536 jobs using the same three models and synthetic inputs. The maximum batch size was 16 and the microbatch size was eight. The run order was HTTP, gRPC, gRPC, HTTP. The script checked response completeness, model order and numerical agreement. The table shows two-run averages per transport. See the [raw data](benchmark-sdk.json).

| SDK transport | Submission and execution, s | Read completed group, s | Total, s | Jobs/s |
|---|---:|---:|---:|---:|
| HTTP | 2.322 | 3.432 | 5.754 | 267 |
| gRPC | 2.363 | 0.386 | 2.749 | 559 |

Batch submission overlaps with execution. To isolate retrieval costs, the script calls `group.get()` only after all jobs finish. Both transports use batched writes to Redis. In this control run, the HTTP client requested each result separately. The gRPC client reads groups of 256 IDs through `WatchResults`, and the server fetches results from Redis in batches.

In this scenario, group retrieval was 8.9 times faster and end-to-end throughput increased by a factor of 2.1. The gains came from how the SDK retrieved data. Execution time before reading results was nearly identical. Average GPU utilization during processing was 61.5% for HTTP and 57.8% for gRPC. These short runs showed no improvement in GPU utilization.

To repeat the test, use a separate Redis database and prepared weights as described above. Add `--download` if you have yet to download the weights.

```powershell
uv sync --locked --extra benchmark
uv run --no-sync python -m scripts.sdk_benchmark --redis-url redis://127.0.0.1:6379/15 --rounds 512 --repeats 2 --output docs/benchmark-sdk-batched.json
```

## Measurements with PyTorch 2.6 and CUDA 12.4

The [384-job Redis run](benchmark-final.json) and [1,536-job Redis run](benchmark-steady.json) used PyTorch 2.6 and CUDA 12.4. Short diagnostic runs are available for [fakeredis](benchmark-rtx3070.json) and [Redis](benchmark-redis-rtx3070.json). All tables above use Python 3.11.
