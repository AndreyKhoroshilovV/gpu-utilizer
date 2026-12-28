# Single-job latency

[Русский](latency.ru.md)

On Windows with CPython 3.11.14 and an RTX 3070, a higher-resolution batching timer reduced median end-to-end ResNet-18 latency from **26.23 to 20.39 ms**. This experiment kept only one job in the queue at a time. Use the [separate load benchmark](load.md) to measure sustained throughput.

[Raw measurements and dependency versions](latency.json) · [Script](../scripts/latency_benchmark.py) · [mypyc evaluation](mypyc.md)

## Comparing two runs

You need the source tree, uv and a local `redis-server` on PATH. The benchmark starts a private password-protected Redis instance, a loopback server and one child process. The client submits the next job only after the previous response arrives. The `submit_and_wait` timer includes gRPC, queue operations, IPC, execution and result retrieval. Job creation, response validation and warm-up fall outside the timer. The p50 is the median. The p95 and p99 are the values at one-based positions ⌈0.95 × N⌉ and ⌈0.99 × N⌉ in the sorted sample.

First record a CPU baseline. Run the second command on the same idle host to compare against the baseline.

```shell
uv run --locked python -m scripts.latency_benchmark --raw --output before.json
uv run --locked python -m scripts.latency_benchmark --raw --baseline before.json --max-regression-pct 10 --output after.json
```

The benchmark compares `config` and `environment`, including Python, JIT mode, Redis and library versions. If any of the three metrics exceeds the threshold, the benchmark saves a report with `comparison.regressions` and exits with code 1. The 10% threshold is an example. Repeat runs to measure natural variation on your machine. To compare interpreters, save independent reports without `--baseline`.

For GPU measurements, prepare the [weights and PyTorch environment](load.md#setup). You need an idle GPU with NVML available. The built-in handler uses FP16, verified weights and synthetic tensors. The benchmark checks each response's ID, status, output shape and RMS consistency for repeated inputs.

```shell
uv run --no-sync python -m scripts.latency_benchmark --model resnet18 --jobs 300 --warmup 24 --batch-wait-ms 5 --raw --output resnet.json
```

To measure throughput on the same worker, add `--burst-jobs 1024`. The job count must be a positive multiple of 256. After the single requests, the benchmark warms up with one group of 256 jobs and sends four more groups in sequence. Each group timer starts before `submit_batch` and stops after `wait_for_results` returns all results. The benchmark divides the measured job count by the sum of those intervals. Client group size and model batch size differ. ResNet-18 handles up to eight inputs per call.

The report stores group durations in `burst.group_seconds` and overall throughput in `burst.jobs_per_second`. A separate job queries the worker after timing ends. The `worker` section records the GPU, CUDA version, peak PyTorch tensor memory, loaded extensions and JIT status. The `--baseline` comparison checks single-request latencies only.

## Scheduler timing on the RTX 3070

The [scheduler](../gpu_utilizer/core/scheduler.py) measures the batch collection window with `time.perf_counter()`. On this host, `time.monotonic()` had a resolution of 15.625 ms in Python 3.11.14 and 3.12.12. When the loop woke after 3 ms, the clock could still show the same time and the scheduler would wait again. Absolute job deadlines use the system clock.

A separate comparison ran 300 rounds in one process after 24 warm-up requests. Each round sent the same input in all three modes in random order (`Random(9327)`, input `i % 12`). Two modes differed only in the clock inside `_batch_delay`. With a 5 ms limit, the scheduler chose a 3 ms window in all 300 trials of each timed mode. The wait interval ran from the first decision to wait until the decision to dispatch the batch. The `clock_comparison` section in the JSON contains both series.

| Mode | Batch wait p50 / p95, ms | Request p50, ms | p95, ms | p99, ms |
|---|---:|---:|---:|---:|
| `monotonic` | 8.64 / 14.83 | 26.23 | 33.92 | 35.74 |
| `perf_counter` | 3.09 / 3.19 | 20.39 | 24.85 | 26.25 |
| `--batch-wait-ms 0` | disabled | 17.92 | 21.88 | 23.55 |

Median request latency fell by 22.3%, p95 by 26.7% and p99 by 26.6%. A zero window speeds up single requests but gives the scheduler fewer opportunities to form batches under load. A separate CLI run with `perf_counter` measured 19.32 / 23.58 / 24.81 ms. This series appears under `resnet_cli`.

## Python and CinderX

We measured queue overhead with the `numbers.square` CPU handler and Redis 8.12.2 on the same host. We ran the table rows from top to bottom and then in reverse. Each run used a fresh process with 1,100 warm-up jobs and 400 measured requests. The percentiles below cover 800 requests per configuration. See `cpu.runtimes` for individual runs.

| CPython | p50, ms | p95, ms | p99, ms |
|---|---:|---:|---:|
| 3.11.14 | 8.56 | 12.54 | 14.31 |
| 3.13.18 | 9.06 | 17.10 | 23.41 |
| 3.14.11 | 7.91 | 17.47 | 23.41 |
| 3.14.11 with CinderX 2026.12.21.0 | 8.90 | 20.34 | 23.55 |

With `GPU_UTILIZER_CINDERX` unset, `--cinderx` enables automatic JIT compilation only in the shared client and server process. Both runs compiled 420 functions, including 119 from `gpu_utilizer`. Latency showed no improvement over the same CPython 3.14.11 without JIT. Variation was visible even without JIT. For example, the two 3.11 runs had medians of 9.97 and 7.90 ms. These results cannot identify a single best Python version for all workloads. See the [separate CUDA comparison](native.md#cuda-on-the-rtx-3070) for CPython 3.14.11. This experiment did not cover multiple workers with CinderX and CUDA on Python 3.12 or 3.13.

To reproduce the test, replace the Python version in the first command. Use a uv version that supports the selected interpreter or provide the path to an installed Python. The second command requires a compatible CinderX build. The experiment stops if JIT is unavailable.

```shell
uv run --isolated --locked --no-dev --python 3.14.11 python -m scripts.latency_benchmark --warmup 1100 --jobs 400 --raw --output plain.json
uv run --isolated --locked --no-dev --python 3.14.11 --group cinderx python -m scripts.latency_benchmark --cinderx --warmup 1100 --jobs 400 --raw --output jit.json
```

For [hybrid mode](native.md), install the native wheel and run the benchmark from a separate directory containing copies of `scripts` and `examples` without the `gpu_utilizer` directory. To enable JIT in the child worker as well, set `GPU_UTILIZER_CINDERX=required` before starting Python. Check `environment.mypyc_modules` and `environment.cinderx.scope` in the report. The `cinderx` counters cover the shared client and server process. Use `--burst-jobs` and inspect `worker.mypyc_modules` and `worker.cinderx` to verify the child process.

## Where time goes under load

```shell
uv run --no-sync python -m scripts.load_benchmark --scenario stream --model resnet18 --workers 1 --window 2 --page 16 --seconds 6 --cpu-threads 1 --profile --output profile.json
```

The benchmark completed 2,096 jobs in 131 batches over 6.08 s. This scenario uses the queue directly. The [profile](load.md#batch-profiling) under `load` gives per-operation durations. Redis timings include transport and resumption in asyncio. Data preparation, IPC, CPU and CUDA work may overlap.

| Operation | Unit | p50, ms | p95, ms |
|---|---|---:|---:|
| Encode input or result | object | 0.0038 | 0.0116 |
| Prepare submission arguments | job | 0.0294 | 0.0672 |
| Claim jobs in Redis | group | 4.20 | 5.22 |
| Send request to worker | batch | 4.44 | 5.70 |
| Prepare input on CPU | batch | 20.37 | 24.20 |
| Process on GPU | batch | 12.53 | 17.99 |
| Receive worker response | batch | 0.57 | 1.03 |
| Acknowledge in Redis | group | 4.47 | 5.65 |

For jobs without an idempotency key, `_submission_args` skips a second conversion of the model to a dictionary. In 16 paired runs of 1,000 calls each, the median of the mean times fell from 24.53 to 18.91 µs for a simple job and from 24.99 to 19.53 µs for a job with a handler. Duplicate detection requires the full field set. Times there were nearly identical (55.07 and 55.53 µs). This isolated Python measurement is under `submission`. The [mypyc experiment](mypyc.md) also shows microsecond-scale gains. A standard service installation requires neither CinderX nor a C compiler.
