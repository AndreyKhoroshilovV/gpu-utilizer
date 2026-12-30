# Load testing

[Русский](load.ru.md) · [Queue overhead and multi-agent tests](queue-measurements.md) · [Recovery](recovery.md)

`python -m scripts.load_benchmark` starts a private Redis instance, the scheduler and a process pool on one GPU. It measures the path from batch submission through QueueManager to reading results from Redis. For client measurements over HTTP and gRPC, use the [separate SDK benchmark](benchmark.md). For BiRefNet, Real-ESRGAN, full Whisper transcription and Stable Diffusion, see [external model setup](external-models.md).

[Four models and manual batching](#four-models-with-manual-batching) · [Comparing queues](#comparing-queues) · [Parallel input preparation](#parallel-input-preparation) · [Triton and Ray Serve](#triton-and-ray-serve) · [More weights than VRAM](#more-weights-than-vram)

## Setup

Use an idle GPU. The benchmark's isolated Redis instance cannot see GPU locks held by other installations. Put `redis-server` on PATH. On Windows the benchmark also checks `.bench-cache/redis-test/Redis-8.12.2-Windows-x64-msys2/redis-server.exe`. Redis listens on a random port on `127.0.0.1` only, uses a random password and writes to a temporary directory. The benchmark accepts no Redis URL. On exit it stops only its own child process.

For the built-in models, install the dependencies and check local weights. The second command downloads public reference weights to `.bench-cache` if needed. All `load_benchmark` runs use local weights and check their SHA-256 digests.

```powershell
uv sync --locked --extra benchmark
uv run --no-sync python -m scripts.gpu_benchmark --download-only
```

Run Python in this environment from the repository root. Without `--model`, jobs cycle through ResNet-18, a 3× super-resolution network and the Whisper Tiny encoder in FP16. By default, fixed random seeds determine the input tensors. Each process warms up the built-in models first.

## Bursts and sustained load

```powershell
python -m scripts.load_benchmark --scenario burst --jobs 10000 --page 128 --model resnet18 --model superres --workers 2 --output burst.json
python -m scripts.load_benchmark --scenario stream --seconds 1800 --workers 3 --page 64 --window 4 --output soak.json
python -m scripts.load_benchmark --scenario stream --seconds 3600 --rate 100 --workers 2 --page 10 --window 8 --output hour.json
python -m scripts.load_benchmark --scenario stream --seconds 90 --workers 4 --adaptive --page 64 --window 8 --output adaptive.json
```

The pool size is fixed unless you pass `--adaptive`. With this flag, `--workers` sets a ceiling for the standard scheduler. It starts with one process and keeps assigning work while the others start. `worker_queue.timeline` records snapshots on decision changes and every five seconds. Polling can miss short windows. `final_tuning` records the last decision. For a controlled comparison that pauses dispatch during warm-up, use [tune mode](benchmark.md).

In `burst` mode, submit up to 10,000 jobs with up to 128 pages in flight. In `stream` mode, the benchmark submits jobs for `--seconds` and then waits for accepted jobs to finish. `--rate` sets the target jobs per second. At zero, only the window limits submissions. `--page` sets the page size from 1 to 256 and `--window` sets the number of pages in flight. If execution falls behind, the producer waits for space. For heavy models, increase `--timeout` and reduce the page size.

Once per minute, the benchmark prints the result count, ready queue depth and latest readings for GPU utilization and VRAM usage. Utilization is a point-in-time reading. The benchmark does not calculate a one-minute average.

## Batch profiling

Run these commands sequentially on the same GPU to compare the two modes. Both use three warm processes. To test ResNet-18 alone, add `--model resnet18` to both commands.

```powershell
python -m scripts.load_benchmark --scenario stream --seconds 16 --workers 3 --page 64 --window 8 --profile --output default.json
python -m scripts.load_benchmark --scenario stream --seconds 16 --workers 3 --page 64 --window 8 --profile --cpu-threads 1 --output single-thread.json
```

The `profile` report uses milliseconds. Counts and averages cover the full run. Each operation's p50, p95 and p99 use the latest 8,192 measurements. After sorting, the benchmark takes the value at one-based position ⌈p × N⌉. Built-in models warm up before collection starts. With autoscaling, startup of additional processes falls within the measurement period.

| Field in `profile.batch_ms` | Per-batch measurement |
|---|---|
| `cuda_batch_gap` | CUDA Event time from the end of one handler call to the start of the next in the same process. Excludes the first batch and gaps across restarts. Other processes may use the GPU during this interval. |
| `cuda_batch_span`, `gpu` | Time from the first to the last processing event and the sum of microbatch processing intervals, respectively. These intervals may include CPU delays in launching kernels. |
| `cpu_prepare`, `cpu_staging` | CPU input preparation and the staging portion of that time. Staging includes buffer allocation or reuse and tensor assembly. |
| `transfer` | CPU → GPU input transfer time measured with CUDA Events when `transfer=True`. Excludes copies inside custom handlers. |
| `ipc_request`, `ipc_response` | Time from the start of the exchange in the parent to receipt of the decoded request in the child, and from completion to return to the parent loop. Includes serialization and thread waits. |
| `roundtrip`, `child` | Full round trip including execution, and the portion spent inside the child process. |
| `redispatch_gap` | Time from result receipt to the next dispatch to the same process. Includes committing results, waiting for work, selecting and claiming new jobs. |

`profile.queue_ms` measures queue methods. `submit` and `read` cover a page of jobs, `peek` reads candidates, and `claim` and `commit` claim and acknowledge a group. Timing includes encoding, Redis and asyncio scheduling. The [ResNet-18 example](latency.md#where-time-goes-under-load) shows how to break down costs inside these methods.

- `profile.redis_ms` measures a Lua script or a single pipeline of commands from request to response. `peek` reads candidates, `claim` claims jobs and `transition` changes their state. The times include network and asyncio waits. See `redis.evalsha.usec_per_call` for server time per command in microseconds.
- `profile.serialization_ms` measures encoding and decoding of a single object (`encode` and `decode`). `submission` includes all argument preparation for one job, including ID creation, validation and metadata serialization.

Queue method times already include these measurements. Worker operations, CPU and GPU work can overlap, so adding every duration would double-count time.

The benchmark option `--cpu-threads N` and agent setting `WORKER_CPU_THREADS=N` set `OMP_NUM_THREADS` and `MKL_NUM_THREADS` in the child before importing handlers. Omitting the option preserves the environment. These settings affect internal library parallelism. Worker count, batch sizes and preparation thread count stay the same. For CPU-intensive processing, also test 2 and 4.

### Aggregate CUDA activity

To identify periods when none of the measured workers ran kernels, run a separate test with PyTorch and CUPTI event collection. `--cuda-trace` works in `stream` mode with built-in models and a fixed process count.

```powershell
python -m scripts.load_benchmark --scenario stream --seconds 15 --workers 3 --page 64 --window 8 --profile --cuda-trace --cpu-threads 1 --output cuda-trace.json
```

Each child process starts recording before the 32nd microbatch handler call and stops after the 192nd. `cuda_trace.trace_window_s` covers the intersection of the recording windows across all processes. Increase `--seconds` if recording did not finish. Raw files go into a temporary directory and are deleted on exit.

For `kernel`, `gpu_memcpy` and `all`, `coverage_pct` is the share of time with at least one operation of the corresponding type active. Overlap across streams and processes counts once. `all` also includes `gpu_memset`. `gap_ge_1ms_pct` measures the share of the window spent in gaps of at least 1 ms. `max_gap_ms` gives the longest gap. This calculation excludes other applications on the GPU. Kernel activity alone cannot tell you how many compute units are busy. Recording and exporting events slows processing, so use separate runs without `--cuda-trace` to compare throughput.

### RTX 3070 results

The [measurement report](load-profile.json) includes 13 short runs with 126,080 verified results and two separate CUDA traces. The test used one RTX 3070 on Windows, PyTorch 2.16.0+cu132 and local Redis. Jobs generated input tensors on the CPU using fixed seeds and ran models in FP16. The mixed workload cycled through ResNet-18, 3× super-resolution and the Whisper Tiny encoder. The window held up to eight pages of 64 jobs each. Timings include draining the queue after submissions stopped.

The first series submitted jobs for 15 seconds with profiling disabled. Its second configuration set `OMP_NUM_THREADS=1` and `MKL_NUM_THREADS=1` in the benchmark process environment. The `--profile` series ran for 16 seconds and applied `--cpu-threads 1` only to child processes. In each table row, the first value uses inherited settings and the second uses one thread.

| Workload | Workers | Jobs/s without profiling | Jobs/s with profiling | Profiled p95, ms | Profiled NVML, % |
|---|---:|---:|---:|---:|---:|
| ResNet-18 | 1 | 280 → 454 | 277 → 441 | 2028 → 1193 | 26.5 → 34.2 |
| ResNet-18 | 3 | 593 → 940 | 662 → 861 | 774 → 660 | 35.3 → 44.3 |
| Three models | 3 | 551 → 772 | 638 → 740 | 802 → 694 | 58.7 → 71.5 |

In the mixed run with three processes, average CPU preparation per batch fell from 18.77 to 12.35 ms. The average gap between CUDA calls in the same process fell from 31.45 to 24.95 ms. With one thread, each batch took 0.73 ms for input copies, 0.98 ms to send the request to the worker and 1.79 ms to receive the response. Claiming and committing a group through the queue took 4.57 and 5.03 ms. Server time averaged 208 µs per command across all `EVALSHA` calls.

In two separate traces with three processes, the share of the common window with active kernels rose from 42.26% to 67.59%. Including memory copies and fills, the share of gaps of at least 1 ms fell from 42.95% to 22.96%. The windows were short at 5.56 and 3.76 s. Profiling adds overhead, batch composition varies and the GPU also drives the desktop. These observations apply to this workload.

Four single-threaded processes achieved 546 jobs/s with p95 of 987 ms in the mixed run. On this machine, a reasonable starting point for another test is three warm processes with one thread each. With real images and audio, measure decoding and input processing again.

## Real inputs and comparisons

```powershell
python -m scripts.load_benchmark --scenario compare --jobs 24 --image photo.jpg --audio audio.wav --output files.json
python -m scripts.load_benchmark --scenario compare --jobs 128 --model resnet18 --triton-url http://127.0.0.1:8000 --triton-model resnet18 --triton-input input --triton-output output
```

Both vision models use the same image file. Supply uncompressed PCM16 WAV for Whisper. The benchmark takes the first 30 seconds, mixes channels to mono, resamples to 16 kHz and computes features. It reuses one file of each type throughout the run. The benchmark stores files as artifacts and passes references to workers. Models without an input path use synthetic data.

After the queue stops, `compare` warms up the same models and replays the same inputs through standard PyTorch sequentially, one per call. Timing includes preparation and retrieval of the output on the CPU. The queue also reads artifacts and batches compatible jobs. The figures compare complete execution modes. Validation checks shapes, finite values and output RMS agreement with tolerances of 2% and 0.001. This check cannot guarantee element-wise equality.

With an explicit `--triton-url`, the benchmark also sends prepared input tensors to the specified server. Use a Triton HTTP V2 compatible endpoint with binary tensors, one FP16 input and one FP16 or FP32 output with the same shape as the corresponding model's output. The server must have equivalent weights and the same axis order. The server model name defaults to `--model`. The `--triton-model` override applies to a single model. Warm-up and comparison run sequentially with batch size 1.

For a custom module, pass `--handler-module`, `--handler`, a single `--model`, `--weights` and `--input` in `burst` or `stream` mode. The worker receives the weights directory in `GPU_BENCH_WEIGHTS` and the selected precision in `ctx.task.tags["precision"]`. Files with the `.json` extension are parsed as JSON. Other files arrive as bytes. Both single and batched handlers are supported. For custom modules, timing includes weight loading. The local full-transcription example requires a mono 16 kHz PCM16 WAV file up to 30 seconds long.

```powershell
python -m scripts.load_benchmark --scenario burst --jobs 8 --handler-module scripts.external_tasks --handler bench.whisper --model whisper --input speech.wav --weights ./local-whisper --precision fp16 --model-memory-mb 512 --memory-mb 1024
```

To alternate between external models in `burst` or `stream` mode, pass the path to a local JSON file with `--mix`. This mode loads all handlers from one module, which defaults to `scripts.external_tasks`. Override it with `--handler-module`. The following `mix.json` example uses two handlers.

```json
[
  {
    "model": "speech",
    "handler": "bench.whisper",
    "weights": "models/whisper",
    "input": "samples/speech.wav",
    "memory_mb": 1024,
    "model_memory_mb": 512,
    "precision": "fp16"
  },
  {
    "model": "upscale",
    "handler": "bench.realesrgan",
    "weights": "models/realesrgan",
    "input": "samples/photo.jpg",
    "memory_mb": 2048,
    "model_memory_mb": 128
  }
]
```

```powershell
python -m scripts.load_benchmark --scenario burst --mix mix.json --jobs 8 --page 4 --output mixed.json
python -m scripts.load_benchmark --scenario stream --mix mix.json --seconds 1800 --page 4 --window 2 --output mixed-stream.json
```

The file must contain a nonempty array. Each entry requires a unique model name `model`, a registered `handler`, a local `weights` directory and an `input` file. Relative paths resolve from the JSON file's directory. The `memory_mb`, `model_memory_mb` and `precision` settings override command-line options per model. The defaults are 128 MiB, 0 MiB and FP16. Adjust memory estimates for your resolution and weights. Avoid combining `--mix` with `--handler`, `--model`, `--weights`, `--input`, `--image` or `--audio`.

The benchmark submits jobs in round-robin order following the entries. In `burst` mode, specify at least one job per model. `GPU_BENCH_MODEL_DIRS` gives the worker a JSON mapping from model names to absolute weight directories. The benchmark restores the previous environment after the scenario. `worker_queue.model_metrics` includes job counts and latency percentiles per model. Speech recognition also reports the total `generated_tokens` count. The report excludes input contents and transcripts.

## Fault injection

```powershell
python -m scripts.load_benchmark --scenario faults --output recovery.json
```

In the first job, the worker raises a synthetic `MemoryError` without exhausting physical memory. In the second, it terminates its own child process with exit code 73. A marker file limits each failure to the first attempt. The benchmark requires exactly one retry and a successful result in each case.

Next the benchmark pauses dispatch, enqueues another job, writes an RDB snapshot with `SAVE`, stops its Redis instance and verifies that the port closes. Half a second later it starts a new process on the same port. The existing client reconnects, dispatch resumes and the benchmark verifies the result of the previously accepted job. This simulates a brief outage after a checkpoint. Periodic snapshots and AOF are disabled. Loss of unsaved writes and outages long enough for leases to expire require separate testing.

## Reading the report

`nvml_samples` counts NVML readings collected roughly every 250 ms. `gpu_mean_pct` and `vram_peak_mib` give the mean utilization and maximum memory usage sampled across the entire physical GPU. Higher peaks may occur between polls. Both fields remain `null` if NVML fails. The one-minute snapshots in `timeline` come separately from worker telemetry. Reports without `nvml_samples` provide only snapshots for analysis.

- `startup_s` covers pool startup and warm-up. `worker_queue.seconds` runs from the start of submission to verification of the final page. `jobs_per_s` includes reading completed results.
- `submission_s` and `last_commit_s` show elapsed time to the end of submissions and to the final result write. Percentiles measure time from the start of each page submission to Redis acknowledgment, rounded to milliseconds.
- The benchmark tracks successful writes in the scheduler process. Once every job on a page finishes, a single `get_results` call reads it from Redis. `page_read_s_sum` sums potentially overlapping read intervals. `after_last_commit_s` gives time remaining after the last acknowledgment. These durations are already part of elapsed time.
- `jobs_by_batch_size` counts jobs by scheduler batch width. Internal microbatches can be smaller. `metrics` aggregates process activity after warm-up. CUDA Events bound transfer and handler time on the stream, including gaps between kernel launches. CPU preparation, transfer and computation can overlap.
- `redis` shows queue scan counts and offsets, plus Redis statistics for `LREM` and `LRANGE`. `usec` reports cumulative server time for each command.

## Verified results

### Four models with manual batching

**Two traffic patterns per configuration.** We ran the same five modes on three seeds, first on the overnight development checkout, then with the [0.4.0 wheel from PyPI](https://pypi.org/project/gpu-utilizer/0.4.0/). The original checkout contained uncommitted changes. Each series has 30 one-minute measurement windows. The replay used the published Python files unchanged, without native extensions or newer scheduler changes. Both series ran on Windows with one GeForce RTX 3070 (8 GiB), a Ryzen 9 3900 (12 cores, 24 threads), 64 GiB of RAM, driver 610.88, Python 3.11.14, PyTorch 2.16.0+cu132, Redis 8.12.2 and Celery 5.6.0.

- **Saturation** keeps 16 requests outstanding. A completion releases a slot. Throughput counts correct results received during the 60-second window, divided by 60. Faster systems process longer prefixes of the same input sequence. We waited for outstanding jobs to finish and checked their results separately.
- **Open arrivals** replay the same 1,227 requests per mode across the three seeds, at a nominal 6.699 requests/s. The generator submits independently of completions. Latency runs from the planned arrival through receipt, including client buffering and the final drain. We compute nearest-rank p95 and the fraction within each request’s deadline over all scheduled jobs. The target was 95% on time. The evaluator applied deadlines after the run. The scheduler did not receive these deadlines.

Each cell gives the median of three runs and the full range in brackets. Throughput and latency come from separate traffic patterns. The [per-seed counts, timings and digests](benchmark-mixed-040.json) include the wheel SHA-256 and the hashes of all six input traces.

| Series | Mode | Saturation, jobs/s | On time, % | p95, ms |
| --- | --- | ---: | ---: | ---: |
| Overnight | E | 17.48 [17.47–17.58] | 94.28 [92.73–94.88] | 326.5 [310.0–338.8] |
| Overnight | F | 17.78 [17.72–17.78] | 93.59 [92.73–94.12] | 327.8 [327.5–361.8] |
| Overnight | G | 18.17 [16.60–18.20] | 98.40 [97.70–98.50] | 272.6 [257.6–278.6] |
| Overnight | PTMQ | 16.93 [16.87–16.93] | 95.49 [94.63–96.11] | 309.6 [288.0–317.1] |
| Overnight | CeleryMQ | 16.28 [16.27–16.33] | 93.73 [93.59–94.12] | 354.0 [312.3–361.2] |
| Replay | E | 15.77 [15.42–16.95] | 91.56 [87.22–93.14] | 387.4 [377.4–410.4] |
| Replay | F | 12.23 [10.60–15.85] | 92.07 [87.72–92.68] | 367.2 [362.8–401.8] |
| Replay | G | 14.35 [13.20–16.05] | 94.88 [93.73–96.80] | 329.0 [314.5–335.9] |
| Replay | PTMQ | 15.22 [14.93–15.33] | 90.16 [89.97–92.58] | 384.1 [375.9–393.3] |
| Replay | CeleryMQ | 14.15 [14.13–15.77] | 87.47 [83.98–87.98] | 456.7 [411.4–462.3] |

**What changed in the replay?** At saturation, F added a worker 6.48–6.60 s into all three windows. The process reported ready 0.75–0.84 s after launch. Its first batch, including model loading and computation, took 11.00–13.90 s. The memory guard rolled back the expansion in every run and retired the original warm worker. Median host CPU use during saturation rose from 16.8% overnight to 24.6% in the replay. The manual baselines slowed down too. These observations cannot isolate a single cause.

We discarded a pilot series that overlapped other tests and video playback. All 30 fresh replay windows passed validation, including all 19,572 scheduled jobs through the final drain.

**Inputs and batching.** Each initial worker warmed all four models before timing. A worker added under load started cold. All models used eager FP16 inference, one library thread, no CUDA Graphs and no `torch.compile`. We used just two input variants per model. The [model notes](external-models.md) describe the weights and small test inputs. The deadlines are three times fixed per-model reference latencies for standard-priority requests.

| Model | Input or output | Target share | Queue batch cap | Forward pass cap | Deadline |
| --- | --- | ---: | ---: | ---: | ---: |
| Whisper Tiny | Speech at 16 kHz, token generation | 40% | 8 | 4 | 414.2 ms |
| BiRefNet Lite | 1024 × 1024 mask | 30% | 4 | 2 | 374.8 ms |
| Real-ESRGAN x4plus | 192 × 128 → 768 × 512 | 20% | 4 | 2 | 230.9 ms |
| Stable Diffusion Tiny | Four steps, 64 × 64 output | 10% | 4 | 2 | 532.7 ms |

**Execution paths.** Each mode has a 2 ms batch fill setting. The adaptive scheduler can shorten this wait. For the manual paths that timer starts when the execution slot becomes available. The [model code](../scripts/night_models.py) checks transcript and token hashes, image shapes and numerical error against reference outputs. The [queue runner](../scripts/night_runner.py) and [manual controls](../scripts/night_alternatives.py) include input preparation and result delivery.

- **E** uses one fixed worker, four preparation threads and prefetch depth two.
- **F** starts with one worker and may add a second. Adaptive scheduling, CPU tuning, predictive warmup and forecasting are enabled. The CPU budget is 12 threads, the VRAM reserve is 768 MiB and the model cache limit is 1,536 MiB per worker.
- **G** starts with two fixed workers, four preparation threads per worker and prefetch depth one.
- **PTMQ** buffers inputs in a FIFO per model and runs one PyTorch batch at a time in a separate thread. **CeleryMQ** sends those manual batches to a single Celery `solo` worker with Redis as both broker and result backend. Both controls use one preparation thread and no prefetch. Their batch limits match the forward pass caps.

Process counts and CPU parallelism differ. The measurements compare whole configurations. They cannot isolate the cost of the queue, predict a general speedup or establish the cost per request on other hardware.

### Does the agent repeat a failed expansion?

We ran 15 separate two-minute saturation windows with four models, 16 jobs in flight and three fixed seeds per configuration. All 26,620 results were correct including the drain. These follow-up windows are separate from the 60-second comparison above. The [per-run records](benchmark-mixed-040.json) include wheel and trace digests, p95, time to drain and process events under `sustained_control`.

| Configuration | Median jobs/s | Extra worker launches across three runs |
|---|---:|---:|
| 0.4.0 from PyPI, fresh queue | 12.73 | 6 |
| Development build with warm-worker retention, no history | 14.76 | 3 |
| Same build, restored failed trial | 15.33 | 2 |
| [Queue drain guard](https://github.com/AndreyKhoroshilovV/gpu-utilizer/tree/b3b6952cfa4cbe47000179593a4530dd5d07d6b6) and restored trial | 15.05 | 0 |
| Development build, adaptive CPU, limited to one worker | 15.67 | 0 |

For history replay, each new queue received only the earlier negative expansion evidence. In the last guard check we adjusted timestamps in private copies to reproduce the original ages of 360, 221 and 63 seconds. No production data was involved. Without the guard two extra starts occurred after submission stopped, around 120.7 s, as the queue shrank. The scheduler now checks the remaining work before treating previous sustained demand as a reason to expand. The guard prevented these starts. It did not improve median throughput on this trace. The single-worker control was fastest.

### Parallel input preparation

The [earlier file test](load-files.json) spent 1.434 of 1.545 seconds reading and preparing data. We repeated it on the **same JPEG and WAV**, verified by SHA-256, with a Ryzen 9 3900 and an RTX 3070. Each pass sends 24 jobs in one page, eight each for ResNet-18, 3× super-resolution and the Whisper Tiny encoder. One warm worker dispatches three batches of eight. OpenMP and MKL each use one thread.

| CPU preparation threads | Microbatch size | Prefetch | Preparation | Wall time | Jobs/s | P95, ms |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 8 | 1 | 1.602 s | 1.723 s | 13.93 | 1,704 |
| 4 | 8 | 1 | 0.530 s | 0.657 s | 36.52 | 638 |
| 4 | 4 | 2 | 0.530 s | 0.638 s | 37.60 | 618 |

Each cell is the median of three fresh starts with warm-up excluded. Changing only the preparation pool raised throughput **2.62×**. In the four-thread, eight-input case, [individual runs](load-preparation.json) ranged from 35.93 to 46.27 jobs/s. CPU preparation counts overlapping reads, decoding and stacking once per batch. These timings can overlap GPU work.

Sequential PyTorch reached **14.55 jobs/s** across the nine reference passes. It starts with encoded bytes in memory and processes one input per forward. The queue also reads the artifacts. Shapes matched. The largest absolute difference in output RMS was 0.000292 or less. Repeated reads used a warm filesystem cache. They do not measure storage bandwidth.

The last row has only two microbatches per dispatch. To isolate lookahead, a second series held `prepare_workers=4` and `microbatch_size=2` fixed, leaving four microbatches per dispatch. These `burst` runs checked completion and finite positive RMS, without a separate PyTorch pass. Each row again covers three runs.

| Prefetch | Preparation, s | Jobs/s | P95, ms |
|---:|---:|---:|---:|
| 0 | 0.914 | 22.05 | 1068 |
| 1 | 0.435 | 42.31 | 549 |
| 3 | 0.535 | 36.58 | 637 |

One microbatch ahead gave the highest median in this small sample. The ranges with depths 1 and 3 overlap. Start with `prefetch=1` and check memory use before trying more.

For reproduction, use the [setup](#setup) and replace both input paths. Repeat three times per row, switching the three preparation options to match the tables. The local input files are not distributed. See [CPU preparation and memory use](gpu-execution.md#reading-and-decoding-on-cpu) before increasing the limits.

```powershell
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
python -m scripts.load_benchmark --scenario compare --jobs 24 --workers 1 --cpu-threads 1 --image photo.jpg --audio audio.wav --prepare-workers 4 --microbatch-size 8 --prefetch 1 --output compare.json
python -m scripts.load_benchmark --scenario burst --jobs 24 --workers 1 --cpu-threads 1 --image photo.jpg --audio audio.wav --prepare-workers 4 --microbatch-size 2 --prefetch 3 --output burst.json
```

### Comparing queues

The [comparison script](../scripts/queue_comparison.py) runs the same FP16 ResNet-18 on **64 distinct JPEGs** on an RTX 3070. Each forward reads the files, decodes and normalizes them, transfers the tensors and returns the top class and its probability. Each engine has one warm model and one PyTorch CPU thread. The images are seeded 256 × 256 RGB noise, JPEG quality 90. They exercise the pipeline without measuring classifier accuracy.

| How the 64 images reach the model | GPU Utilizer | Celery solo | Direct PyTorch |
|---|---:|---:|---:|
| 64 single-image calls, batching off | 69.1 | 84.7 | 140.7 |
| 8 calls with 8 images packed by the caller | 218.5 | 124.9 | 352.7 |
| 64 individual jobs grouped by the scheduler | 183.6 | — | — |

Values are **median images/s** over three timed passes after one full warm-up per mode. The first two rows hold the model's batch width constant across engines. Celery finished single-image jobs faster. Direct PyTorch was fastest when the caller already had a batch. In the last row GPU Utilizer formed batches of eight for all 192 timed images. The other engines ran only the first two modes.

The timer starts before client submission and stops when the last result reaches the caller. GPU Utilizer uses `QueueManager.submit_batch` and `watch_results`. Celery uses `group().apply_async()` with `join_native`, a solo worker and prefetch multiplier 1. Both use a private Redis 8.12.2 on loopback. Engines run in table order, rotating modes within each engine. This excludes HTTP, gRPC and process startup. A different broker, transport, workload or worker count can change the ranking.

[Raw times, versions and hashes](queue-comparison.json) come from the working tree based on `0.3.0b1`. All 1,792 results including warm-ups matched the image ID and top class of direct batch-one inference. The largest absolute probability difference was about 0.000779. This run used redis-py 8.2.1 from the project with Celery 5.6.0 and Kombu 5.6.1. The optional `kombu[redis]` dependency range excludes that client version. The measurement covers this tested combination only.

After [setup](#setup), add Celery for this command only. Use `--cpu` for a functional check.

```powershell
uv run --no-sync --with celery==5.6.0 --with kombu==5.6.1 python -m scripts.queue_comparison --images 64 --batch-size 8 --gpu 0 --warmup 1 --repeats 3 --seed 42 --output queues.json
```

### Triton and Ray Serve

We used one RTX 3070 with one server replica at a time. Each run used the same ResNet-18 weights and 64 JPEG files as the [queue comparison](#comparing-queues). SHA-256 digests match for the checkpoint and every file. Values are median images/s over three passes after a warm-up. Each run includes its own direct PyTorch control.

| Server | Single image | Local control | Eight per request | Local control, eight |
| --- | ---: | ---: | ---: | ---: |
| [NVIDIA Triton 2.51.0](queue-triton.json) | 65.3 | 105.2 | 124.0 | 246.3 |
| [Ray Serve 2.61.0](queue-ray.json) | 41.8 | 107.3 | 124.8 | 248.0 |

The client reads and decodes each JPEG, sends FP16 tensors over a persistent loopback HTTP V2 connection and computes the top class from the returned logits. It waits for one response before sending the next request. The Redis tests submit the entire set of IDs and let the workers prepare inputs. This changes both concurrency and transfer volume. Use these HTTP numbers to estimate the service overhead of a single client. The tests leave server-side dynamic batching and peak throughput under load unmeasured.

Both servers returned the expected IDs and top classes. The maximum absolute probability differences from direct PyTorch were 0.00441 for Triton and 0.00078 for Ray. [Triton statistics](queue-triton-stats.json) show 288 successful executions for 512 images including warm-ups.

**Reproduction.** Start with [setup](#setup). Run the servers separately and allow each to stop before starting the next. Ray uses the PyTorch checkpoint directly. Install `ray[serve]==2.61.0` into the server environment. The launcher starts a local Ray cluster with one replica and shuts it down after the specified duration.

```powershell
python -m scripts.queue_serve ray --port 19862 --duration 300
```

Once ready, run the client in a second terminal.

```powershell
python -m scripts.queue_comparison --endpoints-only --ray-url http://127.0.0.1:19862 --output ray.json
```

Triton requires an exported model repository. Use `onnx==1.24.0` for export. The measured server ran in Linux on Docker Desktop with the Python backend from `nvidia-pytriton==0.7.0`, `onnxruntime-gpu==1.32.0`, CUDA 13.2 and cuDNN 9.29. The generated backend requires the CUDA provider and disables CPU fallback. The example assumes `tritonserver` can access the repository on the same host. For a container, mount the exported directory, use the container path and publish its HTTP port only on loopback.

```powershell
python -m scripts.queue_serve triton --repository .bench-cache/resnet-repo
tritonserver --model-repository="$PWD/.bench-cache/resnet-repo" --disable-auto-complete-config --http-address=127.0.0.1 --http-port=19863 --allow-grpc=false --allow-metrics=false
```

Once ready, run the client in a second terminal.

```powershell
python -m scripts.queue_comparison --endpoints-only --triton-url http://127.0.0.1:19863 --output triton.json
```

### More weights than VRAM

We ran a [weight eviction test](../scripts/vram_pressure.py) on an 8 GiB RTX 3070. Each of 12 cache entries runs a distinct pair of blocks from **one T5-XXL encoder checkpoint**. The loader reads FP8 tensors and expands them to FP32 on the GPU. The 217 distinct tensors occupy **17.25 GiB** at execution precision, **2.16 times physical VRAM**, counting shared position bias once. Each engine has a 3,072 MiB weight cache (two entries) and a 4,096 MiB PyTorch allocator limit.

The [replay and raw results](vram-pressure.json) contain three runs. Each starts with entry zero warm and releases ten waves of eight jobs. Two frequently used entries compete with two rotating entries in each wave. All paths use the same loader and seeded hidden states of 32 tokens each. Latency starts when the wave is released and ends when the client receives each result. The table shows medians across the three runs, including the median of each run's p95.

| Execution | Jobs/s | p50, ms | p95, ms | Loads | Seconds per 1,000 jobs |
| --- | ---: | ---: | ---: | ---: | ---: |
| PyTorch FIFO + LRU | 5.16 | 864 | 1563 | 59 | 193.9 |
| PyTorch grouped by entry within each wave + LRU | 8.10 | 540 | 1033 | 38 | 123.5 |
| GPU Utilizer + Redis, one worker | 8.35 | 643 | 1009 | 29 | 119.8 |

GPU Utilizer delivered 8.25–8.42 jobs/s, with 3.1% higher median throughput than manual grouping. The two were tied to two decimal places in the second run. Manual grouping had lower median latency in every run. Three passes cannot establish a lasting cost advantage. GPU Utilizer reported no out-of-memory errors or worker restarts. We verified the first 16 output values, mean and RMS per seed against FIFO. The inputs are synthetic, and the 12 entries share a checkpoint. This isolates loading and eviction. Production savings with independent models, real arrivals and end-to-end inference remain unverified.

The last column is `1000 / jobs_per_s`. Multiply it by a measured hourly machine price and divide by 3,600 for a rough cost per 1,000 jobs at continuous load. Service startup, idle capacity, remote storage and traffic would change that estimate.

To reproduce, use the [Redis setup](#setup) and a local T5-XXL encoder file matching the report's SHA-256. The test used PyTorch 2.16.0+cu132, Transformers 5.27.1 and safetensors 0.8.0. Leave at least 5,120 MiB free on GPU 0. The script runs the queue first, then FIFO and grouped PyTorch, and makes no checkpoint downloads. Repeat three times with different output paths.

```powershell
python -m scripts.vram_pressure --weights .bench-cache/t5xxl_fp8_e4m3fn.safetensors --rounds 2 --output pressure.json
```

### Half an hour with four models

In a [30-minute run on an RTX 3070](load-soak.json), two processes completed all 19,832 jobs, 4,958 per model. Average throughput from initial submission to final result verification was **11.02 jobs/s** over 1,800.45 s. Process startup took another 1.16 s. Timing included the first weight load. There were no out-of-memory failures or crash restarts. The run recorded 8 model loads and 19,824 cache hits.

Across 7,076 NVML samples, average physical GPU utilization was **74.93%**. Peak observed VRAM usage was **5,624 MiB**. At the one-minute snapshots from minute 1 through 29, memory usage ranged from 5,153 to 5,208 MiB. Measurements cover the entire GPU, including other applications.

| Model | Jobs | P50, ms | P95, ms | P99, ms |
|---|---:|---:|---:|---:|
| Whisper Tiny with decoder | 4,958 | 656 | 887 | 1,037 |
| Real-ESRGAN x4plus | 4,958 | 709 | 949 | 1,141 |
| Stable Diffusion Tiny | 4,958 | 802 | 1,066 | 1,273 |
| BiRefNet Lite | 4,958 | 1,429 | 1,686 | 2,056 |
| All jobs | 19,832 | 791 | 1,505 | 1,768 |

Latency includes queue time up to Redis acknowledgment. The benchmark submitted pages of four jobs without a rate cap, with up to 16 jobs in flight. Each handler processed one input per call. The process count stayed fixed to measure stability under sustained load. [Automatic tuning under sustained traffic was tested separately](benchmark.md#testing-automatic-tuning-under-sustained-traffic).

To reproduce the run, prepare [weights and reference inputs](external-models.md) using the [example mix](../examples/load-mix.json). Run the command in an environment with trusted local BiRefNet code. The run reuses the same image, synthesized phrase and text prompt. Full-size BiRefNet and Stable Diffusion require separate measurements.

```powershell
python -m scripts.load_benchmark --scenario stream --seconds 1800 --mix .bench-cache/mix.json --workers 2 --page 4 --window 4 --timeout 240 --output docs/load-soak.json
```

### Burst and recovery

On an RTX 3070 with PyTorch 2.16.0+cu132 and local Redis 8.12.2, a [burst](load-burst.json) of 5,000 ResNet-18 and 5,000 super-resolution jobs took 44.73 s after 16.78 s of startup and warm-up. Two processes delivered 223.56 jobs/s. The last write completed at 44.66 s. Subsequent reads and validation took 72 ms. There were no deep queue scans. The 10,000 `LREM` commands took 30.74 ms in total.

In an initial diagnostic run, waiting on 79 pages concurrently through `watch_results` caused repeated reads of pending job metadata. After 184 s, the benchmark had received 1,010 results. This incomplete run used a different waiting mechanism in the benchmark and different filtering of completed results on the server.

In the [recovery test](load-faults.json), each of the two handler failures triggered one retry. The worker process restarted once. Recovery of a pending job after the Redis restart took 1.88 s.

In a [short sustained-load check](load-stream.json), two workers accepted 2,560 jobs across three models in five seconds. Including queue drain time, the run took 5.64 s at 454.01 jobs/s. P95 was 779 ms. The pinned memory pool reused buffers on 311 of 322 requests. This short run checks the in-flight window limit and queue drain. Use the 30–60 minute scenarios above to assess longer-term stability.

The [original real file comparison](load-files.json) used a 3,237,314-byte JPEG and a 491,516-byte stereo PCM16 WAV at 22,050 Hz. Their SHA-256 digests are in the report. Each of the three handlers received eight jobs. Output shapes matched and the maximum absolute RMS difference was 0.0000434.

| Mode | Time for 24 jobs | Jobs/s |
|---|---:|---:|
| One process through the queue, batches of 8 | 1.545 s | 15.54 |
| Sequential PyTorch, 1 input per call | 1.478 s | 16.24 |

The worker spent 1.434 s on preparation including artifact reads and decoding, 0.0024 s on transfers and 0.034 s on the handler in the CUDA stream. The [follow-up on the same files](#parallel-input-preparation) measures parallel reads and decoding. The built-in Whisper encoder computes features without generating text in this scenario. The JPEG and WAV test used `httpx.MockTransport` for Triton protocol checks. The [live Triton run](#triton-and-ray-serve) used ResNet-18 only.

Use the following PowerShell commands for the short run and verification.

```powershell
python -m scripts.load_benchmark --scenario stream --seconds 5 --workers 2 --page 64 --window 4 --output stream.json
$env:GPU_UTILIZER_TEST_LOAD = '1'
$env:GPU_UTILIZER_TEST_CUDA = '1'
python -m pytest tests/test_load_benchmark.py tests/test_cuda_graphs.py tests/test_cuda_graph_runtime.py
```
