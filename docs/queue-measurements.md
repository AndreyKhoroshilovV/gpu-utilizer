# Queue overhead and scaling

[Русский](queue-measurements.ru.md) · [Real workloads](load.md) · [Placement](scale.md) · [Recovery](recovery.md)

A quick submit can hide a slow completion path. In the 64-job control, the PyPI client returned from submit in **6.38 ms**. Receiving and verifying all answers took **206.05 ms** from the start. The corresponding Celery medians were **49.64 ms** and **128.53 ms**. Result delivery and submission can overlap.

## Controls

We replayed the supplied `queue_echo.py` and `service.py` on Linux x86-64 in Docker Desktop (WSL2, nine logical CPUs available, AMD Ryzen 9 3900). Each build had a separate Python 3.12.16 environment with Redis Server 8.0.2 on loopback, redis-py 8.2.1, Celery and Kombu 5.7.0 and celery-batches 0.12.1. No persistence for speed tests. See [measurements, input hashes, module paths and wheel identities](benchmark-scheduler.json).

- **Release** uses the [0.4.0 wheel from PyPI](https://pypi.org/project/gpu-utilizer/0.4.0/). **Branch** uses [b3b6952](https://github.com/AndreyKhoroshilovV/gpu-utilizer/tree/b3b6952cfa4cbe47000179593a4530dd5d07d6b6), the development control before cooperative cancellation. These two wheels share a version string. [The verifier](../scripts/bench_revision.py) checks the expected SHA-256, interpreter prefix and every installed package file. The two controls matched 111 and 120 files respectively.
- Each original control alternated GPU Utilizer and Celery in six blocks. In each block, one warm-up and two measured repeats used the same worker per system. Each repeat submitted 64 distinct IDs in one call, with batching off, then checked output order and content. Nonzero delays use `time.sleep`. The GPU Utilizer client shares a process with its agent and uses a separate worker process. Celery uses a separate solo worker with prefetch 32, hiredis and group join. The two control series ran sequentially, so compare systems within each series.

| Handler wait | Release jobs/s | Celery beside release | Branch jobs/s | Celery beside branch |
|---|---:|---:|---:|---:|
| 0 ms | 310.64 | 497.96 | 334.24 | 514.18 |
| 5 ms | 109.01 | 138.16 | 111.52 | 138.97 |
| 20 ms | 40.76 | 44.32 | 40.96 | 44.58 |

A second control submitted 128 independent IDs per burst. Four alternating blocks with five measured repeats each gave **332.56** single jobs/s and **1,389.31** jobs/s with dynamic batches up to 16 on the release. Adding hiredis 3.5.0 and uvloop 0.24.0 together gave **383.71** and **1,789.16**. The branch medians were **303.94 / 1,341.45** and **359.53 / 1,737.51** respectively. The JSON also includes the two Celery readers and client-packed groups, which have only eight job IDs. These optional dependencies are absent from the paired trials.

## Where the time went

The [diagnostic run](../scripts/scheduler_profile.py) traces a single warmed worker. Times below are means in milliseconds for a 128-job burst with an empty handler. The JSON includes sample counts, median, p95, p99 and three additional control runs. The client and agent share CPU time in the first topology. Separate interpreters provide separate CPU clocks in the second.

| Metric | Shared, branch | Shared, change | Split, branch | Split, change |
| --- | ---: | ---: | ---: | ---: |
| `submit` | 10.899 | 11.432 | 12.160 | 12.166 |
| `ready_including_cache` | 0.159 | 0.116 | 0.150 | 0.132 |
| `worker_selection` | 0.078 | 0.080 | 0.092 | 0.084 |
| `claim` | 0.480 | 0.480 | 0.560 | 0.496 |
| `lease` | 0.338 | 0.230 | 0.276 | 0.257 |
| `ipc_request` | 0.254 | 0.260 | 0.306 | 0.276 |
| `handler` | 0.0004 | 0.0005 | 0.0005 | 0.0007 |
| `ipc_response` | 0.239 | 0.243 | 0.277 | 0.253 |
| `commit` | 0.461 | 0.507 | 0.548 | 0.483 |
| `commit_start_to_delivery` | 1.735 | 1.054 | 1.177 | 1.037 |
| `read` | 0.765 | 3.444 | 0.521 | 0.459 |
| `redispatch_gap` | 1.996 | 1.944 | 2.212 | 1.968 |
| Result reads | 129 | 1 | 129 | 129 |
| Redis exchanges | 531 | 395 | 526 | 527 |
| In / out, KiB | 343.8 / 313.1 | 325.9 / 210.0 | 339.8 / 331.6 | 343.3 / 322.5 |
| Client (+ agent if shared), CPU ms | 291.5 | 280.9 | 110.0 | 97.4 |
| Agent, CPU ms | — | — | 304.6 | 274.3 |
| Redis, CPU ms | 73.7 | 69.0 | 103.1 | 93.7 |

- `redispatch_gap` runs from a worker reply to sending the next invocation. It includes other operations in this table. Selection is the placement calculation. Lease verification happens after claim and before dispatch. `read` measures a result API call. Delivery runs from the beginning of the commit until the client sees the answer. The signed interval after the commit reply can be negative for a separate client.
- Exchanges count calls to send packed Redis commands. A pipeline counts once. These are protocol exchanges rather than packet counts. Server byte counters include notifications and an adjustment for the measurement queries. Do not add overlapping durations.
- The branch made 129 result reads in the shared-process burst. We tested [one change](https://github.com/AndreyKhoroshilovV/gpu-utilizer/commit/13d6e3c400ea80927e23eeac223a3beaa5abc372). When a small result has a waiting local subscriber, return its Redis metadata on the successful commit and reuse the payload just written. This reduced the count to one initial read in this profile. Redis still commits each ID, verifies attempts and device ownership and publishes ID-only notifications. Other processes still fetch the result. The ordinary fallback remains available.

## Paired measurements

Each scored block launches fresh interpreters and private Redis servers. The order alternates release → branch → experiment and experiment → branch → release. Workload order reverses with the block. Each case warms up on 32 jobs. We check the job, task, attempt, dispatch, width, worker, output and empty queue. Each single job sets `allow_batching=False`. Profiling is off. No mypyc, hiredis or uvloop.

The two-block screening run checked 2,048 outputs. The final CPU run checked 27,648 outputs in eight independent blocks. Bursts use 128 jobs at zero wait and 64 at 5 or 20 ms. The open stream uses 64 evenly scheduled arrivals, timed from the planned arrival. SLOs are 500, 800 and 1,850 ms for single bursts, 150 ms for dynamic16 and 100 ms for streams. Goodput is the number of on-time replies divided by elapsed time. The CUDA control checked 7,680 outputs in eight shared-process blocks on Windows using batched FP32 matrix multiplication with an exactly checkable output on the RTX 3070.

The first three columns show jobs/s for each build. The last two show p95 and p99 latency in ms, followed by goodput in jobs/s. The JSON contains changes against both controls and their intervals.

### CPU · Linux · client and agent together

| Case | Release | Branch | Change | vs branch, 95% CI | Branch p95 / p99 / goodput | Change p95 / p99 / goodput |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 ms · burst | 380.39 | 355.44 | 373.36 | 4.88% [-1.04 … 12.05] | 345.2 / 358.4 / 355.4 | 327.7 / 340.0 / 373.4 |
| dynamic16 | 1428.25 | 1402.06 | 1441.44 | 4.71% [-2.69 … 12.45] | 91.3 / 91.3 / 1402.1 | 88.8 / 88.8 / 1441.4 |
| 0 ms · 150/s | 150.63 | 150.59 | 150.75 | 0.14% [-0.05 … 0.31] | 5.9 / 6.9 / 150.6 | 5.8 / 7.0 / 150.8 |
| 5 ms · burst | 116.54 | 116.69 | 116.15 | -0.67% [-1.32 … 1.55] | 524.5 / 548.5 / 116.7 | 526.8 / 551.0 / 116.1 |
| 5 ms · 75/s | 75.25 | 75.23 | 75.24 | 0.03% [-0.07 … 0.21] | 12.2 / 12.7 / 75.2 | 11.3 / 11.8 / 75.2 |
| 20 ms · burst | 41.34 | 41.00 | 41.24 | 0.53% [-0.07 … 2.04] | 1490.4 / 1561.2 / 41.0 | 1480.4 / 1551.9 / 41.2 |
| 20 ms · 30/s | 30.11 | 30.10 | 30.10 | -0.01% [-0.02 … 0.03] | 27.2 / 27.8 / 30.1 | 27.2 / 27.9 / 30.1 |

### CPU · Linux · client and agent apart

| Case | Release | Branch | Change | vs branch, 95% CI | Branch p95 / p99 / goodput | Change p95 / p99 / goodput |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 ms · burst | 403.20 | 407.94 | 397.68 | 1.06% [-5.76 … 12.82] | 301.6 / 311.7 / 407.9 | 309.5 / 319.4 / 397.7 |
| dynamic16 | 1663.35 | 1651.75 | 1704.78 | 1.98% [-2.14 … 7.38] | 77.5 / 77.5 / 1651.8 | 75.1 / 75.1 / 1704.8 |
| 0 ms · 150/s | 150.52 | 150.69 | 150.70 | -0.01% [-0.12 … 0.22] | 5.6 / 6.2 / 150.7 | 5.5 / 5.9 / 150.7 |
| 5 ms · burst | 120.19 | 119.53 | 119.40 | -0.18% [-1.23 … 5.22] | 511.3 / 535.4 / 119.5 | 511.3 / 536.0 / 119.4 |
| 5 ms · 75/s | 75.24 | 75.24 | 75.26 | 0.00% [-0.10 … 0.07] | 11.3 / 12.1 / 75.2 | 11.4 / 12.0 / 75.3 |
| 20 ms · burst | 41.77 | 41.83 | 41.84 | -0.08% [-1.15 … 0.66] | 1459.8 / 1529.8 / 41.8 | 1459.7 / 1529.7 / 41.8 |
| 20 ms · 30/s | 30.10 | 30.10 | 30.10 | 0.00% [-0.04 … 0.04] | 27.3 / 27.7 / 30.1 | 27.4 / 28.1 / 30.1 |

### CUDA · Windows · client and agent together

| Case | Release | Branch | Change | vs branch, 95% CI | Branch p95 / p99 / goodput | Change p95 / p99 / goodput |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 ms · burst | 218.20 | 220.96 | 205.67 | -4.16% [-13.57 … 8.78] | 555.9 / 575.8 / 187.3 | 598.0 / 619.5 / 159.6 |
| dynamic16 | 955.11 | 942.27 | 1001.42 | 3.07% [0.27 … 12.28] | 135.8 / 135.8 / 942.3 | 127.8 / 127.8 / 1001.4 |
| 0 ms · 150/s | 151.30 | 151.64 | 149.55 | -1.60% [-2.33 … -0.88] | 23.1 / 28.9 / 151.6 | 26.9 / 32.6 / 149.6 |

The 95% intervals resample complete paired blocks 10,000 times with seed 30702026. Each percent change is the median of within-block changes. Limits were at least 20% more single jobs/s with at most 5% worse p95 or dynamic16 throughput. A fixed arrival rate limits observable throughput on a stable stream. Compare latency and goodput there.

### What ships in 0.4.1

The shared CPU burst gained **4.88%** versus the branch (95% interval −1.04% to +12.05%) and **2.41%** versus 0.4.0. The drop from 129 reads to one and from 531 to 395 protocol exchanges is useful on its own. Neither interval demonstrated the targeted 20% gain. With a separate client the new path never ran, so the observed +1.06% there provides a measure of variation.

On CUDA, dynamic16 gained 3.07% versus the branch. Single bursts lost 4.16%. At 150 scheduled requests/s, median p95 rose from 23.1 to 26.9 ms (+28.37% by paired block), exceeding the 5% guardrail. All 512 stream requests per build met the 100 ms SLO.

A separate confirmation reversed the order of the two development builds in ten fresh pairs (6,400 checked outputs). Median paired changes were +1.05% for single bursts and −1.17% for dynamic16. At 150/s the paired change in p95 was −7.05% (95% interval −32.89% to +122.15%). Median p95 was 33.8 ms on the branch and 21.7 ms with the change, but 33 of the 640 stream requests missed the SLO with the change, all in one block (p95 156.7 ms). The branch had no misses on this stream. We kept this block. Neither the speedup nor the p95 regression was consistent across the two CUDA experiments.

**Delivery behavior.** The server enables local delivery by default only when a subscriber on the committing queue instance is already waiting and the encoded result is at most 16 KiB. Only an acknowledged successful commit supplies a payload. A late reply for an expired attempt or a cancelled job cannot produce a local success. The initial read, Pub/Sub wakeups, large results and uncertain acknowledgements retain the regular Redis path. The stable storage contract is unchanged. The benchmarks isolate the change before later work on cooperative cancellation.

### Reproduce the paired test

Start in a clone with full history on Linux with `uv`, `redis-server` on PATH and no injected `PYTHONPATH`. Build local controls from their exact commits. Build metadata can change a wheel's digest, so use the hashes of your own artifacts when repeating the test.

```bash
set -eu
BASE=b3b6952cfa4cbe47000179593a4530dd5d07d6b6
CHANGE=13d6e3c400ea80927e23eeac223a3beaa5abc372
LAB=$(mktemp -d)
mkdir -p "$LAB/base" "$LAB/changed" "$LAB/release"
git archive "$BASE" | tar -xf - -C "$LAB/base"
git archive "$CHANGE" | tar -xf - -C "$LAB/changed"
cp -r scripts "$LAB/"
cd "$LAB"
uv build --wheel base --out-dir branch
uv build --wheel changed --out-dir candidate
uv venv --python 3.12 driver
driver/bin/python - <<'PY'
import hashlib, json, pathlib, urllib.request
meta = json.load(urllib.request.urlopen("https://pypi.org/pypi/gpu-utilizer/0.4.0/json"))
wheel, = [f for f in meta["urls"] if f["filename"].endswith("py3-none-any.whl")]
raw = urllib.request.urlopen(wheel["url"]).read()
if hashlib.sha256(raw).hexdigest() != "dc06479e3496297fc6c37eced2edee551b8134d4e02684b6049ed8630fe804b3":
    raise ValueError("Unexpected release wheel")
(pathlib.Path("release") / pathlib.Path(wheel["filename"]).name).write_bytes(raw)
PY
set --
for name in release branch candidate; do
  case "$name" in
    release) rev=c56101c83bca4ac1d2f0c2345675a5a04965e2bd ;;
    branch) rev=$BASE ;;
    candidate) rev=$CHANGE ;;
  esac
  py="$name/env/bin/python"
  uv venv --python 3.12 "$name/env"
  file=$(echo "$name"/*.whl)
  sha=$(sha256sum "$file" | cut -d' ' -f1)
  uv pip install --python "$py" "$file" redis==8.2.1
  set -- "$@" --build "$name" "$py" "$file" "$sha" "$rev"
  for mode in shared split; do
    "$py" -B -m scripts.scheduler_benchmark --wheel "$file" --sha "$sha" \
      --commit "$rev" --topology "$mode" --profile --output "$name/$mode.json"
  done
done
driver/bin/python -B -m scripts.scheduler_pairs --blocks 8 --output pairs "$@"
```

For screening use `--quick --blocks 2` with two builds in a fresh output directory. For CUDA use `--gpu --shared-only` with CUDA-enabled PyTorch in every environment. The Windows run used CPython 3.11.14, Redis Server 8.12.2, redis-py 8.2.1, PyTorch 2.16.0+cu132 and the same three pure Python wheels. Reuse an output directory only to resume the same manifest. Use `--summarize` to recompute the statistics without starting workers.

## One queue, several agents

[Per-run measurements](benchmark-fleet.json) · [Input hashes](benchmark-fleet-inputs.json) · [Harness](../scripts/fleet_benchmark.py) · [Measured revision](https://github.com/AndreyKhoroshilovV/gpu-utilizer/tree/0d482cb9b3813ffa9a6cbbc4cd5e4c5c4f446929)

**Fixed work** asks how long it takes to return a burst of results. **Sustained rate** asks how many requests per second arrive on time under continuous load. The first is a throughput measurement. For the second we set the acceptance rule before starting.

- An independent producer schedules request `i` at `i / rate` seconds. Latency starts at the planned time, including producer lag, submission and return to the client. A run must deliver at least 95% of all planned requests within their SLO and every result must be correct.
- We sample planned requests still owed at 21 equally spaced times through the last arrival slot, before draining. The fitted slope must be at most `max(1 job/s, 2% of offered rate)`. Every repeat at a given rate must pass. The last passing step before the first failure is a measured lower bound.
- p95 and p99 use correct results. Rejections, missing and invalid results stay in the SLO denominator. Goodput divides timely results by elapsed seconds, including the drain. The JSON breaks this down by model and tenant. Each phase of a timed workload has its own arrival window and tail. Simultaneous bursts have only an overall duration.
- The agent registry must report the expected number of devices, unique device and agent IDs and consistent server ownership. Warm trials first send control jobs to each exclusive route. Scored work then uses a common queue called `shared`. Cold trials create fresh agents and skip the warm-up. They report the launch-to-first-result time separately.

### Local agents with simulated service times

One Linux container on Docker Desktop had access to 18 logical CPUs. We used CPython 3.12.16, redis-py 8.2.1, a private Redis 8.0.2 and separate agent and worker processes. Each agent had one synthetic device. In the fixed-work trials each attempt received its own ID and a single handler invocation with batching disabled. The SLO was 250 ms. Each row gives the medians of four bursts of 128 requests.

| Handler | Agents | Jobs/s | Speedup | Efficiency | Timely jobs/s | p95 / p99, ms | Jobs by agent across four runs |
|---|---:|---:|---:|---:|---:|---:|---|
| Empty | 1 | 351.38 | 1.00× | 100% | 237.25 | 351 / 362 | 512 |
| Empty | 2 | 392.20 | 1.12× | 56% | 282.59 | 313 / 325 | 258 / 254 |
| Empty | 4 | 476.88 | 1.36× | 34% | 430.33 | 258 / 266 | 143 / 131 / 117 / 121 |
| 20 ms | 1 | 40.96 | 1.00× | 100% | 2.88 | 2,982 / 3,101 | 512 |
| 20 ms | 2 | 78.02 | 1.90× | 95% | 9.78 | 1,570 / 1,629 | 257 / 255 |
| 20 ms | 4 | 139.31 | 3.40× | 85% | 27.21 | 880 / 907 | 127 / 128 / 130 / 127 |

For 20 ms handlers the four processes were **3.40×** as fast as one. For empty handlers, CPU use by Redis rose from 25.2% to 51.2% of one core. Median placement conflicts rose from zero to 351 per burst. A conflict counts a stale registry revision or a claim that returned no tasks. Several can occur per job without a single retry. The per-run data include Redis ping p95, queue peak, retry count and summed device-seconds idle with work pending.


With two agents registered, we also routed four bursts of 128 jobs to each device separately. Their medians were 40.06 and 40.15 jobs/s. The shared run achieved 78.02 jobs/s, **97.27% of their measured sum**. Across all 80 local trials, including mixed work and abrupt changes in demand, all 30,268 results were correct. The 7,279 late replies include bursts that offered every job at once.

### Continuous arrivals on the local agents

The same 20 ms handler received 23,100 requests in 36 ten-second windows. Every result was correct, with no retries. We ran each step twice, including the first failing step. The table shows both p95 readings at the last passing rate and the fraction within 250 ms on the next step.

| Agents | Last passing rate, jobs/s | Speedup | p95 on the passing step, ms | Next rate | On time at next rate |
|---|---:|---:|---:|---:|---:|
| 1 | 35 | 1.00× | 27 / 27 | 45 | 34.67% / 42.89% |
| 2 | 75 | 2.14× | 121 / 199 | 90 | 33.56% / 34.00% |
| 4 | 130 | 3.71× | 174 / 198 | 150 | 8.07% / 100% |

At 150 jobs/s the outstanding count grew by 9.82 jobs/s in the first window and 1.16 in the second. The first window ended with 118 outstanding requests. A single passing window would have overstated capacity. The coarse rate grid can also put a speedup above the agent count. These short trials establish bounds on this host only.

### Four real models on one RTX 3070

We measured one physical device on Windows with 8 GiB VRAM, driver 610.88, Python 3.11.14, PyTorch 2.16.0+cu132 and Redis 8.12.2. The benchmark uses FP16. The client, agent and workers run in separate processes. The 1,000 users, input variants and equal priorities come from seed 1745. Every trial includes 1,000 distinct IDs. We pinned 35 files and four reference outputs by SHA-256. Whisper output must match the reference for that input. Image outputs must match the expected dimensions and stay within the [model-specific error bounds](../scripts/night_models.py). Each output must also match its user, team, project, task, job, model and input variant.

| Model | Jobs in the fixed mix | SLO, ms | Batch cap | Microbatch cap |
|---|---:|---:|---:|---:|
| Whisper Tiny | 400 | 414.17 | 8 | 4 |
| BiRefNet Lite | 300 | 374.82 | 4 | 2 |
| Real-ESRGAN x4plus | 200 | 230.91 | 4 | 2 |
| Stable Diffusion Tiny | 100 | 532.75 | 4 | 2 |

Thresholds are three times the respective frozen single-request baselines. They are scoring criteria. We did not add per-model scheduler rules. Fixed mode uses one worker, four preparation threads and prefetch depth two. Auto mode starts with one worker and allows up to two, with adaptive batching, concurrency, memory, CPU preparation and prefetch. Both use a 2 ms batch wait limit, 768 MiB of VRAM reserve and a 1,536 MiB model cache. The GPU measurements use the source revision above. The paired 0.4.0 comparisons earlier in this document have a different workload.

| Burst of 1,000 requests | Mode | Jobs/s | Mean batch | p95 / p99, s | Peak VRAM, MiB | GPU-h per 1,000 |
|---|---|---:|---:|---:|---:|---:|
| Mixed, warm | Fixed | 15.71 | 3.65 | 60.7 / 63.3 | 4870 | 0.0177 |
| Mixed, warm | Auto | 15.94 | 3.56 | 59.7 / 61.9 | 6753 | 0.0174 |
| Mixed, cold | Fixed | 9.06 | 2.25 | 105.7 / 109.7 | 6512 | 0.0307 |
| Mixed, cold | Auto | 7.35 | 2.24 | 129.1 / 134.7 | 7804 | 0.0378 |
| Shifting mix | Fixed | 10.48 | 2.43 | 90.9 / 94.4 | 5647 | 0.0265 |
| Shifting mix | Auto | 9.78 | 3.13 | 96.0 / 101.1 | 7929 | 0.0284 |
| Whisper only | Fixed | 24.08 | 8.00 | 39.6 / 41.2 | 2951 | 0.0115 |
| Whisper only | Auto | 24.04 | 5.32 | 40.2 / 41.6 | 3514 | 0.0116 |
| Mixed, three teams | Auto | 10.47 | 3.17 | 90.6 / 94.1 | 7909 | 0.0265 |

Each burst sends all 1,000 requests at once. The timed interval includes model loading on a cold agent. Counting the launch of the agents and private Redis as well, the first answer took **11.40 s fixed / 18.19 s auto**, and throughput fell to **8.91 / 7.24 jobs/s**. Warm-up helped both modes. The warm mixed burst gave auto a 1.4% lead in one trial. Cold launch gave fixed a much larger lead. These observations do not establish which setting will win on another workload.

Peak VRAM is sampled across the whole device and may include other applications. GPU-hours cover the measured interval including the drain. Multiply by a device-hour price to estimate compute spend for those 1,000 replies. We supplied no price. The harness also accepts `--hourly`.

### Regular arrivals and changing demand on CUDA

For each policy the warm agent first processed a burst, then received one run at each of 5, 6.699 and 8 jobs/s. These are evenly spaced arrivals. The earlier [four-model comparison](load.md#four-models-with-manual-batching) used different arrival intervals. In the shift test, five groups of 200 requests start with a balanced mix, then give roughly 80% of demand to Whisper, Real-ESRGAN, SD and BiRefNet in turn. Only the scheduled run tests time-dependent switches. All jobs in the shift burst are due at time zero.

| Stream | Mode | Offered/s | On time of 1,000 | Timely jobs/s | p95 / p99, ms | Backlog growth, jobs/s |
|---|---|---:|---:|---:|---:|---:|
| Mixed | Fixed | 5 | 996 | 4.979 | 161.1 / 235.7 | -0.0013 |
| Mixed | Fixed | 6.699 | 1000 | 6.699 | 170.5 / 206.0 | -0.0026 |
| Mixed | Fixed | 8 | 982 | 7.856 | 276.3 / 377.5 | -0.0006 |
| Mixed | Auto | 5 | 999 | 4.995 | 178.4 / 290.3 | -0.0013 |
| Mixed | Auto | 6.699 | 994 | 6.659 | 223.9 / 303.6 | -0.0035 |
| Mixed | Auto | 8 | 991 | 7.927 | 228.8 / 276.7 | 0.0006 |
| Shifting mix | Fixed | 5 | 999 | 4.995 | 200.3 / 313.0 | -0.0013 |
| Shifting mix | Auto | 5 | 1000 | 5.000 | 201.9 / 217.4 | -0.0021 |
| Mixed, three teams | Auto | 5 | 990 | 4.950 | 250.5 / 335.2 | -0.0013 |

**One run failed to report.** The original three-team stream at 5 requests/s produced no final trace even after its 200 s arrival window and 480 s drain allowance. We stopped the isolated processes and marked the attempt as failed. All 1,000 outcomes remain unknown. We reproduced a shutdown race with a cancelled Redis poll in a focused test, but could not establish the exact cause of the stall.

[The revised harness](https://github.com/AndreyKhoroshilovV/gpu-utilizer/commit/c33fd456be5686974ce36d54e9d745dafbbfbf0e) bounds monitor shutdown and writes the trace even when final telemetry fails. Only the affected stream was repeated, with fresh agents, the usual control warm-up, no preceding burst and a 45 s drain allowance. This repeat is the three-team stream in the table. The other measurements used the original revision. The repeat cannot prove recovery under identical conditions.

There were 19,000 planned requests including the interrupted run and its repeat. Of 10,000 scheduled requests, 8,951 (89.51%) were verified on time. The 1,000 unreported requests receive no credit. There is no evidence that Redis lost those jobs.

Both policies passed **8 requests/s**, the highest rate tested. We did not locate the ceiling. At this rate auto missed 9 deadlines per 1,000 requests and fixed missed 18. At 6.699 requests/s fixed missed none and auto missed six. Across the five demand phases at 5 requests/s fixed missed one deadline and auto met all of them.

**Timer precision.** On Windows some submissions started up to 30.27 ms early. The largest shortfall in the observation window was 5.05 ms. The table retains latency from scheduled arrival. As a sensitivity check, starting each clock at the earlier of actual submission and scheduled arrival changed the timely count from 8,951 to 8,950 of 9,000. All recorded streams still passed 95%. The JSON retains both the original data and the `arrival_check` calculation. After measurement the generator gained a second clock check before dispatch and at the end of the arrival window.

All 18,000 answers across 18 recorded GPU trials were correct with no retries. Physical hosts and the two- and four-GPU configurations were **SKIP**. Only one RTX 3070 was available and no dedicated cluster with exclusive routes was configured. These results cannot establish physical multi-GPU scaling.

### Reproduce a fleet run

Use an isolated checkout with the dependencies in `uv.lock`, a local `redis-server` on PATH and a fresh output directory per command. Use the measured revision above to repeat these settings. The command records the Git revision and hashes the runtime and benchmark sources. Each completed run writes an aggregate JSON file plus a **private** compressed job trace. Do not publish IDs or server credentials.

```bash
rev=$(git rev-parse HEAD)
python -m scripts.fleet_benchmark --revision "$rev" --output .bench-cache/fleet-20 \
  --agents 1 2 4 --jobs 128 --rates 0 --service-ms 20 --repeats 4
python -m scripts.fleet_benchmark --revision "$rev" --output .bench-cache/fleet-rates \
  --agents 1 2 4 --rates 25 35 45 60 75 90 110 130 150 170 \
  --seconds 10 --stop-at-limit --repeats 2 --service-ms 20
```

Set `--service-ms 0` for the empty control. The mixed and changing CPU simulations use delays of 0, 5, 20 and 35 ms with `--jobs 256 --rates 0 50 --multi`. Use `--mix mixed --policy auto --start warm` or `--mix shift --policy fixed --start cold`. Every local simulation starts a private Redis. A rate of zero submits fixed work in pages of up to 128.

For CUDA, provision [the four local models and inputs](external-models.md), [review the code](../scripts/night_models.py) and install its optional dependencies before enabling local model imports. The models, third-party code and reference tensors stay outside Git. Only use the opt-in below after review. If you already have the original four reference files, set `NIGHT_PRIVATE` to that directory and skip generation. The harness verifies all hashes against the manifest **before** dispatching any user jobs. Other inputs or reference bytes require a new, separately identified manifest. Hardware and library differences can change the bytes.

```powershell
$env:OMP_NUM_THREADS = $env:OPENBLAS_NUM_THREADS = $env:MKL_NUM_THREADS = $env:NUMEXPR_NUM_THREADS = "1"
$env:HF_HUB_OFFLINE = $env:TRANSFORMERS_OFFLINE = "1"
$env:GPU_BENCH_TRUST_LOCAL_CODE = "1"
$env:NIGHT_PRIVATE = (Join-Path $PWD ".bench-cache/fleet-reference")
python -m scripts.night_models
python -m scripts.fleet_benchmark --revision (git rev-parse HEAD) --level gpu `
  --references $env:NIGHT_PRIVATE --output .bench-cache/fleet-gpu `
  --mix mixed --jobs 1000 --policy fixed --start warm --rates 0 5 6.699 8 --stop-at-limit
```

Use `--policy auto` for the adaptive settings, `--mix homogeneous` or `--mix shift` for a different workload, and `--start cold --rates 0` without `--stop-at-limit` to include startup. Add `--multi` for three teams. The JSON includes every argument set used here.

Physical hosts require a [dedicated cluster](../tests/test_cluster_hosts.py) with one physical GPU per agent. Set `GPU_UTILIZER_TEST_CLUSTER_URL`, `GPU_UTILIZER_TEST_CLUSTER_SERVERS` (a JSON map of server IDs to exclusive queues) and `GPU_UTILIZER_TEST_CLUSTER_ADMIN_KEY` in the environment. The optional `GPU_UTILIZER_TEST_CLUSTER_JOB_KEY` and `GPU_UTILIZER_TEST_CLUSTER_PROJECT` select client credentials. Each agent must serve its own control queue and `shared`. The harness verifies each pair with `test_two_physical_servers_execute_control_jobs` before allowing shared traffic. Use `--models` only on hosts already running the same reviewed handlers, files, inputs and controls. The remote SDK does not expose Redis CPU or direct Redis RTT.

```bash
python -m scripts.fleet_benchmark --level hosts --isolated-hosts --agents 2 \
  --revision "$(git rev-parse HEAD)" --jobs 128 --output .bench-cache/fleet-servers
```

Use `--agents 4` for a four-host deployment. For different devices repeat the same workload with `--single-device 0`, `--single-device 1` and so on, then supply `--capacities file.json` on the shared run. The file maps each fleet size to arrays of individually measured `fixed_jobs_s` and `stable_tested_rate` values. The reported `_vs_sum` fields compare the fleet with the sum of those observations. No unmeasured device rate is filled in.
