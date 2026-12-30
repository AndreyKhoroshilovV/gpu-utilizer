# Distributed placement at 1 to 1,000 agents

[End-to-end tests with a shared queue](queue-measurements.md) · [Recovery drill](recovery.md)

[Русский](scale.ru.md) · [Batch reservations](#batch-reservations) · [Raw measurements](cluster-scale.json) · [Benchmark](../scripts/cluster_benchmark.py)

**Synthetic control plane.** One Python process simulated 1–8 GPUs per agent. Each topology used a fresh password-protected Redis 8.12.2 child on loopback. Agents acquired real leases and published device inventories through `AgentRegistry`. The client used `DeviceIndex.select` and the queue's Lua claim with both device ownership and report revision checks. No CUDA work ran during this test.

The replay uses the [direct PyTorch single-image measurement](queue-comparison.json) on an RTX 3070. A fixed service estimate of 7.109 ms comes from the reciprocal of median throughput over three passes of 64 images through ResNet18 FP16. All devices advertise this same warm profile. This deliberately makes every device eligible, exercising a full ranking on each cache miss.

## What takes time

| Agents × GPUs | Fresh rank p50, µs | Cached rank p50, µs | Cached rank + claim/s | Claim path p50 / p95 / p99, µs | Failover, ms |
|---|---:|---:|---:|---:|---:|
| 1 × 1 | 19.0 | 1.9 | 1,686 | 567 / 784 / 880 | no survivor |
| 2 × 1 | 27.3 | 1.8 | 1,645 | 596 / 862 / 955 | 2.05 |
| 8 × 4 | 231.3 | 1.9 | 1,501 | 658 / 828 / 996 | 2.49 |
| 32 × 8 | 1,818.9 | 1.9 | 1,416 | 690 / 991 / 1,073 | 6.02 |
| 128 × 4 | 5,061.2 | 1.9 | 1,680 | 550 / 813 / 867 | 7.82 |
| 512 × 1 | 5,166.1 | 2.7 | 1,401 | 701 / 932 / 1,082 | 6.76 |
| 1,000 × 8 | 83,722.3 | 2.4 | 1,462 | 681 / 914 / 1,016 | 147.06 |

With 8,000 devices, the first inventory read took **134.9 ms** and the next unchanged read took **1.09 ms**. Compact telemetry occupied 4,813,789 bytes. The first read received about 4.88 MB from Redis. The second needed a single sequence check. A full rerank took 83.7 ms at p50 and 167.1 ms at p99. Frequent changes in workloads or inventory can therefore dominate a scheduling loop even when warm lookups are fast.

Each successful claim used one queue call and 28 Redis operations including commands inside Lua. The largest topology sent about 59 KB and received 22 KB during 100 placements. Across that scenario Python consumed 12.16 CPU seconds and Redis 1.06. Python's process-wide peak working set reached 121 MB including previous scenarios. Redis reported 13.4 MB resident and a 12.6 MB increase in allocated memory. The JSON includes corresponding counters for every topology.

## Faults and boundaries

- Each topology admitted 100 uncontested claims with zero stale or conflicting decisions. In 16 separate two-contender races per topology exactly one claim won per job. Redis rejected all 16 attempts against an outdated report and the attempt using a retired lease.
- Failover is one elapsed sample from explicit agent release to another agent acquiring a pending job. It includes a rejected old claim, a refresh of an already populated inventory, a new ranking and a new claim. Crash detection, lease timeouts and retrying an in-flight job are outside this interval.
- There are 100 full rankings, 1,000 cached rankings and 100 timed placements per row. Percentiles use nearest ranks. The isolated ranking replays a fixed snapshot timestamp to exclude telemetry expiry. Fresh rankings invalidate the cache before timing. Live claims use the real clock, prequeued jobs and one priming claim. The benchmark holds synthetic capacity constant and omits worker execution, replenishment and completion. Redis counter differences subtract one adjacent `INFO stats` probe. Byte counts are approximate.
- This single-host run measures neither independent agent processes across a network nor end-to-end inference. Use the [single-agent comparison](cluster-single.json) to evaluate the throughput regression target separately. The [GPU benchmark](queue-comparison.json) covers actual inference.

## Changing deadlines

The [post-fix replay](cluster-deadlines.json) varied the remaining time on 1,000 calls for each topology, decreasing it from twice the estimated service time to nearly zero. The cache keeps a stable base order and separates on-time and late devices when a duration threshold changes. Previously each distinct remaining time required a full ranking.

| Agents × GPUs | Fresh rank p50, µs | Cached rank p50, µs | Changing deadline p50 / p95 / p99, µs |
| --- | ---: | ---: | ---: |
| 1 × 1 | 20.0 | 1.9 | 2.0 / 2.1 / 2.1 |
| 2 × 1 | 28.0 | 1.9 | 2.1 / 2.2 / 2.6 |
| 8 × 4 | 232.2 | 1.9 | 2.1 / 2.2 / 2.7 |
| 32 × 8 | 1,864.7 | 2.0 | 2.2 / 2.3 / 2.8 |
| 128 × 4 | 4,931.9 | 2.8 | 2.2 / 3.8 / 4.1 |
| 512 × 1 | 5,852.1 | 2.0 | 3.2 / 4.0 / 7.0 |
| 1000 × 8 | 83,378.0 | 2.0 | 2.3 / 3.3 / 3.6 |

The table isolates selection against a fixed snapshot. All simulated devices have the same duration estimate. A separate regression test checks reordering when different devices cross a threshold. On the same run with 8,000 devices, cached selection plus a Redis claim reached 1,648 assignments/s. This excludes inference.

## Single-agent regression check

The [first comparison](cluster-before-tuning.json) showed an 11.58% drop in default-mode throughput and prompted work on the Redis claim path. The [repeat measurement](cluster-single.json) used one real CPU echo worker, 128 jobs per pass, six rounds of ten passes per mode, alternating the order and discarding a warmup per child. Timing ran from submission through the last result.

| Mode | Median jobs/s | Change vs previous |
|---|---:|---:|
| Previous checkout | 1,036.00 | — |
| Current `auto` | 1,027.28 | −0.84% |
| Current forced `cluster` | 960.49 | −7.29% |

The overall median for the default mode stayed within the 5% target. Comparing the median of each group of ten passes against the reference in that same round gives +0.92%, −2.09%, +0.08%, −2.40%, −9.45% and −0.87%. One round exceeded the target. Forcing distributed placement on one device exceeded the threshold overall. The two comparisons had different reference medians. Compare each mode with the baseline from the same run.

### Latest run with batch reservations

Measurements on Windows with Redis 8.12.2 and CPython 3.11.14 used the [same benchmark scripts](scale.md#reproduce) after all other tests had finished. A single CPU worker processed 128 echo jobs per pass in six rounds of ten passes per mode. Median throughput was 1,031.24 jobs/s on the preserved pre-0.4 tree, 1,073.46 in `auto` (+4.09%) and 1,068.35 in `cluster` (+3.60%). All round medians stayed within the 5% regression target.

Seven simulated topologies used real Redis with 100 timed claims each. At 1,000 agents with eight devices each, cached selection and claim reached 1,535.66 assignments/s. The median was 0.625 ms for cached selection and claim and 51.20 ms for a full ranking. Redis rejected all 112 stale snapshots and all seven claims after lease loss. The replay uses an existing ResNet18 profile and measures the scheduler. No model executes during this comparison.

## Batch reservations

Reserving 16 jobs takes one Lua invocation in place of 16 in the same round trip. Each command handles up to 64 jobs with individual quota checks and attempt records.

| CPU echo, jobs/s | Pre-0.4 | `auto` | `cluster` |
| --- | ---: | ---: | ---: |
| First run | 1,040.30 | 1,074.66 (+3.30%) | 1,068.51 (+2.71%) |
| Repeat | 1,023.50 | 1,053.28 (+2.91%) | 1,050.92 (+2.68%) |
| Both runs | 1,030.52 | 1,062.75 (+3.13%) | 1,059.57 (+2.82%) |

With one CPU worker and 120 passes per mode, median throughput was 1,030.52 jobs/s before 0.4, 1,062.75 in `auto` (+3.13%) and 1,059.57 in `cluster` (+2.82%). In both modes all 12 round medians stayed within the 5% regression target relative to the corresponding baseline.

A separate timer covered only `await q.claim_tasks(ids, "local", max_concurrent_batches=1)` in local Redis for 1 / 16 / 64 prequeued jobs. The medians for the preceding 0.4 working tree were 565.0 / 3,739.2 / 14,106.8 µs. The current medians were 555.1 / 2,698.7 / 10,404.8 µs. Four rounds alternated revision order with one warmup and 40 samples per width in each round. Timing excluded submission, execution and cancellation. To repeat the measurement, use `submit_batch` before each sample with model `test`, handler `schedule.quick` and consecutive integers starting at zero. Cancel all admitted jobs after timing. Both baseline source snapshots are local and include changes beyond commit `a71f27f`.

| Agents × GPUs | Fresh selection p50, ms | Cached selection and claim, assignments/s | p50 / p95 / p99, µs | Inventory read, ms |
| --- | ---: | ---: | ---: | ---: |
| 1 × 1 | 0.017 | 1,878.60 | 496.2 / 729.4 / 930.1 | 1.30 |
| 2 × 1 | 0.021 | 1,776.77 | 530.9 / 766.0 / 886.3 | 1.25 |
| 8 × 4 | 0.134 | 1,762.27 | 536.6 / 783.1 / 942.2 | 2.14 |
| 32 × 8 | 0.964 | 1,800.87 | 545.7 / 694.9 / 875.4 | 4.15 |
| 128 × 4 | 2.162 | 1,437.67 | 660.0 / 956.2 / 1,102.3 | 9.67 |
| 512 × 1 | 2.946 | 1,441.38 | 661.9 / 921.8 / 958.8 | 23.76 |
| 1000 × 8 | 49.927 | 1,528.48 | 617.4 / 850.5 / 889.6 | 155.58 |

The Redis simulation accepted all 700 ordinary assignments. Each of 112 races had one winner. Redis rejected 112 stale snapshots and seven attempts after lease loss. For 8,000 devices the interval from explicit departure to the next assignment was 50.9 ms, excluding crash detection. Fresh reads include the remaining TTL and a cluster generation check. Reading an unchanged, unexpired snapshot took one `MGET` and measured 1.68 and 0.83 ms across the two runs.

On the largest topology the preceding run took 119.13 ms for a full inventory read. Two independent runs now took 155.58 and 149.67 ms. Checking the remaining lifetime of all 1,000 reports increased the Redis command count from 10 to 2,011, including operations inside Lua. The table shows the first run. Cached selection and claim in the repeat measured 1,665.76 assignments/s compared with 1,705.03 in the preceding report. Each run times one full inventory read per topology, so host load affects the comparison.

## Reproduce

From the repository root, install the project's development environment and put `redis-server` on PATH. The script starts and reaps only its own disposable children. It accepts no Redis URL.

```bash
python -m scripts.cluster_benchmark --smoke --trials 8 --output smoke.json
python -m scripts.cluster_benchmark --trials 100 --output scale.json
python -m scripts.single_agent_benchmark --include-cluster --baseline-dir ../gpu-utilizer-baseline --rounds 6 --passes 10 --output single.json
```

Point `--baseline-dir` to an unpacked previous source tree including `tests/test_scheduler_handlers.py`. The recorded run used Windows and CPython 3.11.14. Run without other CPU-intensive benchmarks. The paired 128 × 4 and 512 × 1 cases hold device count constant while varying the number of reporting agents.
