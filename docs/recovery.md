# Recovering a Redis-backed queue

[Русский](recovery.ru.md) · [Operations](operations.md) · [Fault tests](../scripts/fault_recovery.py) · [Measurements](benchmark-recovery.json) · [Short drill](#short-drill-results)

A successful submit acknowledges a job ID. A worker can record a payment, upload or notification and die before committing the result. A retry then repeats the handler. Store a stable business key and the effect **in the same transaction** at the destination, or use the destination's idempotency API. Reuse that key across retries and restores. A queue submission key and an attempt token protect different operations. Neither provides exactly-once external writes.

## Run a drill

Use a local Docker Engine with Linux containers. From the repository root run the two-minute smoke first. On Linux use `python3 scripts/run_recovery.py` with the same options. The overnight run is a separate, explicit command.

```powershell
.venv\Scripts\python.exe scripts\run_recovery.py
```

Start the eight-hour run manually when the machine is available.

```powershell
.venv\Scripts\python.exe scripts\run_recovery.py --hours 8
```

For a separate GPU smoke with a CUDA 12 compatible NVIDIA driver and GPU access in Docker, run `.venv\Scripts\python.exe scripts\run_recovery.py --cuda`. This uses CuPy on GPU 0 and runs the two policies **sequentially**, 120 s each plus startup and recovery. VRAM here measures the worker's CuPy pool. Keep `--cuda` on resume. Adding `--hours` sets the duration **per policy**.

- Without `--cuda` the two CPU containers run concurrently, one per AOF policy. Only `--cuda` grants access to GPU 0. The image build downloads dependencies. At runtime there is no external network, no host port and no connection to an existing Redis. Each private volume contains Redis, the independent SQLite witness and checkpoints. Names are printed at launch.
- A fresh run refuses an existing directory. For a second smoke add `--name smoke2`. To pause, stop **only the active containers printed for this run** with `docker stop -t 150 NAME` for each. Allow the active injection and drain to finish. With CUDA, the second container may start after the first stops. Resume a CPU night run with `.venv\Scripts\python.exe scripts\run_recovery.py --hours 8 --resume`. Keep the original image, volumes and the entire run directory with `run.json` and `*.started` markers. The default CPU night directory is `.bench-cache/recovery/night/`. A completed mode reuses its report. A missing ledger for a started run or an incompatible manifest stops the run.
- To rehearse pause and resume, run `--name drill --stop-after 38`, then `--name drill --resume`, omitting `--hours` both times. Read `everysec.json` and `always.json` in `.bench-cache/recovery/<name>/`. `PAUSED` is a checkpoint. Only `PASS` after the full duration and the clean restore counts as success. The volume holds `/witness/run/ledger.db` and its WAL. Keep them private and together.
- Each mode offers four jobs/s for the requested **active** duration. A complete eight-hour run plans 115,200 ordinary jobs per mode, plus probes. At minutes 6, 14, 22, 40 and 49 of each hour it kills its own worker after an unkeyed write, repeats with a keyed write, kills its agent, kills its Redis, then drains and replaces its agent. The smoke compresses these events into 120 s. The last exercise replaces the process on the **same build**. Cross-version compatibility needs a separate rehearsal.
- On Linux, run `python -B -m scripts.fault_recovery --revision "$(git rev-parse HEAD)" --output .bench-cache/faults.json` in the development environment with `redis-server` on PATH. Use `--aof-only` for the [dedicated CI check](../.github/workflows/ci.yml). The runner owns its processes, disables CUDA for these CPU tests and records PASS, FAIL and SKIP separately.

## Operator checklist

1. **Prepare a recovery point.** Record the release, configuration, queue namespace, UTC cutoff, durability policy, result TTL, pending/running counts and a ledger of acknowledged job IDs and result fingerprints outside Redis. Include artifact files and the business-key ledger in the backup plan. Protect secrets separately. Make sure the oldest evidence has not expired.
2. **Quiesce writes.** Pause producers, schedules and webhooks that enqueue work. Drain agents while watching running attempts. On a server with an embedded pool use `gpu-util admin drain 0 --timeout 120`. A timeout leaves the device in maintenance. On a cluster use `gpu-util cluster drain AGENT_ID DEVICE_UUID` and verify the actual device state. Stop standalone agents gracefully within `SHUTDOWN_GRACE`. Wait until there are no running jobs, then stop the remaining writers.
3. **Back up.** Inspect `INFO persistence`, `CONFIG GET dir` and `CONFIG GET appenddirname` on the intended instance. For a dedicated Redis 7+ server with AOF, wait for a successful write and no rewrite in progress. Stop it cleanly and copy the **whole** append-only directory including its manifest, base and incremental files. Keep checksums, config, permissions and a separate immutable copy off the host. For managed or shared Redis use the provider's consistent backup procedure. See [Redis persistence and backup](https://redis.io/docs/latest/operate/oss_and_stack/management/persistence/#backing-up-aof-persistence).
4. **Restore offline.** Use a clean directory, matching Redis configuration and a private endpoint with producers and workers disconnected. Verify checksums and ownership before startup. Check the log, `PING`, persistence status, namespace and expected counts. Compare every retained acknowledged ID and every terminal result with the external ledger. Reconcile uncertain external effects at their destination before replaying anything. Do not repair a damaged AOF in place.
5. **Upgrade or roll back.** Capture the backup first. Start one agent on the chosen pinned build and verify handlers, registry ownership, artifact access and quotas with a known control job in an isolated namespace. On failure drain that build and restore the prior image, handlers and configuration. If data compatibility is uncertain, rehearse the prior build on the isolated copy. A rollback of Redis can discard newer acknowledgements and resurrect completed work. Reconcile the entire interval before cutover.
6. **Resume.** Ensure a single authoritative Redis and no previous writers. Use `gpu-util admin resume-gpu 0` or `gpu-util cluster resume AGENT_ID DEVICE_UUID` as applicable. Verify a routed canary, returned ID, expected output and one keyed effect. Admit traffic gradually, resume schedules once, and compare the next two steady intervals to the reference.

## When to intervene

These are drill thresholds. Select production windows and limits for the workload, lease settings and retention period.

| Symptom and trigger | Action | Recovery check |
|---|---|---|
| AOF write status differs from `ok` or delayed fsync counter rises in consecutive windows | Limit writes, inspect free disk space and storage latency, preserve the last good copy | Two windows with healthy writes and no growing delay, followed by a clean-copy audit |
| Missing receipt, changed terminal result or nonzero `effect_errors` | Stop replay and writes. Compare the witness, Redis and sink by key and timestamp. Account for TTL expiry separately | Zero unexplained discrepancies, including cancelled parents and blocked children |
| Old attempt accepted or duplicate keyed effect | Quarantine the handler. Verify fencing, destination uniqueness and atomicity before retrying | A forced stale commit fails and one business key has one effect |
| Ready count grows for two windows or claims remain past lease plus reaper interval | Check agent and device leases, errors, available VRAM and retry budgets. Replace only the failed component | A new attempt finishes, old attempts fail and backlog returns to baseline |
| No successful post-fault arrival for 100 s, or sustained rate not reached | Check process readiness, queue health and handler time separately. Keep producers limited | Two consecutive 3 s windows each complete at least 90% of offered work within 3 s |
| Rising RSS, VRAM, file descriptors, threads or p99 in three matched steady windows | Compare `samples` for the same phase, load, model set and retention. Inspect cache and AOF growth before draining a suspect worker | New matched windows stabilize without missing jobs or higher retry rates |

## What the drill measures

An independent SQLite ledger records intent before submission, acknowledged job IDs, completion payloads, executions and external effects. It compares all pre-fault receipts and rereads the full set from a fresh AOF copy after shutdown. RPO counts lost receipts and the interval from the earliest loss to the audit cutoff. A changed result is a separate integrity failure.

Acknowledgement latency runs from the start of submission to the returned ID. End-to-end latency runs from scheduled arrival to the observed result, including submission delays, backlog and polling. Both cover ordinary jobs only. During Redis restart the harness pauses submission and result polling while the agent remains active.

RTO starts at injection and measures the first successful response to a job due after the fault and the end of two consecutive 3 s windows. Each window must contain at least 11 such responses with latency at most 3 s. Redis readiness is checked separately by verifying a new process, the AOF settings and `PING`. The job lease is 3 s and the agent lease is 15 s. Inspect both recovery times even on a `PASS`. The overall verdict checks integrity and completion without enforcing a latency target.

A process crash preserves the host kernel, disk and filesystem cache. A power cut, disk loss, failover or complete loss of the host requires a separate environment and a witness on a different failure domain. No such test was run here.

## Short drill results

30 December 2026, source revision `c9c00c5`. The [sanitized record](benchmark-recovery.json) includes individual test and event results. This revision predates the additional guard for finalizing cancelled batch items. The drill ran single jobs with batching disabled. The eight-hour run was skipped.

**All four trials restored 504 of 504 acknowledged jobs each.** Each trial included 480 ordinary jobs and 24 probes. Of these, 502 succeeded, one was cancelled and its child returned `DEPENDENCY_FAILED`. Every audit, including the final restore from a clean AOF copy, found zero lost receipts and zero changed results. Observed RPO was 0 s.

Killing the worker after a write caused the handler to run twice. SQLite recorded two effects without a business key and one with a unique key. Each trial had three repeat executions. The queue rejected all three stale replies after worker and agent failures. The in-flight job ran once during the drained replacement on the same build.

### Individual fault tests

- Linux, CPython 3.12.16, Redis 8.0.2 — **102 PASS, 0 FAIL, 2 SKIP**. The two skips were CUDA and Windows file sharing.
- Independent [AOF test](../tests/test_fault_aof.py) repeat — **1 PASS**. The same test already counts toward the 102. The test killed Redis with `everysec` immediately after a 32-job batch acknowledgement. Restart preserved one result, one lease and 32 pending jobs. In 2.053 s from the fault the test reclaimed the expired job, rejected the old reply and verified all 34 results.
- Windows, CPython 3.11.14 — **PASS** for busy staging file cleanup after unlocking and separately **PASS** for CUDA on an RTX 3070 with PyTorch 2.16.0+cu132. The test injected an OOM exception after a real kernel launch without exhausting VRAM. A retry in the same runtime returned the correct answer.

### Latency and recovery

Linux x86-64 containers, CPython 3.12.16, Redis 8.0.2, redis-py 8.2.1. One trial per device and policy ran for 120 active seconds at four jobs/s. Both CPU modes ran concurrently. Each paused at 38 s and verified 158 receipts on `--resume`. The CUDA modes ran sequentially without pausing on an RTX 3070, GPU 0. Ordinary jobs doubled an integer and waited 8 ms. On GPU, CuPy 14.2.0 added a 256 × 256 `int64` array to itself.

| Worker and AOF | Ack p50 / p95 / p99, ms | End-to-end p50 / p95 / p99, s | Redis ready, ms | Sampled peak pending |
|---|---|---|---|---|
| CPU `everysec` | 2.04 / 3.93 / 6.15 | 0.028 / 10.374 / 15.040 | 68.5 | 53 |
| CPU `always` | 4.02 / 6.19 / 9.32 | 0.032 / 10.485 / 15.061 | 40.1 | 53 |
| CUDA `everysec` | 1.98 / 3.48 / 5.07 | 0.029 / 10.983 / 15.644 | 69.1 | 62 |
| CUDA `always` | 3.71 / 5.30 / 6.78 | 0.033 / 11.235 / 15.843 | 68.7 | 62 |

Seconds from injection to **first response for a new arrival / end of two stable windows**. Agent loss took the longest to recover from.

| Event | CPU `everysec` | CPU `always` | CUDA `everysec` | CUDA `always` |
|---|---|---|---|---|
| Worker, no key | 2.01 / 6 | 2.01 / 6 | 2.53 / 6 | 2.76 / 6 |
| Worker, keyed | 1.83 / 6 | 1.85 / 6 | 2.73 / 6 | 2.71 / 6 |
| Agent | 16.12 / 21 | 16.13 / 21 | 16.72 / 21 | 16.91 / 24 |
| Redis | 0.88 / 6 | 0.90 / 6 | 0.90 / 6 | 0.92 / 6 |
| Drained replacement | 5.64 / 9 | 5.71 / 12 | 6.17 / 12 | 5.49 / 9 |

Medians over matched 5 s intervals, early → late. Samples had zero pending and running jobs and a completion rate within 10% of target. With about 20 responses per interval, p99 is close to the maximum. Redis memory is `used_memory`. The CuPy pool peaked at 1 MiB in both CUDA modes. This excludes other GPU allocations.

| Worker and AOF | Windows per phase | Worker RSS, MiB | FD / threads | Redis, MiB | Redis, % of one core | p99, ms |
|---|---|---|---|---|---|---|
| CPU `everysec` | 5 | 83.1 → 83.5 | 10 / 1 → 10 / 1 | 2.79 → 3.85 | 1.17 → 1.21 | 31.6 → 34.3 |
| CPU `always` | 5 | 83.4 → 83.6 | 10 / 1 → 10 / 1 | 2.75 → 3.82 | 1.35 → 1.42 | 37.4 → 37.2 |
| CUDA `everysec` | 5 | 232.5 → 232.6 | 26 / 4 → 26 / 4 | 2.69 → 3.79 | 1.19 → 1.25 | 34.2 → 33.3 |
| CUDA `always` | 5 | 232.7 → 233.0 | 26 / 4 → 26 / 4 | 2.73 → 3.80 | 1.59 → 1.39 | 36.7 → 37.5 |

After forced agent termination, Python’s `resource_tracker` reported five semaphores to clean up at container exit. These short trials on a shared host cannot establish whether resources accumulate over hours or which `appendfsync` policy performs better.
