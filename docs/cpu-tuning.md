# CPU tuning on a shared host

[Русский](cpu-tuning.ru.md) · [GPU execution](gpu-execution.md) · [Operations](operations.md)

When several GPU workers decode inputs at the same time, each can start a separate team of OpenMP threads. The Redis scheduler can reserve CPU capacity across those workers and measure how changing one setting affects the batch. The feature is off by default.

## Enable the host budget

Set these variables on every participating agent on the same physical host.

```dotenv
ADAPTIVE_CPU=true
CPU_BUDGET=8
SERVER_ID=inference-01
```

Use the same Redis database and `SERVER_ID` for all agents on that machine. Reservations for dispatch and model warmup share `gpu_utilizer:v2:cpu:host:<server_id>` across queue namespaces. Redis ACLs must permit access to this key. The default ID is the hostname. Containers may have different hostnames. Give separate machines distinct IDs. Agents with `ADAPTIVE_CPU=false` and standalone local queues do not participate.

The budget is capped by the detected logical and physical cores, process affinity and Linux cgroup CPU quota where available. Fractional quotas are rounded down to at least one slot. The most restrictive live agent limit wins. The manager reports the NUMA node count when available. It does not pin threads to nodes.

Before claiming jobs the scheduler reserves an idle worker and uses a Redis script to check the agent lease and the host's available slots. It counts concurrent preparation, compute and finalization stages and multiplies by the library thread count. A single microbatch needs the largest stage width. Concurrent stages need extra slots.

The agent renews CPU reservations with its heartbeat, including during graceful shutdown. Idle workers release their shares on the next admission or heartbeat. If a stricter agent joins, running work can finish while new admissions obey the smaller limit. A busy agent that loses its lease cannot renew the expired share. Each agent has its own expiry.

After replacing a child process the scheduler rechecks the worker reservation, ownership, handler settings and available slots. If replacement fails, an admission is cancelled or the Redis reply is lost, the scheduler tries to release the unconfirmed share immediately. During a Redis outage cleanup can take until the next successful heartbeat or lease expiry.

When space is tight the manager retries at minimum automatic settings. If a fixed setting still cannot fit, the job stays queued. Lower the fixed widths or increase the available budget. Reservations are estimates. Unmanaged native threads, external programs and agents on separate Redis databases can still consume CPU.

## Allow parallel callbacks

This example accepts one comma-separated string per job. It uses a CPU calculation so it can also run in a CPU worker. Register the module through `HANDLER_MODULES`.

```python
from gpu_utilizer import gpu_task


def decode(ctx, data):
    return data.split(",")


def prepare(ctx, fields):
    return [float(x) for x in fields]


def encode(ctx, value):
    return {"sum": round(value, 3)}


@gpu_task(
    "signals.sum",
    batch_size=16,
    microbatch_size=4,
    decode=decode,
    decode_workers="auto",
    prepare=prepare,
    prepare_workers="auto",
    prefetch="auto",
    max_preparing_batches="auto",
    ready_queue_size="auto",
    finalize=encode,
    finalize_workers="auto",
)
def run(ctx, values):
    return [sum(row) for row in values]
```

| Registered option | Range | Work covered |
| --- | --- | --- |
| `decode_workers` | 1–16 | Independent artifact reads and optional per-item `decode` calls |
| `prepare_workers` | 1–16 | Per-item `prepare` calls after decoding, including reads when no separate decoder is configured |
| `prefetch` | 0–4 | Additional microbatches to prepare inside a dispatch |
| `max_preparing_batches` | 1–5 | Microbatches concurrently decoding, waiting for space or preparing |
| `ready_queue_size` | 1–5 | Slots for microbatches entering preparation through handoff to the compute thread |
| `finalize_workers` | 1–16 | Independent per-item `finalize` calls |

An integer fixes the value. Thread counts and prefetch default to 1. When omitted, both queue limits follow the prefetch window. Without a decoder or explicit queue controls the worker uses its original combined read and prepare path. An agent with tuning disabled treats `"auto"` as 1. Only trusted handlers can set these options.

Parallel callbacks must be thread-safe and CPU-only. Keep model access in the handler. Each parallel finalizer sees only its own context and result. The worker preserves result order, waits for running callbacks on failure and cancels pending callbacks where possible. Before middleware forces serial input processing with at most one microbatch of lookahead. After middleware forces serial finalization.

### Bounding the input pipeline

The window holds the current microbatch plus at most `prefetch` successors. For example, with `prefetch=4`, `max_preparing_batches=2` and `ready_queue_size=1`, five batches can be scheduled, two can enter the CPU pipeline and only one can hold a prepared output slot. The worker reserves slots in input order before calling `prepare`. If decoding is the final stage, the reservation precedes `decode`. Only one transfer to the GPU is staged ahead.

The limits count microbatches. Intermediate decoded objects can still occupy RAM while waiting for a slot. Limit input sizes and choose a suitable microbatch width. When decoding and preparation can overlap on different batches, the host reserves both sets of threads. Serial stages share the larger reservation. With one available slot and automatic controls, the stages run serially without prefetch.

Worker metadata includes `peak_preparing_batches`, `peak_ready_slots` and `cpu_decode_seconds` for the split pipeline. The trial window reports `decode_ms`. Decode time overlaps the inclusive `prepare_ms` measurement. Adding them would count part of the work twice.

## How a trial is evaluated

With `prepare_workers`, `max_preparing_batches` and `ready_queue_size` all set to `"auto"`, a fresh profile starts with up to four preparation threads within the CPU budget. A handler that also enables automatic batching, concurrency and prefetch can use the current and next microbatch to size this pool. A worker keeps at most one spare pool for each automatically changing input stage. Only one size runs at a time. This avoids starting new threads every time two handlers alternate.

### Joint trials on a GPU

Enable automatic scaling, adaptive scheduling and `ADAPTIVE_CPU`. Register the handler with `batch_size="auto"`, `concurrency="auto"`, `prepare_workers="auto"` and `prefetch="auto"`. The scheduler compares two execution profiles under sustained demand.

- **pipeline** uses the learned batch limits, collection wait and CPU settings. Prefetch can overlap preparation with computation.
- **parallel** starts when another worker actually joins the GPU. The scheduler divides the handler's batch limit across workers, rounds up and leaves room for one microbatch. Request, memory and concurrency limits still apply. It skips the collection wait, divides the preparation threads across workers and disables prefetch when a dispatch fits in one microbatch.

The scheduler compares acknowledged jobs per second across all workers on the device. It uses at least 24 warm batches for a fully automatic baseline and 48 to confirm an expansion. A candidate must gain at least 3%, pass the service latency and VRAM checks, and keep the p95 of queue plus execution time within 125% of baseline at comparable backlog. When the parallel trial loses, the ordinary pipeline gets a turn at the same worker count if the time and memory budgets permit. Pressure or OOM takes precedence. Manual settings stay in effect.

For a small continuously replenished queue, the scheduler can try another worker even if the current backlog alone would drain during startup. This requires multiple independent batches, at least 24 completed jobs, two queue lengths of work and at least five seconds of sustained demand covering twice the estimated startup and warmup time. Idle periods reset this evidence. In `scheduler.snapshot()["metrics"]["scheduling"]["devices"]`, inspect `execution_profile`, `sustained_s`, `response_p95_ms`, `reason` and `observed_batch_loss`.

### Replica trial history

The following controls and diagnostics describe the current checkout. For each eligible GPU the scheduler prices process startup plus the cold loads of the distinct queued model versions and precisions. It counts a shared initialization cost once and excludes weights already included in startup. The `startup_ms` map reports process and IPC overhead, library and handler imports, explicit CUDA setup and startup weights. The separate `first_batch` value measures the first successful dispatch after startup, including computation and any lazy initialization. These parts may overlap loader measurements. The scheduler checks whether dividing the batch limit would fragment a mixed queue. At 25% projected loss or more it tries the ordinary pipeline first.

The time budget starts at launch. It includes the estimated startup and warmup plus four baseline windows, with a minimum of 5 seconds and a maximum of 60 seconds. If throughput drops below 75% of baseline after the grace period, the scheduler can end the trial early. The new worker finishes its existing claims before retirement. The trial timeout bounds the scaling decision. A running job still has its own execution timeout.

With `PERSIST_PROFILES=true` (default), the agent saves up to 64 completed trials per GPU in Redis with a seven-day expiry. The device identity, CPU type and budget, runtime settings, handler registrations and worker count scope the history. It stores hashes of computation signatures and their shares, plus rate, backlog and costs. No input values or owner IDs enter the history. A match needs at least 80% overlap in the measured workload, backlog within a factor of two and throughput within a factor of 1.5. After a rollback, comparable demand normally waits 30 minutes before trying again. A larger forecast can justify an earlier trial. A previous success only suggests which profile to try first.

Inspect `trial_history`, `last_trial`, `trial_budget_s` and `probe.previous` in the device report. `previous_rollback` explains a deferred attempt. `probe_throughput` and `probe_timeout` distinguish a slowdown from a trial that exhausted its budget. Saving happens on a heartbeat and on clean shutdown. An unavailable Redis instance or a crash before the next write can lose recent evidence.

### Measure a handler before deployment

Run these commands from a checkout with the [example handler](../README.md#enable-joint-tuning) saved as `tasks.py` and a JSON array such as `[[1, 2], [3, 4], [5, 6]]` in `rows.json`. Use a trusted module with independent, repeatable inputs. Warmup and the timed trials invoke real code, including any external side effects. Redis is temporary and isolated. The command needs `redis-server` on PATH or Docker with a cached `redis:7-alpine` image. The example runs on CPU. For GPU workloads use a CUDA-enabled environment, omit `--device cpu` and select the visible ordinal with `--gpu-id`.

```shell
gpu-util optimize --device cpu --handler tasks:sum_rows --inputs rows.json --jobs 64 --repeats 3 --output measurements.json
gpu-util recommend measurements.json --jobs 10000 --hourly-rate 0.50 --warm
```

The optimizer warms each process, cycles through the inputs in order and measures one burst per run from submission through result delivery. It searches up to `--max-workers` processes (default 2), several widths bounded by the registration, job count and `--max-batch-size`, and automatic preparation and prefetch settings. It ranks the median warm jobs/s. `--max-p95-ms` must hold in every run of the winning configuration. A timeout, failed job or unsatisfied latency limit leaves the applied profile untouched. The report lists modes that never used every requested worker under `unused_worker_modes` and excludes them from ranking. Check the accuracy of custom model outputs separately.

Add `--apply` to the optimization command to write `.gpu-utilizer.optimized.json` atomically. Use `--profile PATH` and set `OPTIMIZATION_FILE` on the agent for a custom path. Restart the dedicated Redis agent with just that module in `HANDLER_MODULES` and one matching device. Set `WORKER_CPU_THREADS=1` to match the benchmark’s library thread count. The profile fixes the pool size for the whole agent and caps the selected handler's batches and automatic CPU settings. The configured worker range and fixed handler limits still apply. A CPU-only profile is ignored on agents reporting a physical GPU. Local Python queues and the private launcher ignore these files. Move the file aside to resume online tuning. Recalibrate when the code, weights or input distribution changes.

### Per-handler CPU trials

A baseline consists of 24 successful batch observations. The manager changes one control, then collects 24 more. It skips cold model loads and resets the comparison after a failure or a change in batch width or worker count. Below 256 MiB available RAM, automatic settings drop to the minimum. Thread counts grow by up to a factor of two. Prefetch and the two microbatch limits increase by one. The automatic library thread cap is 8.

The manager limits new trials to the parallel work available in the observed batch. For example, a batch of three inputs split into microbatches of two leaves one successor to prefetch. With one input per microbatch and prefetch disabled, additional decode or preparation threads would have no work. Manual settings still reserve their full configured width.

The candidate must improve service throughput by at least 3%. The following safeguards also have to hold.

| Metric | Upper bound |
| --- | --- |
| Batch service p95 and p99 | 105% and 110% of baseline |
| Sampled worker RSS | 120% of baseline plus 64 MiB |
| Pinned transfer pool | Baseline plus 32 MiB |
| Average gap between CUDA batches | Greater of 125% of baseline and baseline plus 5 ms |
| Process CPU seconds / service seconds | 115% of reserved slots |

On rejection the worker returns to the previous settings. One observation window separates decisions from the next baseline. The measured latency excludes queue waiting and replacement time. Short windows, changing inputs and a cold model cache can make end-to-end results differ. Check the actual workload before deploying a profile widely.

`WORKER_CPU_THREADS` fixes the child process's OpenMP and MKL limit. Otherwise explicit `OMP_NUM_THREADS` or `MKL_NUM_THREADS` disables library trials. The reservation uses the larger of the MKL limit and the product of nested OpenMP team sizes. For example, `OMP_NUM_THREADS=2,3` reserves six threads per concurrent callback.

With no override the manager starts at one thread. A change replaces a drained, exclusively reserved child before the next claim. This discards its model cache. For PyTorch loaded during handler import the child sets intra-op threads and requests one inter-op thread at startup. A late import inherits the child environment. Libraries with an already initialized pool may keep their own settings.

## Inspect decisions

Read `scheduler.snapshot()["metrics"]["cluster"]["cpu"]`. The report includes host topology, effective budget, reserved slots, free RAM, worker and GPU counts and up to eight profiles. Each trial shows its current and accepted settings, sample count, last measured window, reason and rollback count. `stats.blocked` counts refused CPU admissions. `stats.oversubscription` counts completed windows with measured CPU usage above 115% of the reservation. Missing hardware counters limit what can be detected.

The profile key hashes the CPU topology and limits, GPU type and MIG identity, handler and its registration, model, version, precision, requested batch size, framework, task type, data format, batch key and the `shape` and `dtype` tags. Use `shape` to separate substantially different input shapes. Redis stores stable settings and the most recent decision window under `<namespace>:cpu:profile:<digest>` for 30 days after a save. Changes are flushed on refresh or shutdown. An unfinished trial is never restored.

[Tests](../tests/test_cpu_tuning.py) exercise controlled observation windows, shared Redis admission, worker replacement and callback cleanup. They do not establish a speedup for a particular model.
