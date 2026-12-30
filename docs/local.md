# Running jobs with `@gpu`

[Русский](local.ru.md) · [Getting started](../README.md) · [Inference adapters](adapters.md) · [GPU execution](gpu-execution.md) · [Server operations](operations.md)

For applications, use the [Redis server with Docker Compose](../README.md#quick-start). This guide starts with the in-process queue for experiments. With no server selected, `@gpu` keeps jobs in memory until Python exits.

Start with [the example](../examples/zero_config.py) in a checkout of this repository. Use Python 3.11 or newer and uv. Leave `GPU_UTIL_URL` unset for local execution.

```shell
uv sync --locked
uv run --no-sync python -m examples.zero_config
```

```text
49
[1, 4, 9, 16]
```

The first line comes from a single job. The second comes from four jobs collected in input order. The example uses integer arithmetic and runs on a CPU. To use a GPU, the function must perform GPU operations, as in the [PyTorch example](#model-loading-and-warm-up).

## Choose where the work runs

| Mode | How to select it | Where the work and data live |
| --- | --- | --- |
| Direct call | `square(3)` | Python calls the original function immediately in the caller's thread. |
| In-process queue | `square.delay(3)` with no server selected | Worker threads share objects and a model cache in this Python process. The queue opens no ports and needs no Redis instance. |
| Temporary server | `gpu-util run examples.zero_config --server` | A loopback gRPC service and a private Redis instance last for this command. A separate worker process imports the module. |
| Existing server | `square.using(client)`, `gpu.connect(...)` or `GPU_UTIL_URL` | The SDK sends the handler name and inputs to the API. Agents claim jobs from Redis. Install the handler on the worker hosts. |

The [decorator](../gpu_utilizer/easy.py) registers a handler when its module is imported. It starts no workers and loads no weights at import time. Put the submission code behind the main guard so importing the module in a worker cannot submit more jobs.

```python
from gpu_utilizer import gpu


@gpu
def square(value: int) -> int:
    return value * value


if __name__ == "__main__":
    print(square(3))                           # 9
    print(square.delay(7).get(timeout=10))     # 49
    print(square.map(range(4)).get())          # [0, 1, 4, 9]
    gpu.shutdown()
```

## Jobs, groups and async callers

`delay(value)` returns a job. `map(inputs)` creates one job per input. A group can span several invocations of the handler. Read individual jobs by index or use `group.get()` for all values under one timeout.

```python
import asyncio

from examples.zero_config import squares
from gpu_utilizer import gpu


async def main():
    job = await squares.adelay(5)
    print(await job.aget(timeout=10))          # 25
    group = squares.map([7, 2, 4])
    print(await group.aget(timeout=10))        # [49, 4, 16]
    print(group[0].result().batch_size)
    print(gpu.status()["profiles"])


if __name__ == "__main__":
    try:
        asyncio.run(main())
    finally:
        gpu.shutdown()
```

- `await fn.adelay(value)` waits for submission. `await job.aget()` waits for the value. In a notebook with a running event loop, use `await main()` directly. For a remote group, `map()` submits synchronously. Use `await asyncio.to_thread(fn.map, inputs)` when the event loop must remain responsive.
- [Local handles](../gpu_utilizer/local_jobs.py) support `info()` for a state snapshot and `result()` on a job for execution details such as `worker_id`, `batch_size`, `queue_time`, `execution_time` and `model_cache_hit`. Times are in seconds. A failed local job raises the handler's exception when read.
- A wait timeout leaves the job running. `job.cancel()` can cancel a queued local job. `group.cancel()` returns the number cancelled. Running Python calls continue.
- The [local queue](../gpu_utilizer/local.py) accepts up to 10,000 pending jobs per process. Inputs stay in memory by reference. Avoid mutating them until execution finishes. Local jobs and results are lost if the process exits.
- Call `gpu.shutdown()` from outside the handler to drain work, release the queue's model references and clear profiles. The next local submission starts a fresh queue. Nested local submissions raise an error to prevent deadlocks. Call the helper function directly instead.

## Batching and memory

```python
from gpu_utilizer import gpu


@gpu(batch_size=16, max_batch_wait_ms=5, memory="2GB", concurrency=None)
def squares(values):
    return [v * v for v in values]


if __name__ == "__main__":
    print(squares([2, 3]))                     # [4, 9]
    print(squares.delay(2).get())              # 4
    print(squares.map([2, 3]).get())           # [4, 9]
    gpu.shutdown()
```

An explicit `batch_size` changes the function's contract. The handler receives a **list**, including for `batch_size=1` or a single queued job. Return a list or tuple of the same length and order. The queue distributes values back to the individual jobs. A handler exception fails all the jobs in that invocation.

| Decorator option | Behavior |
| --- | --- |
| `batch_size` | Omit for one value per call. An integer from 1 to 1,024 sets a ceiling. `"auto"` starts at one locally and can grow to 32. |
| `max_batch_wait_ms` | Wait for compatible inputs for up to 5 ms by default, measured from the first submission. A full batch can start immediately. |
| `concurrency` | Defaults to `"auto"`. Local execution starts at one call per handler per device. At most four calls can run per device across handlers. A positive integer is shorthand for `max_concurrent_batches`. |
| `max_concurrent_batches` | Number of simultaneous batches of this handler across local devices or across agents in the Redis namespace. One batch can contain many inputs. |
| `max_inflight_jobs` | Number of individual inputs running for this handler, including all members of active batches. |
| `memory` | Working memory per input. `"auto"` uses observations when available. Integers are MiB. `"2GB"` and `"2 GiB"` both mean 2,048 MiB. Fractional sizes round up to a whole MiB. |
| `model_memory_mb` | Estimated size of weights on a cold load, separate from working memory. Defaults to zero. |
| `name`, `model` | The handler name normally uses the module and qualified function name. The model name defaults to the handler name. Use stable explicit names when importing the same code under different paths. |
| `priority`, `queue` | Priority defaults to `interactive`. The local queue considers priority and arrival time. Named queues route work on a server. |
| `replace` | Set to `True` to replace a registered handler deliberately. The local queue resets the profile for a new handler and refreshes weights loaded by the original handler. Use distinct model names when sharing a cache across handlers. |

Per-call overrides accepted locally include `priority`, `group_id`, `version`, `tags`, `batch_key`, `allow_batching`, `max_batch_size`, `max_batch_wait_ms` and `memory_mb` or `memory_estimate`. A request can also lower `max_concurrent_batches` or `max_inflight_jobs` for its own admission.
Use `allow_batching=False` to isolate an input. Use `batch_key` to distinguish formats that share a shape. The queue checks tensor shape, dtype and device when available. For lists and tuples it checks the structure of every element, including nested sequences. For remote submissions, the SDK derives a [batch key](../gpu_utilizer/input_shapes.py) from the input structure unless you supply one. For encoded files such as JPEG bytes, supply `batch_key` for the decoded format or use a handler that resizes images.

**Local and server limits** apply to the same units. With `@gpu(batch_size=16, concurrency=1)`, one batch of up to 16 jobs can run at a time. With `max_concurrent_batches=2, max_inflight_jobs=20`, a full batch of 16 leaves room for four more jobs in a second batch. The available workers, memory and quotas can reduce these numbers.

With `concurrency=None` local execution allows one call per device and the server has no extra batch cap. Redis still counts each job against `HANDLER_LIMITS` and owner quotas. Set the same limits on all workers serving a handler.

## Model loading and warm-up

Set `MODEL_CACHE_MB` and `MODEL_CPU_CACHE_MB` before the first local job to limit cached weights per GPU and the corresponding host copies. The defaults are unlimited GPU cache and no automatic CPU offload. Declare the size of your weights with `model_memory_mb`. Batches using the same weights can share them. If a new model would displace weights still in use, its batch waits for capacity. A CPU copy still needs GPU space when restored. See [weight caching and layer streaming](gpu-execution.md).

Install the optional PyTorch dependencies for this example.

```shell
uv sync --locked --extra pytorch
```

The first request initializes the weights and runs a real inference. Use representative inputs without external side effects when warming up a model.

```python
from gpu_utilizer import gpu


def load_weights():
    import torch

    device = gpu.device() or ("cuda:0" if torch.cuda.is_available() else "cpu")
    return torch.tensor([0.25, 0.75], device=device)


@gpu(model="weighted-score", loader=load_weights, batch_size="auto", concurrency=None)
def score(weights, rows):
    import torch

    with torch.inference_mode():
        data = torch.as_tensor(rows, device=weights.device, dtype=weights.dtype)
        return (data @ weights).tolist()


if __name__ == "__main__":
    try:
        score.delay([0, 0]).get(timeout=60)
        jobs = score.map([[1, 2], [2, 3]])
        print(jobs.get(timeout=30))            # [1.75, 2.75]
        print(jobs[0].result().worker_id)
    finally:
        gpu.shutdown()
```

`loader` is a synchronous callable with no required arguments. On a cache miss the worker calls it and passes the returned object as the first argument of the handler. Direct Python calls still take both arguments. Keep heavyweight imports inside the loader or handler.

- Each local device has a [model cache](../gpu_utilizer/memory/residency.py) keyed by model name, version and precision tag. Concurrent local threads on that device share weights. Choose distinct model names for incompatible loaders. Server workers have separate process-local caches.
- One warm-up job covers only the device and process that executed it. For startup preloading on a server, use `@gpu_model` and `MODEL_WARMUP` as described in [server operations](operations.md).
- `gpu.device()` returns `"cpu"` or a logical CUDA ordinal such as `"cuda:0"` inside a local invocation, including its loader. It returns `None` outside local execution. The example checks the worker's own CUDA visibility in that case.
- The local queue uses the CUDA driver and NVML to find visible devices. It selects CPU if it cannot discover a GPU. Set `CUDA_VISIBLE_DEVICES=-1` before launching Python to exercise the CPU path. Your handler must support the selected device.

### Reading tuning profiles

`gpu.status()` inspects the current process. Before the first job it returns `{"running": False}`. During execution, inspect `queued`, `active`, `completed`, `failed`, `batches`, `models` and `profiles`. Profiles are separate per handler, version, precision and device. The queue keeps up to 256 recently used profiles and separates model variants, input structures, `batch_key` and the `shape` and `dtype` tags. For encoded bytes, pass the decoded dimensions in `batch_key` to distinguish large images from small ones.

The [local tuner](../gpu_utilizer/local_tuning.py) compares throughput across consecutive full invocations while more work waits. It tries a larger batch or one more concurrent call at a time. If throughput improves by less than 3%, it restores the prior limits and waits 30 seconds before trying that change again. A few isolated requests may never trigger a trial.

A local out-of-memory error fails the affected call without retry. For 60 seconds that profile allows one concurrent call with at most half the failed batch size, rounded down to at least one. Other profiles keep their settings. After the cooldown fixed limits return and automatic tuning can grow again under load. Memory estimates still constrain admission.

## Try a temporary server

Run either command at the repository root with `GPU_UTIL_URL` unset.

```shell
uv run --no-sync gpu-util run examples.zero_config
uv run --no-sync gpu-util run examples.zero_config:main --server
```

The first command calls `main()` using the in-process queue. The second exercises the SDK, authentication, Redis and an isolated worker. Both print the same two lines. The entry point can be a synchronous or asynchronous function with no required arguments. Only run trusted modules.

For `--server`, put `redis-server` on `PATH` or use a local Docker daemon with `redis:7-alpine` already available. The [temporary Redis launcher](../gpu_utilizer/local_redis.py) disables persistence. The [command](../gpu_utilizer/launcher.py) starts one worker and issues a client key for job submission, reads and artifact uploads. The key expires after one hour and is revoked when the client exits. Collect results before the entry point returns.

## Connect to an existing server

For the example, install this checkout on the agent and configure `HANDLER_MODULES='["examples.zero_config"]'`. Start the server and issue a key with `jobs:submit` and `jobs:read`. See [authentication](auth.md). Set `GPU_UTIL_URL` to the server address, such as `grpcs://gpu.example.org:443`, and put the key in `API_KEY`.

```python
import os

from examples.zero_config import squares
from gpu_utilizer import GPUUtilizer, gpu

url = os.environ["GPU_UTIL_URL"]
key = os.environ["API_KEY"]

with GPUUtilizer(url, api_key=key) as client:
    print(squares.using(client).delay(7).get(timeout=30))  # 49

gpu.connect(url, api_key=key)
try:
    print(squares.map([2, 3]).get(timeout=30))             # [4, 9]
finally:
    gpu.disconnect()
```

An explicit `.using(client)` takes precedence over `gpu.connect()`, which takes precedence over `GPU_UTIL_URL`. With the environment configured, plain `squares.delay(7)` also uses that server. `gpu.disconnect()` clears the process-wide selection and leaves environment variables intact. Authentication and connection errors propagate to the caller. A failed remote request never runs locally.

The [SDK](../gpu_utilizer/api/client.py) accepts JSON-compatible values and uploads binary inputs as artifacts. Return JSON-compatible values or bytes from server handlers. For scripts run with `python -m package.module` the decorator uses the importable module name. For a standalone `file.py` it uses the filename stem. Set `name=` explicitly if the worker imports that file under a different name.

## When to use `@gpu_task`

`@gpu` adapts a value-oriented function to the [handler registry](../gpu_utilizer/handlers/__init__.py). Use `@gpu_task` for direct access to `TaskContext`, progress, checkpoints, transfer hooks, CUDA streams and SDK workflows such as `perform_in()` or `>>`. Its submission methods use the SDK and expect a server. For durable jobs, scheduled work, dependencies and retries, run a [Redis-backed deployment](operations.md).
