# GPU Utilizer

[![CI](https://github.com/AndreyKhoroshilovV/gpu-utilizer/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/AndreyKhoroshilovV/gpu-utilizer/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/gpu-utilizer?logo=pypi&logoColor=white&color=7951C4)](https://pypi.org/project/gpu-utilizer/)
[![Linux CPU tests](https://img.shields.io/endpoint?url=https%3A%2F%2Fraw.githubusercontent.com%2FAndreyKhoroshilovV%2Fgpu-utilizer%2Fbadges%2Ftests.json)](https://github.com/AndreyKhoroshilovV/gpu-utilizer/actions/workflows/ci.yml)
[![CUDA tests](https://img.shields.io/endpoint?url=https%3A%2F%2Fraw.githubusercontent.com%2FAndreyKhoroshilovV%2Fgpu-utilizer%2Fbadges%2Fcuda.json)](#what-remains-untested)
[![Line coverage](https://img.shields.io/endpoint?url=https%3A%2F%2Fraw.githubusercontent.com%2FAndreyKhoroshilovV%2Fgpu-utilizer%2Fbadges%2Flines.json)](docs/ci.md#code-coverage)
[![Branch coverage](https://img.shields.io/endpoint?url=https%3A%2F%2Fraw.githubusercontent.com%2FAndreyKhoroshilovV%2Fgpu-utilizer%2Fbadges%2Fbranches.json)](docs/ci.md#code-coverage)
[![Ruff and ty](https://img.shields.io/badge/checks-Ruff_%2B_ty-5849C0?logo=ruff&logoColor=white)](#development)
[![MIT license](https://img.shields.io/github/license/AndreyKhoroshilovV/gpu-utilizer?color=346AAF)](LICENSE)

**GPU Utilizer** groups compatible jobs into batches and calls your Python function. Start in a Python 3.11+ project with uv. Leave `GPU_UTIL_URL` unset.

```bash
uv add gpu-utilizer
```

Save the example as `demo.py` and run `uv run python demo.py`.

```python
from gpu_utilizer import gpu


@gpu(batch_size="auto")
def inference(inputs):
    return [sum(row) for row in inputs]


jobs = inference.map([[1, 2], [3, 4], [5, 6]])
print(jobs.get())  # [3, 7, 11]
gpu.shutdown()
```

The queue runs in your process without Redis or credentials. This example sums inputs on the CPU so you can check result order. The [PyTorch example](examples/auto_batch.py) processes a batch in one model call on the selected device. Automatic batching starts with one input and grows under sustained load.

**Redis is the primary server mode.** When several applications need the same queue or jobs must outlive the client, [start the server with Docker Compose](#quick-start). It brings up Redis, the API, the dashboard and the GPU agent together.

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![Redis 7+](https://img.shields.io/badge/Redis-7%2B-B92929?logo=redis&logoColor=white)](#quick-start)
[![gRPC](https://img.shields.io/badge/gRPC-167779)](#grpc)
[![FastAPI](https://img.shields.io/badge/FastAPI-007F72?logo=fastapi&logoColor=white)](gpu_utilizer/api/server.py)
[![CUDA 12.9 / 13.2](https://img.shields.io/badge/CUDA-12.9_%2F_13.2-477A12?logo=nvidia&logoColor=white)](docs/gpu-execution.md)
[![PyTorch](https://img.shields.io/badge/PyTorch-C44021?logo=pytorch&logoColor=white)](#run-pytorch-inference)
[![CuPy](https://img.shields.io/badge/CuPy-2876A6)](gpu_utilizer/handlers/builtin.py)
[![Docker](https://img.shields.io/badge/Docker-146CC2?logo=docker&logoColor=white)](#deployment)

![Queued photos, audio clips and image masks feeding one graphics card](docs/figures/gpu-queue.webp)

[Русский](README.ru.md) · [Quick start](#quick-start) · [Dashboard](#local-api) · [Local API](#local-api) · [Architecture](#architecture) · [Handlers](#write-a-handler) · [PyTorch](#run-pytorch-inference) · [Access and SSO](docs/auth.md) · [Benchmarks](#benchmarks) · [Configuration](#configuration) · [Development](#development)

[Install 0.5.1 with pip or uv](#installation-and-redis-server) · [Testing limits](#what-remains-untested) · [Contributing](CONTRIBUTING.md) · [Security](SECURITY.md)

[Feature comparison](#feature-comparison) · [Enable joint tuning](#enable-joint-tuning)

## Why queue GPU work?

Suppose three people upload photos to your app at once. Classifying one photo at a time can leave much of the GPU idle. Loading a separate copy of the model for each request can quickly fill GPU memory.

Your app queues one job per photo and returns a job ID to each user. A background **worker** can pass compatible photos to the model together in a **batch**. Each job gets its own result.

Different `user_id` values normally mean separate batches. To process all three photos together, the operator can set `batch_isolation="project"` on the [trusted classifier](examples/image_tasks.py) when the team and project match. See [batch isolation settings](docs/gpu-execution.md#sharing-a-batch).

`@gpu(batch_size=16, concurrency=1)` runs one batch of up to 16 jobs locally and on the server. [Set batch and job limits independently](docs/local.md) with `max_concurrent_batches` and `max_inflight_jobs`.

<a href="examples/image_tasks.py">
<picture>
  <source media="(max-width: 600px)" srcset="docs/figures/batching.en.mobile.svg">
  <img src="docs/figures/batching.en.svg" alt="Batching example. ResNet-18 processes three photos in one call. Jobs 01, 02 and 03 each receive a separate label.">
</picture>
</a>

Like [Sidekiq](https://github.com/sidekiq/sidekiq/wiki/The-Basics), a background job queue for Ruby, GPU Utilizer in server mode uses Redis to hand jobs off to workers. When assigning a job, the scheduler checks which workers already have the model loaded and estimates how much GPU memory the job will need.

A queue helps most when requests arrive in bursts or several models share a GPU. For an occasional request, calling a model that’s already loaded may be faster. Measure both wait time and jobs per second. In [one of our benchmarks](#benchmarks), adding a fourth worker reduced throughput.

## Feature comparison

✅ Built-in support. 🟡 Partial support, extra configuration or an integration. ➖ No direct equivalent in the base package.

| Feature | GPU Utilizer 0.5 | Celery | Triton | Ray Serve | BentoML |
| --- | :---: | :---: | :---: | :---: | :---: |
| Background jobs and results by ID | ✅ | ✅ | ➖ | ✅ | ✅ |
| Queue survives service restart | ✅ | ✅ | ➖ | 🟡 | ➖ |
| Dynamic batching | ✅ | 🟡 | ✅ | ✅ | ✅ |
| Adaptive batch size | ✅ | ➖ | 🟡 | 🟡 | ✅ |
| Routing to a loaded model | ✅ | ➖ | 🟡 | ✅ | 🟡 |
| Placement based on free VRAM | ✅ | ➖ | 🟡 | 🟡 | 🟡 |
| Model caching and eviction | ✅ | ➖ | 🟡 | ✅ | 🟡 |
| Autoscaling | ✅ | ✅ | 🟡 | ✅ | 🟡 |
| [Joint tuning of workers, batching, CPU and prefetch](#enable-joint-tuning) | ✅ | ➖ | 🟡 | 🟡 | ➖ |
| Periodic jobs | ✅ | ✅ | ➖ | 🟡 | 🟡 |
| Processing pipelines | ✅ | ✅ | ✅ | ✅ | ✅ |
| User and project quotas | ✅ | 🟡 | ➖ | 🟡 | 🟡 |
| OAuth/OIDC and API key management | ✅ | ➖ | ➖ | 🟡 | 🟡 |
| In-process Python execution | ✅ | 🟡 | ✅ | 🟡 | ✅ |

GPU Utilizer covers both local and server modes. A check mark can require explicit opt-in. The Redis queue survives service restarts as long as Redis keeps its data. Local jobs disappear when the Python process exits.

[Single-GPU benchmark against PyTorch and Celery](#four-models-on-one-gpu).

<details>
<summary>How the other systems handle these features</summary>

- **Celery** uses a broker and a result backend for [retrieval by ID](https://docs.celeryq.dev/en/stable/reference/celery.result.html). It supports [worker autoscaling](https://docs.celeryq.dev/en/stable/userguide/workers.html#autoscaling). [celery-batches](https://celery-batches.readthedocs.io/en/latest/) adds buffering for batch handlers.
- **Triton** offers [dynamic batching](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/user_guide/batcher.html), [model management](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/user_guide/model_management.html) and an [in-process Python API](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/client_guide/in_process.html). Its [tuning tools](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/user_guide/performance_tuning.html) can compare instance counts and batch sizes offline.
- **Ray Serve** uses a task processor for [asynchronous jobs](https://docs.ray.io/en/latest/serve/asynchronous-inference.html). Its default adapter uses Celery. [Model multiplexing](https://docs.ray.io/en/latest/serve/model-multiplexing.html) routes requests to replicas with the model in memory. [Batch limits](https://docs.ray.io/en/latest/serve/advanced-guides/dyn-req-batch.html) can change at runtime.
- **BentoML** provides [adaptive batching](https://docs.bentoml.org/en/latest/get-started/adaptive-batching.html). Its [local task queue](https://docs.bentoml.org/en/latest/get-started/async-task-queues.html) loses queued jobs and results on restart. [BentoCloud](https://docs.bentoml.org/en/bentocloud/scale-with-bentocloud/scaling/autoscaling.html) provides autoscaling.

</details>

## Quick start

### Redis server with Docker Compose

[Docker Compose](docker-compose.yml) starts Redis, the API, the dashboard and the GPU agent together. Redis stores queue data in a named volume. The default configuration uses CuPy on CUDA 12 and requires Docker with NVIDIA GPU access.

From the repository root, run the commands for your shell. Enter a random admin key from your password manager when prompted. Use printable ASCII characters without spaces.

**PowerShell 7.1+**

```powershell
$env:ADMIN_API_KEY = Read-Host -MaskInput 'ADMIN_API_KEY'
docker compose up --build -d --wait
```

**Bash**

```bash
read -rsp 'ADMIN_API_KEY ' ADMIN_API_KEY
echo
export ADMIN_API_KEY
docker compose up --build -d --wait
```

1. Open the [dashboard](http://127.0.0.1:8000/) and sign in with that key.
2. Select **Submit job → Use example → Submit and wait**. The `echo` handler checks the queue and worker on CPU. [Swagger UI](http://127.0.0.1:8000/docs) is available in the same browser.
3. For an application, create a separate key under **API keys → Create key** with `jobs:submit` and `jobs:read`. Set `API_KEY` to that key and `GPU_UTIL_URL=grpc://127.0.0.1:50051` in the client process. Install your handler on the workers and set `HANDLER_MODULES` before starting them.

**No GPU available?** Keep the same admin key and replace the startup command with `docker compose -f docker-compose.dev.yml up --build -d --wait`. This [CPU configuration](docker-compose.dev.yml) still uses Redis. For PyTorch or a separate GPU agent, see [Deployment](#deployment).

Stop the stack with `docker compose down` or `docker compose -f docker-compose.dev.yml down` for the CPU configuration. Both commands keep the data volumes.

If you only want to test a Python function, the [in-process queue](#experiment-in-one-python-process) needs no services. Its jobs disappear when Python exits.

### Enable joint tuning

The Redis scheduler can tune worker count, batch size, CPU preparation and prefetch depth together. **`ADAPTIVE_CPU` is off by default.** For one GPU and eight available CPU threads, put these settings in the agent’s `.env`.

```dotenv
AUTO_SCALING=true
ADAPTIVE_SCHEDULING=true
ADAPTIVE_CPU=true
CPU_BUDGET=8
MIN_WORKERS=1
MAX_WORKERS=2
HANDLER_MODULES='["tasks"]'
```

Save this example as `tasks.py`. Opt in with all four `"auto"` options on a trusted handler. This example sums inputs on the CPU. For inference, replace the function body and declare the actual memory requirements.

```python
from gpu_utilizer import gpu_task


def prepare_row(ctx, row):
    return [float(value) for value in row]


@gpu_task(
    "numbers.sum", batch_size="auto", max_batch_size=16,
    concurrency="auto", prepare=prepare_row, prepare_workers="auto", prefetch="auto",
    microbatch_size=4, memory_mb=0,
)
def sum_rows(ctx, rows):
    return [sum(row) for row in rows]
```

With the repository’s Docker Compose setup, save the file as `examples/tasks.py` instead, set `HANDLER_MODULES='["examples.tasks"]'` and run `docker compose up -d --build scheduler`. Compose mounts `examples/` read-only. For a Python deployment, restart the agent from the directory containing `tasks.py`.

With `GPU_UTIL_URL` and `API_KEY` set in the client, import `sum_rows` from the same module. `sum_rows.map([[1, 2], [3, 4], [5, 6]]).get(timeout=30)` should return `[3.0, 7.0, 11.0]`.

That checks the connection. For joint tuning, keep the queue busy. Microbatches of four let preparation overlap computation. With diagnostic access, open the [agent reports](http://127.0.0.1:8000/agents) and inspect `metrics.scheduling.devices` and `metrics.cluster.cpu` on your agent. A fixed `max_concurrent_batches` disables joint tuning for that handler. [How CPU budgets work](docs/cpu-tuning.md).

### Live CUDA demo and queue optimizer

Use an idle GPU and a CUDA build of PyTorch in the [environment with GPU Utilizer 0.5.1](#installation-and-redis-server). These commands start private Redis instances. Install `redis-server` or run `docker pull redis:7-alpine` once with Docker running.

```shell
gpu-util demo --gpu
gpu-util optimize --output measurements.json
gpu-util recommend measurements.json --jobs 10000 --hourly-rate 0.50 --warm
```

From a checkout, prefix each command with `uv run --extra pytorch`. The example uses `--hourly-rate 0.50` as a placeholder price per GPU-hour.

The demo opens a read-only dashboard. Watch the queue combine requests and the worker split batches into CUDA forward passes. The classifier learns 64 clean frequencies locally and checks every prediction on a signal with interference. Stop with Ctrl+C, or add `--no-browser --waves 10` for a terminal check.

By default, `optimize` compares the same classifier at several worker counts and batch sizes. Use `--device cpu` for a CPU check. [Measure your own handler and save a configuration](docs/cpu-tuning.md#measure-a-handler-before-deployment) with `--handler`, `--inputs` and optional `--apply`. The online scheduler can [remember failed trials across restarts](docs/cpu-tuning.md#replica-trial-history).

### Installation and Redis server

To run the server outside Docker, install the [package from PyPI](https://pypi.org/project/gpu-utilizer/0.5.1/) in a virtual environment with pip, or add it to an existing uv project.

```shell
python -m pip install "gpu-utilizer==0.5.1"
```

```shell
uv add "gpu-utilizer==0.5.1"
```

In a uv project, run CLI commands with `uv run`, for example `uv run gpu-util --version`.

[Release 0.5.1](https://github.com/AndreyKhoroshilovV/gpu-utilizer/releases/tag/v0.5.1) includes the portable wheel, source archive and SHA-256 checksums. For Windows x64 with CPython 3.11 or 3.14, see the [native wheel instructions](docs/native.md). Slurm requires 0.5.0 or later.

For the server, start with Python 3.11 or 3.12 and Redis 7+ with Lua support. The [starter project](#create-a-project-without-the-repository) runs on CPU. [GPU inference](#run-pytorch-inference) uses the same submission API.

**Jobs, the dashboard and API docs require authentication by default.** Generate a random admin key in a password manager using printable ASCII characters without spaces. The PowerShell 7.1+ examples use `Read-Host -MaskInput` to set `ADMIN_API_KEY` for the current terminal. Issue a separate client key for your application. See [keys, permissions, OAuth, OIDC and Teleport](docs/auth.md).

Once the starter server is running, try this from the client terminal with `jobs:submit` and `jobs:read` permissions.

```python
from tasks import square

job = square.delay(7)
print(job.job_id)            # Return the ID to the caller right away.
print(job.get(timeout=30))   # Wait up to 30 seconds for 49.

group = square.map([1, 2, 3, 4])
print(group.get(timeout=30))  # [1, 4, 9, 16]
```

A web application can return `job.job_id` immediately and [look up the result](#jobs-and-workflows) later.

### Try the installed package

For the demo you need Redis 7+ with Lua at `127.0.0.1:6379` or a configured `REDIS_URL`. The demo starts one worker to square numbers on CPU. Use the dashboard to inspect the queue, batches and results.

If you need a temporary Redis instance, run this command.

```shell
docker run --rm -d --name gpu-util-demo-redis -p 127.0.0.1:6379:6379 redis:7-alpine
```

With the virtual environment active, run the following in PowerShell.

```powershell
gpu-util --version
$env:ADMIN_API_KEY = Read-Host -MaskInput 'ADMIN_API_KEY'
gpu-util doctor
gpu-util demo
```

From a source checkout, [uv](https://docs.astral.sh/uv/) can run the demo directly.

```powershell
uv sync --locked
uv run --no-sync gpu-util --version
$env:ADMIN_API_KEY = Read-Host -MaskInput 'ADMIN_API_KEY'
uv run --no-sync gpu-util doctor
uv run --no-sync gpu-util demo
```

The demo serves HTTP on loopback. Pass `--no-browser` on a headless host or `--port 8001` to change the port. The demo uses an isolated key prefix in Redis. If another agent owns GPU 0, select a separate Redis database.

### Local API

[Dashboard](http://127.0.0.1:8000/) · [Swagger UI](http://127.0.0.1:8000/docs) · [ReDoc](http://127.0.0.1:8000/redoc) · [OpenAPI JSON](http://127.0.0.1:8000/openapi.json) · [Health](http://127.0.0.1:8000/health)

After starting `gpu-util demo` or `gpu-util serve`, sign in to the dashboard and open the documentation in the same browser. Use the admin key for the demo. Viewing the documentation requires `jobs:read`. To send requests in Swagger UI, click **Authorize** and enter a client key without the `Bearer` prefix.

These links use `http://127.0.0.1:8000`. Substitute your host and port if you changed them. The web pages are unavailable in `--grpc-only` mode.

Stop the foreground demo with Ctrl+C before starting another server. When you are done with the temporary Redis container, run `docker stop gpu-util-demo-redis`.

<picture>
  <source media="(max-width: 600px)" srcset="docs/dashboard-mobile.png">
  <img src="docs/dashboard.png" alt="Dashboard showing RTX 3070 telemetry and a completed echo job">
</picture>

Switch between English and Russian under **Settings → Language** or on the sign-in page. The browser remembers your choice.

[Desktop](docs/dashboard.png) · [Mobile](docs/dashboard-mobile.png) · [Dashboard guide](docs/dashboard.md)

### Create a project without the repository

Create a starter project and turn off anonymous access in its local development template.

```powershell
gpu-util init my_queue
Set-Location my_queue
(Get-Content .env.example) -replace '^ALLOW_UNAUTHENTICATED=true$', 'ALLOW_UNAUTHENTICATED=false' | Set-Content .env
```

In Bash, use `cd my_queue` and `sed 's/^ALLOW_UNAUTHENTICATED=true$/ALLOW_UNAUTHENTICATED=false/' .env.example > .env`. To enter the admin key, run `read -rs ADMIN_API_KEY` followed by `export ADMIN_API_KEY`.

The `my_queue` directory contains `tasks.py`, `client.py`, `.env.example` and `docker-compose.yml`. If Redis isn't running yet, use `docker compose up -d --wait` to start it on loopback. Run the server from `my_queue` so Python can import the `tasks` module.

```powershell
$env:ADMIN_API_KEY = Read-Host -MaskInput 'ADMIN_API_KEY'
python -m gpu_utilizer.cli doctor
python -m gpu_utilizer.cli serve
```

In a second terminal in the same directory and virtual environment, enter the same admin key to issue client keys. The `issue` command returns the secret in the `key` field only once. The default lifetime is 24 hours.

```powershell
$env:ADMIN_API_KEY = Read-Host -MaskInput 'ADMIN_API_KEY'
$env:API_KEY = (gpu-util admin keys issue --name sender --scope jobs:submit | ConvertFrom-Json).key
gpu-util submit --handler numbers.square --data 7 --memory-mb 0
```

This key can submit a job and receive its ID. To read results, issue a second key with the additional `jobs:read` permission.

```powershell
$env:API_KEY = (gpu-util admin keys issue --name client --scope jobs:submit --scope jobs:read | ConvertFrom-Json).key
$env:ADMIN_API_KEY = $null
python client.py
```

The expected output is `[1, 4, 9, 16]`. Replace the example in `tasks.py` and restart the server to try your own handler.

### Local development without sign-in

Only use this mode on an isolated machine bound to `127.0.0.1`. For a project created with `gpu-util init`, copy `.env.example` to `.env` and keep its explicit `ALLOW_UNAUTHENTICATED=true` setting. To try the demo without credentials, start with a clean terminal and no keys or SSO configuration.

```powershell
$env:ALLOW_UNAUTHENTICATED = 'true'
gpu-util demo
$env:ALLOW_UNAUTHENTICATED = $null
```

In Bash, run `ALLOW_UNAUTHENTICATED=true gpu-util demo`. Anyone who can reach the server can control the queue in this mode. Key management is disabled. Remove the flag from both the environment and `.env` or set it to `false` before configuring keys or SSO.

### Experiment in one Python process

With Python 3.11+ and [GPU Utilizer 0.5.1](#installation-and-redis-server) installed, leave `GPU_UTIL_URL` unset to try `@gpu` locally. From a source checkout, run the [example](examples/zero_config.py) with uv.

```shell
uv run --locked gpu-util run examples.zero_config
```

If you installed the package with pip or uv, you can run this script directly.

```python
from gpu_utilizer import gpu


@gpu
def square(value):
    return value * value


if __name__ == "__main__":
    print(square.delay(7).get())            # 49
    print(square.map([1, 2, 3, 4]).get())   # [1, 4, 9, 16]
    gpu.shutdown()
```

The first submission starts a queue in your Python process. No Redis service, Docker, credentials or open ports are needed. This example uses Python arithmetic. To run a model on CUDA, use a [PyTorch, Transformers, Diffusers or ONNX adapter](docs/adapters.md) or write a [handler with a lazy loader](docs/local.md#model-loading-and-warm-up).

To see [automatic batching](examples/auto_batch.py) on real tensors, run the following command. The first run may install PyTorch. The example creates weights locally, checks 96 results and prints the device and observed batch sizes.

```shell
uv run --locked --extra pytorch gpu-util run examples.auto_batch
```

| Goal | What to use |
| --- | --- |
| Process a list in one model call | Use `@gpu(batch_size="auto")` on a function that takes a list and returns one result per input. The queue learns from completed batches. |
| Inspect the selected device and limits | Run `uv run --locked gpu-util doctor --local`. Use `gpu.device()` inside the handler and `gpu.status()` in the same process. |
| Check optional packages | Run `uv run --locked gpu-util deps`. Add a profile and `--install` to review missing packages before installation. |
| Try a private gRPC worker | Run `uv run --locked gpu-util run examples.zero_config --server`. It starts temporary Redis, a worker and a scoped client key. Provide `redis-server` on PATH or Docker with `redis:7-alpine` already pulled. |
| Share a persistent queue | Install the handler on the workers and call `gpu.connect(url, api_key=key)` before submission. |

Local jobs live only as long as the process. Use a [Redis-backed server](docs/operations.md) for recovery, scheduled jobs and the dashboard. See [local execution and remote routing](docs/local.md) for the details.

See [backup, restore and rollback](docs/recovery.md) for the operator checklist and a two-minute isolated test.

### Native wheel and CinderX

With a C compiler and CPython headers installed, run the following command from a checkout.

```shell
uv run --isolated --locked --no-dev --group mypyc python -m scripts.build_native
```

The [native wheel](docs/native.md) in `dist/native` contains five mypyc extensions for scheduling, resource prediction and gRPC conversion. For JIT compilation of eligible Python functions, build with CPython 3.14.11, install the matching wheel with `[cinderx]` and set `GPU_UTILIZER_CINDERX=required` before importing the package. The default is `off`. Run `gpu-util doctor --json` outside the checkout to check which extensions loaded and whether the JIT is active.

<a href="docs/native.md#cuda-on-the-rtx-3070">
<picture>
  <source media="(max-width: 600px)" srcset="docs/figures/runtime.en.mobile.svg">
  <img src="docs/figures/runtime.en.svg" alt="ResNet-18 on an RTX 3070. CPython processed 265.1 jobs/s, mypyc 271.7 and mypyc with CinderX 293.1. Dots show individual runs.">
</picture>
</a>

Across [three rounds with ResNet-18](docs/native.md#cuda-on-the-rtx-3070) on CPython 3.14.11, mypyc with CinderX processed **10.5% more jobs per second** overall. The gain ranged from 1% to 28% per round. Median single-request latency stayed near 31 ms and p95 fell from 35.96 to 33.94 ms.

### Local diagnostics

- `gpu-util --version` prints the installed package version.
- `gpu-util doctor` checks Redis and Lua access, gRPC bindings, handler imports, the NVIDIA driver, NVML and CUDA. Missing CUDA produces a warning. Use `gpu-util doctor --require-cuda --json` to require CUDA and get a machine-readable report. If Redis fails, check `REDIS_URL`, Lua permissions and connectivity from the agent process.
- `gpu-util benchmark --device cpu` measures job serialization and parsing without Redis or ML dependencies.
- `gpu-util benchmark --device cuda --gpu-id 0` times PyTorch matrix multiplication after warmup. Use [load tests](docs/load.md) to measure the full queue.

### Use the repository examples

From a checkout, use Python 3.11+, [uv](https://docs.astral.sh/uv/) and Redis 7+ with Lua support. The following PowerShell commands assume Redis is listening on `127.0.0.1:6379`.

```powershell
uv sync --locked
$env:ADMIN_API_KEY = Read-Host -MaskInput 'ADMIN_API_KEY'
$env:HANDLER_MODULES = '["examples.jobs"]'
$env:MAX_WORKERS = '1'
uv run --no-sync gpu-util serve --host 127.0.0.1
```

In Bash, set the same variables with `export HANDLER_MODULES='["examples.jobs"]'` and `export MAX_WORKERS=1`. If you prefer to run Redis and the server in Docker, set `HANDLER_MODULES` as above and run `docker compose -f docker-compose.dev.yml up --build`. Compose keeps Redis on its internal network.

In a second terminal, issue a key for the examples. Uploads require `artifacts:write` and cancelling a schedule requires `jobs:cancel`. Set the issued `API_KEY` only on the client so expiration and revocation work. If the server runs in Docker, run `uv sync --locked` on the client first.

```powershell
$env:ADMIN_API_KEY = Read-Host -MaskInput 'ADMIN_API_KEY'
$env:API_KEY = (uv run --no-sync gpu-util admin keys issue --name examples --scope jobs:submit --scope jobs:read --scope artifacts:write --scope jobs:cancel | ConvertFrom-Json).key
$env:ADMIN_API_KEY = $null
uv run --no-sync gpu-util health
uv run --no-sync gpu-util inference --handler echo --data '{"message":"hello"}'
uv run --no-sync python -m examples.queue_demo
```

Sign in at the [dashboard](http://127.0.0.1:8000/) before opening [Swagger UI](http://127.0.0.1:8000/docs). The [queue demo](examples/queue_demo.py) submits a group, waits for a dependent job and downloads a binary result.

The same server accepts Python jobs from the [example module](examples/jobs.py).

```python
from examples.jobs import square

job = square.delay(7)
print(job.get(timeout=30))  # 49

group = square.map([2, 3, 5, 7])
print(group.get(timeout=30))  # [4, 9, 25, 49]
```

## Architecture

<picture>
  <source media="(max-width: 600px)" srcset="docs/figures/architecture.en.mobile.svg">
  <img src="docs/architecture.svg" alt="Job flow from the SDK or dashboard through the API and Redis to an agent, its worker processes and a GPU. Results follow the reverse path. The API and workers share binary artifacts.">
</picture>

1. **Submit.** The [SDK](gpu_utilizer/api/client.py) sends a handler name and data over gRPC by default. The [HTTP server](gpu_utilizer/api/server.py) and [gRPC service](gpu_utilizer/api/rpc_server.py) share a [Redis queue](gpu_utilizer/core/queue_manager.py). The API returns a job ID.
2. **Place and claim.** The agent's [scheduler](gpu_utilizer/core/scheduler.py) inspects queued jobs, groups compatible inputs and checks VRAM, deadlines and model residency. It reserves a worker, then claims jobs in Redis. Each claim has an expiring lease and a unique attempt token.
3. **Execute.** The [worker pool](gpu_utilizer/workers/worker_pool.py) sends the batch to a child process on one GPU or MIG instance. Its [runtime](gpu_utilizer/workers/runtime.py) prepares inputs, runs the handler and finalizes each output. The [model cache](gpu_utilizer/memory/residency.py) lives in that process across jobs.
4. **Return.** The scheduler commits each result to Redis with its attempt token. The API streams completed results to waiting clients. The SDK restores input order for groups.

By default, `gpu-util serve` runs the API and agent together. In a [split deployment](#deployment), agents pull work from the same Redis primary. Binary payloads travel through a shared [artifact store](gpu_utilizer/artifacts.py). Redis holds their `artifact://` references.

[How the queue and workers operate](gpu_utilizer_architecture.md) · [Comparison with Sidekiq, Celery, Triton, Ray and Kubernetes](gpu_utilizer_architecture.md#how-gpu-utilizer-compares-with-other-tools)

## Jobs and workflows

```python
from examples.jobs import square, sum_range

one = square.delay(7, priority="interactive", retries=2)
print(one.get())  # 49

group = square.map(range(16), idempotency_key="run-42")
print(group.get())  # Results follow input order.
tail = sum_range.perform_in(2, 1000, depends_on=group)
print(tail.get(), tail.history())

recurring = square.periodic(60, 9)
recurring.cancel_schedule()  # Stop future runs.
```

`.delay()` returns a `Job`. Use `job.job_id` to identify it, `info()` for its current state, `result()` for diagnostics and `get()` for the output. Use `history()` to inspect attempts, `cancel()` to cancel a job and `retry()` to resubmit a failed job from the dead-letter queue (DLQ).

In async code, submit with `job = await square.adelay(7)` and read with `await job.aget()`. Bind a task to an existing client with `square.using(client)`, or build a task explicitly.

```python
from gpu_utilizer import GPUUtilizer, GPUTask, Priority

with GPUUtilizer() as client:
    task = GPUTask(model="demo", handler="echo", priority=Priority.BATCH)
    result = client.submit_and_wait_sync(task, {"item": 1})
    print(result.job_id, result.queue_time, result.result_data)
```

The SDK submits up to 256 jobs per request. After a temporary connection failure it [retries the affected page](docs/operations.md) up to three times when every job has an explicit `idempotency_key`. On partial acceptance, `SubmissionError.accepted` identifies the accepted jobs. Retry with the same idempotency key and payload. The server rejects a reused key with different content.

### Pipelines, progress and cancellation

Use `>>` to pass a result to the next handler. Use `depends_on` when a job only needs to wait for its prerequisites.

<picture>
  <source media="(max-width: 600px)" srcset="docs/figures/pipeline.mobile.svg">
  <img src="docs/figures/pipeline.svg" alt="The pipeline squares 3 to get 9, sums 0 through 8 to get 36, then squares 36 to get 1,296.">
</picture>

```python
from examples.jobs import square, sum_range

pipeline = square >> sum_range >> square
job = pipeline.delay(3, idempotency_key="pipeline-42")
print(job.get())  # 3² = 9, sum(range(9)) = 36, 36² = 1296
pending = square.map(range(100))
print(pending.cancel())  # Number of jobs cancelled.
```

For async submission, use `job = await pipeline.adelay(3)`. Follow state changes with `async for state in job.events(): ...`. Each state includes `progress` when the handler calls `ctx.progress(0.5)`. HTTP clients can subscribe to server-sent events (SSE) at `/jobs/{job_id}/events`. See the [operations guide](docs/operations.md) for retries, pipelines and signed webhooks.

## Write a handler

Put your function in an importable module such as `my_tasks.py`. Add `"my_tasks"` to the agent's `HANDLER_MODULES` list and restart the agent. Install the module and its dependencies wherever the job can run. The decorator registers the function locally. Clients send its name and inputs over the network.

```python
from gpu_utilizer import gpu_task


@gpu_task("numbers.double", max_batch_size=16, max_batch_wait_ms=5, memory_mb=0)
def double(ctx, values):
    return [value * 2 for value in values]
```

- **Batch shape.** With `max_batch_size=1` the handler receives one value. A batched handler receives a list even for a single request. Return one output per input in order. Access individual contexts through `ctx.batch`. Both sync and async handlers work.
- **Compatibility.** The [batch key](gpu_utilizer/core/admission.py) includes the handler, model, version, queue, priority, team, project, user by default, and resource constraints. Use `batch_key` or the `shape`, `dtype` and `precision` tags to separate input formats. Set `allow_batching=False` to run a request separately. A job's `batch_size` describes the contents of that individual request.
- **CPU and GPU overlap.** Optional `prepare(ctx, data)` and `finalize(ctx, output)` hooks run on the CPU for each item. Set `microbatch_size` below the full batch size to overlap preparation and finalization with computation. Use `prepare_workers=4` for independent reads and decoding, and `prefetch` to limit how many microbatches to prepare ahead. Load the model in the main handler.
- **Binary data.** Return JSON-compatible values or `bytes`. The SDK uploads binary inputs and downloads binary results via `Job.get()`. Mount the same `ARTIFACT_ROOT` on the API and remote agents. `MAX_ARTIFACT_MB` limits HTTP and gRPC uploads to 512 MiB per artifact by default. Set `ARTIFACT_TTL` in seconds to clean up old files. Cleanup preserves files referenced by live jobs and results.

The built-in `inference`, `training`, `processing`, `preprocessing` and `custom` handlers run synthetic CuPy workloads. Install them with `uv sync --locked --extra cuda`. For model inference, register a handler such as [vision.classify](examples/image_tasks.py).

### Run PyTorch inference

For a pip installation, choose the [PyTorch build](https://pytorch.org/get-started/locally/) that matches your driver. The wheel does not carry the repository's uv index settings. On the Windows x64 setup tested here, the command is `python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu132`. Check the runtime with `gpu-util doctor --require-cuda`.

Stop the quick-start server before reusing its ports. Reuse the two terminals from the [repository examples](#use-the-repository-examples) with `ADMIN_API_KEY` on the server and `API_KEY` on the client. The following PowerShell example starts one worker and loads ResNet-18 at startup.

```powershell
uv sync --locked --extra pytorch
uv run --no-sync python -c "import torch; print(torch.cuda.is_available())"
$env:HANDLER_MODULES = '["examples.jobs","examples.image_tasks"]'
$env:MAX_WORKERS = '1'
$env:MIN_WORKERS = '1'
$env:MODEL_WARMUP = '{"resnet18":"latest"}'
uv run --no-sync gpu-util serve --host 127.0.0.1
```

Check that the CUDA probe prints `True`. In another terminal, submit a local image.

```python
from pathlib import Path
from examples.image_tasks import classify

job = classify.delay(Path("photo.jpg").read_bytes())
print(job.get())
```

The first run may download weights. Populate the Torch cache in advance if the download may exceed the 120-second startup timeout. Remove `MODEL_WARMUP` to load on first use. On Windows x64, uv uses the CUDA 13.2 PyTorch index for the `pytorch` and `benchmark` extras. The separate `cuda` extra installs CuPy for CUDA 12.

For a CUDA example without external weights, try [spectrum analysis](examples/spectrum.py). It splits up to 16 inputs into microbatches of four and uses two compute streams. Independent inference calls can opt in with `transfer=True, microbatch_size=4, cuda_streams=2`. The default is one compute stream. See [GPU execution](docs/gpu-execution.md) for input requirements, adaptive concurrency and NVIDIA MPS on Linux.

### Model residency and memory

`@gpu_model("resnet18", memory_mb=64)` registers a loader. `ctx.model("resnet18")` reuses its result within a worker for a given version and precision. Each process owns its weights, so adding processes can increase VRAM use.

- `MODEL_WARMUP` calls loaders at startup and reports resident models to the scheduler. It skips inference. A loader can access the version, device and artifacts while `ctx.job_id` is `None`. Unknown loaders or declared sizes above a configured cache budget prevent startup.
- Use `ctx.models.warmup`, `pin` and `evict` to manage entries. Models with a `.to()` method also support `offload` and `restore`. Specify the version when managing a particular entry.
- Each worker sees its assigned GPU as `cuda:0`. `MODEL_CACHE_MB` limits declared model sizes per process. Zero disables the limit. Each worker owns its GPU tensors. [Immutable CPU weights](docs/gpu-execution.md#immutable-inference-weights) can be shared across the node. Eviction considers size, recency, frequency and load time. Set `MODEL_CPU_CACHE_MB` above zero to allow automatic offload to host RAM.
- `memory_estimate` covers working memory per request in MiB. `model_memory_mb` covers weights on a cold load. The scheduler combines NVML readings, current reservations, measured peaks and `VRAM_RESERVE_MB`. Estimates cannot guarantee that an allocation will succeed. An out-of-memory (OOM) error in a batch temporarily lowers the batch limit for that GPU and workload.

Check `telemetry_available` before trusting memory figures. Development mode can use a simulated budget when NVML is missing. The dashboard also shows CUDA core counts using the driver or the [GPU catalog](gpu_utilizer/config/gpu_catalog.py). See [GPU identification](docs/gpu-catalog.md) for the fallback rules.

### Long-running jobs

**Cancellation is terminal.** In a Redis worker, poll `ctx.is_cancelled()` between steps. This reads shared memory synchronously. A successful cancellation sets `CANCELLED` in Redis immediately. A later result or checkpoint from that attempt cannot change the status.

```python
@gpu_task("export")
def export(ctx, rows):
    with open_export(ctx.job_id) as sink:
        for row in rows:
            if ctx.is_cancelled():
                sink.save_partial()
                return None
            sink.write(row)
        return sink.finish()
```

`open_export` stands for your own storage context manager. Save any partial state there and release resources on exit. The agent gives a fully cancelled dispatch `CANCELLATION_GRACE_PERIOD` seconds after signalling the worker (default `1`, `0` stops immediately). If it still runs, the agent terminates the child. Existing execution timeouts still apply. A forced stop can bypass cleanup.

For a batch, check `ctx.batch[i].is_cancelled()` for each input and keep result positions aligned, using `None` for skipped inputs. The outer `ctx.is_cancelled()` becomes true when the entire current microbatch is cancelled. Live siblings in the same dispatch keep their process. Local in-process jobs can be cancelled only while queued.

When constructing the scheduler directly, use e.g. `GPUScheduler(queue, cancellation_grace_period=2.5)`. Each signal targets a specific attempt. A lost lease alone cannot confirm cancellation. Once the last active sibling is gone, a batch with a lost lease stops immediately.

**Preemption is resumable.**

A handler registered with `@gpu_task("train", resumable=True)` can check `ctx.should_yield()` periodically. Save progress with `ctx.checkpoint(step=i + 1, progress=fraction)` and return `ctx.yield_task()` to release the worker. The queue receives the checkpoint when the function returns. A later attempt can read `ctx.task.resume_state` or `ctx.resume_from`.

Store weights separately and checkpoint their reference. Yielding is cooperative and cannot interrupt a running CUDA kernel. See [sum_range](examples/jobs.py).

## API and transports

`GPUUtilizer()`, task decorators and the CLI default to `grpc://127.0.0.1:50051`. The dashboard, metrics and interactive API docs use HTTP. Compose publishes both ports on loopback.

| Mode | Start the server | Client URL |
| --- | --- | --- |
| gRPC and HTTP | `gpu-util serve --host 127.0.0.1` | `grpc://127.0.0.1:50051` |
| gRPC only | `gpu-util serve --grpc-only` | `grpc://127.0.0.1:50051` |
| HTTP only | `gpu-util serve --no-grpc --host 127.0.0.1` | `http://127.0.0.1:8000` |

Set `GPU_UTIL_URL`, pass `--url` to a client command or use `GPUUtilizer("grpc://host:50051", api_key=...)`. Select `http://` or `https://` explicitly for an HTTP server. The SDK does not fall back to HTTP on gRPC errors.

Use `--grpc-host` and `--grpc-port` independently of the HTTP `--host` and `--port` options. `--grpc-only` runs one process without auto-reload. Add `--api-only` to run the agent separately.

### gRPC

The [gpu_utilizer.v1.Jobs contract](gpu_utilizer/api/v1/jobs.proto) covers submission, results, queue administration and file transfer. Fields ending in `_json` hold UTF-8 JSON. This example calls a local server with the `echo` handler and a client key granting `jobs:submit` and `jobs:read`.

```python
import os
import grpc
from gpu_utilizer.api.v1 import jobs_pb2 as pb, jobs_pb2_grpc

metadata = (("authorization", f"Bearer {os.environ['API_KEY']}"),)
with grpc.insecure_channel("127.0.0.1:50051") as channel:
    jobs = jobs_pb2_grpc.JobsStub(channel)
    request = pb.Submission(
        task=pb.Task(model="demo", handler="echo"),
        input_json=b'{"x":1}',
    )
    job = jobs.Submit(request, metadata=metadata, timeout=5)
    ids = pb.JobIds(job_ids=[job.job_id])
    for page in jobs.WatchResults(ids, metadata=metadata, timeout=30):
        print(page.results)
```

`GetResults` returns available results. `WatchResults` streams each unique ID as it completes. The server listens for Redis notifications and periodically rechecks state in case it misses one. The SDK splits large groups into pages of 256 IDs, preserves duplicates and input order, and applies one overall timeout. Use `group.get(timeout=30)` or `await group.aget(timeout=30)`.

Both sides limit gRPC messages to 16 MiB. Binary uploads and downloads stream in 256 KiB chunks. The package includes generated Python bindings. To generate them from `jobs.proto`, run this command from the repository root.

```powershell
uv run --no-sync python -m grpc_tools.protoc -I. --python_out=. --pyi_out=. --grpc_python_out=. gpu_utilizer/api/v1/jobs.proto
```

### Authentication and monitoring

For gRPC TLS, set `GRPC_CERT_FILE` and `GRPC_KEY_FILE` to PEM files and connect to `grpcs://gpu.example.com:50051`. The client uses gRPC's trusted root certificates. `GPUUtilizer()` reads `API_KEY` from the process environment and sends `authorization: Bearer <key>`. When passing a URL explicitly, also pass `api_key`. HTTP `/health` and gRPC `Health` are public.

The static server `API_KEY` grants client permissions. Administration requires a separate `ADMIN_API_KEY` or a trusted provider granting `gpu:admin`. User and team IDs track usage and limits. They do not isolate one user's jobs from another's.

| Inspect | HTTP | Async SDK |
| --- | --- | --- |
| Health | [`/health`](http://127.0.0.1:8000/health) | `await client.health_check()` |
| System status | [`/status`](http://127.0.0.1:8000/status) | `await client.get_status()` |
| Registered agents | [`/agents`](http://127.0.0.1:8000/agents) | `await client.get_agents()` |
| Worker pool | [`/scaling`](http://127.0.0.1:8000/scaling) | `await client.get_scaling()` |
| Runtime | [`/admin/settings`](http://127.0.0.1:8000/admin/settings) | `await client.get_runtime()` |
| Memory | [`/admin/memory`](http://127.0.0.1:8000/admin/memory) | `await client.get_memory()` |

`await client.get_memory(task_id)` searches the latest 500 jobs. Open the [dashboard](http://127.0.0.1:8000/), [metrics](http://127.0.0.1:8000/metrics) or [API documentation](#local-api) in your browser. Calls such as `await client.set_auto_scaling(False)` and `await client.set_workers(3)` affect only the local pool. Configure separate agents directly when running with `--api-only`.

## Scale beyond one machine

To [distribute jobs across servers](docs/cluster.md), run `gpu-util serve --api-only` on the API host and `gpu-util agent` on each GPU server. Keep one Redis primary and a shared artifact directory. With `PLACEMENT_MODE=auto` each agent compares compatible peers as they appear.

On a [Slurm cluster](docs/slurm.md), request GPUs once and let the agents process many Redis jobs during that allocation. Preview a one-hour request for one GPU on each of two nodes with `gpu-util slurm submit --time 01:00:00 --nodes 2 --dry-run`. If you already have an allocation, run `srun --ntasks-per-node=1 gpu-util slurm agent`.

A [Beam Cloud agent](docs/beam.md) can serve your Redis queue on one rented GPU. Preview the plan offline with `gpu-util beam start --gpu L4 --queues images --duration 300 --dry-run`. Only `--apply` creates a billable Pod. We tested the SDK with simulated network calls. We have not run a live Beam Pod.

Queue names must be 1–128 characters long. Commas, leading or trailing whitespace, CR, LF and NUL are invalid. In `--queues`, commas separate names. For example, `--queues images,urgent` selects two queues.

| Operator question | Where to look |
| --- | --- |
| Which GPU was selected and why? | [Placement decisions and SLOs](docs/cluster.md) · [Dashboard](docs/dashboard.md) |
| How do I manage a cluster from Python? | [Typed commands over HTTP and gRPC](docs/cluster-api.md) · [Swagger UI](http://127.0.0.1:8000/docs) |
| Can teams share GPUs without seeing each other's files? | [Identity bindings and artifact access](docs/tenancy.md) |
| How much did each team use? | [Accounting and budgets](docs/accounting.md) · [Budget example](examples/cluster-budgets.json) |
| Is the CPU limiting throughput? | [CPU preparation and tuning](docs/cpu-tuning.md) |
| Can the service release idle capacity? | [Consolidation and optional providers](docs/providers.md) |
| What has run on hardware? | [Verification and deployment limits](docs/ci.md) · [Redis scaling measurements](docs/scale.md) |

Use `gpu-util cluster status` with an administrator credential. Try `gpu-util cluster consolidate --dry-run` to inspect a plan. Automatic infrastructure management is disabled by default.

## Deployment

Prebuilt Linux x64 images are available from [GitHub Container Registry](https://github.com/AndreyKhoroshilovV/gpu-utilizer/pkgs/container/gpu-utilizer). Choose `api` for the API and dashboard, `cuda12` for CuPy, or `pytorch` for PyTorch.

```shell
docker pull ghcr.io/andreykhoroshilovv/gpu-utilizer:0.5.1-api
```

Configure `ADMIN_API_KEY` or [an identity provider](docs/auth.md) before starting the API. Use HTTPS and gRPC with TLS across the network. Restrict Redis access and run only trusted handlers.

| Layout | Command | Services |
| --- | --- | --- |
| CPU development | `docker compose -f docker-compose.dev.yml up --build` | Redis, API and embedded agent |
| Single GPU service | `docker compose up --build` | Redis and API with an embedded GPU agent |
| Separate API and agent | `docker compose -f docker-compose.gpu.yml up --build` | Redis, API and GPU agent sharing the `artifacts` volume |

Set `HANDLER_MODULES` before starting Compose. Set `GPU_VARIANT=pytorch` to build the PyTorch image. The default GPU image includes CuPy for CUDA 12. Add any extra handler dependencies to the image.

To split the service manually, run these commands in separate terminals with the same `REDIS_URL`, `NAMESPACE` and shared artifact directory. Adjust the device list to match the host.

```shell
gpu-util serve --api-only --host 127.0.0.1
```

```shell
gpu-util agent --agent-id host1 --gpu-ids 0,1
```

One agent can own multiple GPUs. Each job attempt runs on one device. The [agent registry](gpu_utilizer/core/agent_registry.py) leases devices by UUID, with a hostname and index fallback. To use a provisioned MIG instance, set `--mig-uuid`. To restrict an agent to named queues, pass `--queues images,urgent` or set `QUEUES='["images","urgent"]'`. By default an agent can consume any queue it supports.

If a local inference engine already serves an [OpenAI-compatible completions API](https://docs.vllm.ai/en/stable/serving/online_serving/openai_compatible_server/), start the optional bridge.

```shell
gpu-util llm-agent --base-url http://127.0.0.1:8001/v1 --model local --slots 8
```

Submit `GPUTask(model="local", handler="llm.generate")` with a dictionary containing `prompt` and `max_tokens`. The bridge refills each slot independently as calls finish. The engine owns its GPU and handles token batching. The bridge uses a loopback endpoint and supports `LLM_API_KEY`.

Run `gpu-util --help` for commands including `submit`, `history`, `dead`, `retry`, `cancel --schedule` and `admin`.

### Failure and delivery semantics

- **Retries.** [Redis Lua scripts](gpu_utilizer/core/queue_scripts.py) make job transitions atomic. Expired attempts cannot overwrite newer results. If a worker disappears, lease recovery retries eligible jobs and sends exhausted failures to the DLQ. An acknowledgement can be lost after a side effect succeeds. Make external writes idempotent.
- **Storage.** The scripts access multiple keys on one Redis primary. Durability depends on Redis persistence. Compose enables Redis append-only file (AOF) persistence.
- **Scheduling.** Intervals are in seconds. Missed intervals coalesce into one run. `cancel_schedule()` stops future runs and `cancel()` targets one job. Jobs with no compatible agent stay queued until an eligible agent becomes available, the job is cancelled or its deadline expires.
- **Batch failures.** Cancelling an individual job preserves its neighbors' results in a shared GPU operation. A handler exception affects the entire invocation.

## Benchmarks

[Queue overhead and multi-agent tests](docs/queue-measurements.md) · [Redis recovery and backup drill](docs/recovery.md)

All measurements below used a single GeForce RTX 3070 with 8 GiB of VRAM. Models, traffic and warmup conditions differ between experiments.

### Four models on one GPU

We mixed Whisper Tiny, BiRefNet Lite, Real-ESRGAN x4plus and Stable Diffusion Tiny. The first run used a development checkout. We repeated all five modes with the [0.4.0 package from PyPI](https://pypi.org/project/gpu-utilizer/0.4.0/). Each number is the median of three runs.

Throughput uses a saturated queue with 16 requests in flight. On-time rate and p95 use a separate stream of 1,227 requests per mode across the three runs, at a nominal 6.699 requests/s. Each model had its own deadline.

| Mode | Overnight jobs/s | Replay jobs/s | Replay on time | Replay p95 |
| --- | ---: | ---: | ---: | ---: |
| GPU Utilizer, one worker | 17.48 | 15.77 | 91.56% | 387.4 ms |
| GPU Utilizer, joint tuning | 17.78 | 12.23 | 92.07% | 367.2 ms |
| GPU Utilizer, two workers | 18.17 | 14.35 | 94.88% | 329.0 ms |
| PyTorch, manual batches | 16.93 | 15.22 | 90.16% | 384.1 ms |
| Celery + Redis, manual batches | 16.28 | 14.15 | 87.47% | 456.7 ms |

One fixed worker had the highest median throughput in the PyPI replay. Two prewarmed workers had the best on-time rate at 94.88%, just below the 95% target. The adaptive configuration’s overnight lead over manual batching did not repeat. [Method, ranges and per-run data](docs/load.md#four-models-with-manual-batching).

### What does batching buy you?

[ResNet-18 on the same 64 JPEGs](docs/load.md#comparing-queues). Median images/s over three warm passes. Both queues used one worker with Redis on the same host.

| Work sent by the caller | GPU Utilizer | Celery solo | Direct PyTorch |
| --- | ---: | ---: | ---: |
| 64 single images, batching off | 69.1 | 84.7 | 140.7 |
| 8 prebuilt batches of 8 | 218.5 | 124.9 | 352.7 |
| 64 single images, scheduler groups them into batches of 8 | 183.6 | — | — |

In the [large JPEG and WAV test](docs/load.md#parallel-input-preparation), increasing CPU preparation from one thread to four raised throughput from **13.93 to 36.52 jobs/s** at the same batch size.

The [weight eviction test](docs/load.md#more-weights-than-vram) used 17.25 GiB of T5-XXL blocks on an 8 GiB card. GPU Utilizer averaged fewer weight loads (29 vs 38) than manual grouping. Median throughput was close (8.35 vs 8.10 jobs/s), and manual grouping had lower median latency (540 vs 643 ms).

[Triton and Ray Serve over HTTP](docs/load.md#triton-and-ray-serve) use the same JPEGs and ResNet-18 weights. Each server has its own PyTorch control because the HTTP client sends tensors one request at a time.

### How many workers?

<a href="docs/benchmark-python311-admission.json">
<picture>
  <source media="(max-width: 600px)" srcset="docs/figures/workers.en.mobile.svg">
  <img src="docs/figures/workers.en.svg" alt="After warmup, one worker without batching processed 133.54 jobs/s. With batching, three workers reached 789.96 jobs/s and four reached 720.89.">
</picture>
</a>

In the [preloaded queue test](docs/benchmark-python311-admission.json), three workers processed **1,536 jobs in 1.94 seconds** after 33.99 seconds of warmup. With a fourth worker, the average batch fell from 16 to 12.4 jobs and throughput dropped by 8.7%. The first run had batching disabled. Compare the last two rows to see how worker count affected throughput with the same batching settings.

The test used pretrained weights for ResNet-18, a super-resolution model and the Whisper Tiny encoder with synthetic inputs.

### 30 minutes of continuous traffic

<a href="docs/load-soak.json">
<picture>
  <source media="(max-width: 600px)" srcset="docs/figures/soak.en.mobile.svg">
  <img src="docs/figures/soak.en.svg" alt="Two workers completed 19,832 jobs. GPU utilization averaged 74.93% and VRAM use peaked at 5,624 MiB.">
</picture>
</a>

The [longer run](docs/load-soak.json) mixed Whisper Tiny, Real-ESRGAN x4plus, Stable Diffusion Tiny and BiRefNet Lite. All jobs finished in 1,800.45 seconds including initial weight loads, with no out-of-memory errors or crash restarts. NVML measures the entire GPU, including other applications.

### Single-request latency

In a [single-request benchmark](docs/latency.md) on Windows with Python 3.11, a higher-resolution batch timer reduced median ResNet-18 gRPC latency from 26.23 to 20.39 ms and p95 from 33.92 to 24.85 ms. Each variant ran 300 requests against one warm worker. The report includes a regression check and a CPU comparison with CinderX. The [mypyc experiment](docs/mypyc.md) runs separately.

Compare throughput, tail latency and peak memory on your own workload. The [benchmark report](docs/benchmark.md) includes the gRPC and HTTP comparison. The [load tests](docs/load.md) cover sustained traffic, bursts, profiling and fault recovery.

## What remains untested

The 0.4.0 release checks reached **[100% Python line coverage](docs/ci.md#code-coverage)** across Windows and Linux on December 30, 2026. Together the runs exercised all 18,101 measured lines in `gpu_utilizer`.

| Test run | Passed | Skipped | Excluded |
| --- | ---: | ---: | ---: |
| [Windows, RTX 3070, CUDA 13.2 and load tests](docs/ci.md#full-suite-with-cuda) | 1,903 | 4 | 0 |
| [Linux, CPU PyTorch and Redis in Docker](docs/ci.md#linux-cpu-check) | 1,877 | 16 | 14 GPU tests |

Two Windows skips cover POSIX file locks and passed on Linux. After the Windows memory probe fix, 404 focused Windows tests passed. A Linux follow-up with Pillow and torchvision passed the image adapter check. [How the runs were combined](docs/ci.md#combining-windows-and-linux).

The [two-GPU](tests/test_multi_gpu.py) and [two-host](tests/test_cluster_hosts.py) checks need additional hardware. Some passing tests use simulated devices or services.

| Area | Tested | Still untested |
| --- | --- | --- |
| Local queue and adapters | PyTorch, Transformers and Diffusers with small models on CPU and CUDA. ONNX Runtime on CPU. Private gRPC with both a local Redis executable and Docker | ONNX Runtime on GPU, production-sized models and multi-GPU local throughput |
| Multiple devices and hosts | API and a standalone agent on one machine | Scheduling across physical GPUs or hosts |
| NVIDIA MIG and MPS | [Partition selection and leases](tests/test_devices.py) with simulated driver responses, [MPS client behavior](tests/test_mps.py) | Physical GPU partitions and multiple processes using a live MPS daemon on Linux |
| Containers | Three Compose configurations and all four Docker builds. The `api` and `dev` images passed HTTP and gRPC checks. A test container with `--gpus all` ran PyTorch on CUDA 13.2 and all five CuPy handlers over gRPC on CUDA 12.9 | GPU execution in the release images `pytorch` and `cuda12` |
| External servers | [ResNet-18 on live Triton and Ray Serve](docs/load.md#triton-and-ray-serve), [LLM adapter](tests/test_api_llm.py) with mock responses | Live language model server, concurrent HTTP clients and server-side dynamic batching |
| Authentication | Local [Keycloak 26.8.4](docs/auth.md#keycloak), Chrome login, group permissions, key issuance and revocation, OAuth over HTTP and gRPC. [JWT checks](tests/test_identity.py) | Other identity providers, an external HTTPS proxy and live Teleport Application Access |
| Sustained load and failures | [30 minutes of traffic](docs/load-soak.json), a Redis restart and worker termination | A 24-hour run and Redis primary failover |

[GitHub Actions](https://github.com/AndreyKhoroshilovV/gpu-utilizer/actions/workflows/ci.yml) runs CPU tests on Ubuntu with Python 3.11–3.14. [CI](docs/ci.md#code-coverage) reports line and branch coverage separately on Python 3.11 and tests the installed wheel against Redis 7. A [Slurm integration job](docs/slurm.md#reproduce-the-integration-tests) starts a disposable cluster and checks allocation, drain and crash recovery.

## Configuration

Set environment variables or use a `.env` file. Encode lists and dictionaries as JSON. See [Settings](gpu_utilizer/config/settings.py) for the full list and validation rules.

### Service and storage

| Setting | Default | Purpose |
| --- | --- | --- |
| `HOST`, `PORT` | `127.0.0.1`, `8000` | HTTP listener and dashboard |
| `REDIS_URL` | `redis://localhost:6379` | Redis primary shared by API and agents |
| `NAMESPACE` | `gpu_utilizer:v2` | Redis key prefix for the queue |
| `GPU_UTIL_URL` | `grpc://127.0.0.1:50051` | SDK and CLI destination |
| `GRPC_ENABLED`, `GRPC_HOST`, `GRPC_PORT` | `true`, `127.0.0.1`, `50051` | gRPC listener |
| `GRPC_CERT_FILE`, `GRPC_KEY_FILE` | Unset | TLS certificate chain and private key |
| `API_KEY`, `ADMIN_API_KEY` | Unset | Static client and administrator credentials on the server. They must differ if both are set |
| `ALLOW_UNAUTHENTICATED` | `false` | Open access for isolated local development |
| `MAX_REQUEST_BYTES`, `MAX_RESULT_BYTES` | `16777216`, `8388608` | Request body and serialized result limits |
| `ARTIFACT_ROOT`, `MAX_ARTIFACT_MB` | `.gpu-artifacts`, `512` | Shared binary storage and upload limit in MiB |
| `ARTIFACT_TTL` | `0` | Unreferenced file lifetime in seconds. Zero disables cleanup |

### GPU agents

| Setting | Default | Purpose |
| --- | --- | --- |
| `HANDLER_MODULES` | `[]` | Python modules to import on workers |
| `GPU_IDS`, `MAX_WORKERS`, `MIN_WORKERS` | `[0]`, `4`, `0` | Device indices and agent-wide pool limits |
| `AUTO_SCALING` | `true` | Resize the pool based on demand and capacity |
| `SCALE_DOWN_THRESHOLD` | `5` minutes | Idle time before removing a worker above `MIN_WORKERS` |
| `WORKER_CPU_THREADS` | Inherited | OpenMP and MKL threads per process. Try `1` with multiple workers per GPU |
| `MODEL_WARMUP` | `{}` | Model loader names mapped to versions to preload in every worker |
| `MODEL_CACHE_MB` | `0` | Declared model size budget per process in MiB. Zero removes the cap |
| `MODEL_CPU_CACHE_MB` | `0` | Host memory budget per process in MiB. Zero disables automatic offload |
| `MODEL_SHARED_CACHE_MB` | `0` | Node budget in MiB for [immutable inference weights](docs/gpu-execution.md#immutable-inference-weights). Zero disables sharing |
| `MODEL_SHARED_CACHE_DIR` | `~/.cache/gpu-utilizer/weights` | Private directory shared by trusted workers on one host |
| `MODEL_STAGING_MB` | `16` | Total pinned MiB per process for two weight transfer buffers. Zero selects synchronous copies |
| `MPS_MODE` | `inherit` | `auto` checks for a connection. `required` makes it mandatory at startup |
| `MPS_PIPE_DIRECTORY`, `MPS_ACTIVE_THREAD_PERCENTAGE` | CUDA environment | MPS pipe directory and worker compute limit from 1 to 100 for `auto` and `required` |
| `VRAM_RESERVE_MB` | `256` | Memory headroom per device in MiB |
| `STRICT_TELEMETRY` | `false` | Block admission when reliable memory telemetry is unavailable |
| `SHARED_MEMORY_THRESHOLD_BYTES` | `1048576` | Child-process input size threshold. Zero disables shared memory |

### Scheduling and recovery

| Setting | Default | Purpose |
| --- | --- | --- |
| `QUEUES` | All | Queue names the agent may consume |
| `SCHEDULING_POLICY` | `priority` | Strict priority, weighted `fair_share` (8/4/2/1/1) or shortest job first (`sjf`) within a class |
| `ADAPTIVE_SCHEDULING`, `PERSIST_PROFILES`, `PREDICTIVE_WARMUP` | `true` for each | Tune workloads, save profiles in Redis and warm up likely models |
| `ENABLE_PREEMPTION` | `true` | Request that a resumable job yield |
| `CANCELLATION_GRACE_PERIOD` | `1` s | Cleanup time after signalling cancellation of the last active member. Use `0` for immediate interruption |
| `MAX_QUEUE_SIZE`, `MAX_SCHEDULED_SIZE` | `10000` each | Separate active and scheduled limits per priority |
| `USER_LIMIT`, `TEAM_LIMIT`, `PROJECT_LIMIT` | Unset | Concurrent jobs per supplied ID |
| `HANDLER_LIMITS` | `{}` | Active job limits by handler, e.g. `{"vision.classify":8}` |
| `LEASE_TTL`, `REAP_INTERVAL` | `30` s, `10` s | Attempt lease duration and expired lease check interval |
| `RETRY_BACKOFF` | `1` s | Initial retry delay, increasing to 60 seconds |
| `SHUTDOWN_GRACE` | `30` s | Time to finish active work during shutdown |
| `RESULT_TTL` | `86400` s | Retention of results, history and completed idempotent submissions |
| `DEAD_LETTER_QUEUE_SIZE` | `1000` | Maximum failures retained for manual replay |

## Development

The default `dev` group includes Ruff, ty and pytest. The static checks run on CPU in [CI](.github/workflows/ci.yml). If you are working with GPU examples, keep the corresponding `--extra` when syncing.

```shell
uv sync --locked
uv run --no-sync ruff check .
uv run --no-sync ruff format --check .
uv run --no-sync ty check --error-on-warning
```

Use `uv run --no-sync ruff check --fix .` followed by `uv run --no-sync ruff format .` to apply fixes. Ruff and ty skip generated gRPC bindings. Run all three checks with `uv run --no-sync pre-commit run --all-files` or install the optional hook with `uv run --no-sync pre-commit install`.

### Tests

```powershell
uv run --no-sync python -m pytest
$env:GPU_UTILIZER_TEST_REDIS_URL = 'redis://127.0.0.1:6379/15'
uv run --no-sync python -m pytest -m integration
```

Use a dedicated Redis database. Integration tests create unique prefixes and clean up their own entries. See the [CI guide](docs/ci.md) for the two-GPU test and [benchmark methodology](docs/benchmark.md) for hardware runs.

### Further reading

[Architecture](gpu_utilizer_architecture.md) · [Operations and SDK](docs/operations.md) · [Dashboard](docs/dashboard.md) · [GPU execution](docs/gpu-execution.md) · [External models](docs/external-models.md)

[MIT License](LICENSE)
