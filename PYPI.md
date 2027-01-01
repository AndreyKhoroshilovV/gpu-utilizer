# GPU Utilizer

**GPU Utilizer** is a Python job queue for NVIDIA GPUs. It groups compatible inputs and passes them to your function in a batch. Start in a Python 3.11+ project with uv. Leave `GPU_UTIL_URL` unset.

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

The in-process queue keeps jobs in memory. This example runs on CPU without Redis or credentials and checks result order. Automatic batching starts at one input and grows with demand. For GPU inference, see the [PyTorch example](https://github.com/AndreyKhoroshilovV/gpu-utilizer/blob/main/examples/auto_batch.py) and [model adapters](https://github.com/AndreyKhoroshilovV/gpu-utilizer/blob/main/docs/adapters.md).

**Redis is the primary server mode.** When several applications share workers or jobs must outlive the client, start the services together with Docker Compose. Register your handlers on the workers and connect the client with `gpu.connect(url, api_key=key)`.

[Quick start](https://github.com/AndreyKhoroshilovV/gpu-utilizer#quick-start) · [Русский](https://github.com/AndreyKhoroshilovV/gpu-utilizer/blob/main/README.ru.md) · [Architecture](https://github.com/AndreyKhoroshilovV/gpu-utilizer/blob/main/gpu_utilizer_architecture.md)

## Start the Redis server with Docker Compose

Use [Docker Compose](https://github.com/AndreyKhoroshilovV/gpu-utilizer#quick-start) to run Redis, the API, the dashboard and the GPU agent together. The Compose files are in the repository and source archive. From the extracted project root, set `ADMIN_API_KEY` to a random secret and run `docker compose up --build -d --wait`. The default setup requires Docker with NVIDIA GPU access. For CPU development, use `docker compose -f docker-compose.dev.yml up --build -d --wait` instead.

Sign in to the [dashboard](http://127.0.0.1:8000/) and select **Submit job → Use example → Submit and wait**. The `echo` example checks the queue on CPU.

For the Python client or a server outside Docker, install the package in a Python 3.11+ virtual environment with `python -m pip install "gpu-utilizer==0.5.1"` or `uv add "gpu-utilizer==0.5.1"`. To send `@gpu` jobs to the server, set `GPU_UTIL_URL=grpc://127.0.0.1:50051` and `API_KEY` in the client environment. Create a client key with `jobs:submit` and `jobs:read` in the dashboard and register the handler on the workers.

## Run agents on Slurm

With GPU Utilizer 0.5.0 or later, a single [Slurm allocation](https://github.com/AndreyKhoroshilovV/gpu-utilizer/blob/v0.5.1/docs/slurm.md) can serve many Redis jobs. Keep Redis and the API outside the allocation. Preview a one-hour request for one GPU on each of two nodes without contacting Slurm.

```bash
gpu-util slurm submit --time 01:00:00 --nodes 2 --queues images,urgent --dry-run
```

Queue names must be 1–128 characters long. Commas, leading or trailing whitespace, CR, LF and NUL are invalid. In `--queues`, commas separate names. For example, `--queues images,urgent` selects two queues.

## Preview a Beam Cloud agent

[Beam Cloud](https://github.com/AndreyKhoroshilovV/gpu-utilizer/blob/v0.5.1/docs/beam.md) can host a single GPU agent that consumes your existing Redis queue. Preview the plan offline with `gpu-util beam start --gpu L4 --queues images --duration 300 --dry-run`. Only `--apply` creates a billable Pod. Package your handlers in the image and configure a password-protected Redis connection over TLS before deployment. We tested the SDK with simulated network calls. We have not run a live Beam Pod.

## Why queue GPU work?

Suppose eight people upload photos to your app at once. Classifying one photo at a time can leave much of the GPU idle. Loading a separate copy of the model for each request can quickly fill GPU memory.

With GPU Utilizer, your Python app queues one job per photo and returns a job ID to each user. A background **worker** can run several photos through the same model in a single **batch**. Each job gets its own result. By default, the team, project and user IDs must match for a shared batch.

Like [Sidekiq](https://github.com/sidekiq/sidekiq/wiki/The-Basics), a background job queue for Ruby, GPU Utilizer in server mode uses Redis to hand jobs off to workers. When assigning a job, the scheduler checks which workers already have the model loaded and estimates how much GPU memory the job will need.

For an occasional request, calling a model that’s already loaded may be faster.

## Run the server demo

The standalone demo runs its own server. Stop the Compose stack with `docker compose down` first, using the same Compose file you started it with. Skip the Docker command if you already have Redis. Set `REDIS_URL` to use another Redis instance.

**The dashboard, API docs and job operations require authentication by default.** Generate a random admin key in a password manager using printable ASCII characters without spaces. The examples below use PowerShell 7.1+ to prompt for it without saving it in shell history.

```powershell
docker run --rm -d --name gpu-util-demo-redis -p 127.0.0.1:6379:6379 redis:7-alpine
$env:ADMIN_API_KEY = Read-Host -MaskInput 'ADMIN_API_KEY'
gpu-util doctor
gpu-util demo
```

The demo opens the local dashboard and sends CPU jobs to a worker. Sign in to the [dashboard](http://127.0.0.1:8000/) with the admin key, then open [Swagger UI](http://127.0.0.1:8000/docs), [ReDoc](http://127.0.0.1:8000/redoc) or the [OpenAPI schema](http://127.0.0.1:8000/openapi.json) in the same browser. These pages require `jobs:read`. Use **Authorize** in Swagger UI to send requests with a client key. Pass `--no-browser` on a headless machine. Press Ctrl+C before starting another server.

## Run your own jobs

The starter template explicitly enables anonymous access for local development. Turn it off when creating your project.

```powershell
gpu-util init my_queue
Set-Location my_queue
(Get-Content .env.example) -replace '^ALLOW_UNAUTHENTICATED=true$', 'ALLOW_UNAUTHENTICATED=false' | Set-Content .env
```

Start Redis with `docker compose up -d --wait` from `my_queue` if needed. In the same directory, start the server.

```powershell
$env:ADMIN_API_KEY = Read-Host -MaskInput 'ADMIN_API_KEY'
python -m gpu_utilizer.cli serve
```

In a second terminal in the same directory and virtual environment, enter the same admin key to create a client key. Each secret is returned only once. The default lifetime is 24 hours.

```powershell
$env:ADMIN_API_KEY = Read-Host -MaskInput 'ADMIN_API_KEY'
$env:API_KEY = (gpu-util admin keys issue --name sender --scope jobs:submit | ConvertFrom-Json).key
gpu-util submit --handler numbers.square --data 7 --memory-mb 0
```

The sender receives a job ID. To read results, issue a separate key with `jobs:read` as well. Keep issued keys only on clients.

```powershell
$env:API_KEY = (gpu-util admin keys issue --name client --scope jobs:submit --scope jobs:read | ConvertFrom-Json).key
$env:ADMIN_API_KEY = $null
python client.py
```

The expected output is `[1, 4, 9, 16]`.

To add a batched handler, append this function to `tasks.py` and restart the server.

```python
from gpu_utilizer import gpu_task


@gpu_task("numbers.double", max_batch_size=16, max_batch_wait_ms=5, memory_mb=0)
def double(ctx, values):
    return [value * 2 for value in values]
```

Submit a group from the client.

```python
from tasks import double

assert double.map([2, 4, 6]).get(timeout=30) == [4, 8, 12]
```

When finished, stop the example Redis container with `docker stop gpu-util-demo-redis` if you started it.

### Cancelling long jobs

In a Redis-backed worker, check `ctx.is_cancelled()` between steps and release resources in `finally`. The check reads shared memory. You have `CANCELLATION_GRACE_PERIOD` seconds for cleanup once the agent signals cancellation of the last active member (default 1, set 0 for immediate interruption). The accepted cancellation stays terminal even if the worker returns a value.

Check `ctx.batch[i].is_cancelled()` to skip a single input. Return one entry per input in the original order, using `None` for skipped jobs. Use `ctx.should_yield()` for resumable preemption. See the [handler example](https://github.com/AndreyKhoroshilovV/gpu-utilizer/blob/v0.5.1/examples/jobs.py).

### Local development without sign-in

Only on an isolated loopback server, copy the starter's `.env.example` to `.env` unchanged to opt into `ALLOW_UNAUTHENTICATED=true`. For the demo, use `ALLOW_UNAUTHENTICATED=true gpu-util demo` in Bash or set `$env:ALLOW_UNAUTHENTICATED = 'true'` before `gpu-util demo` in a fresh PowerShell terminal. Anyone who can reach the server can control the queue. Key management is disabled. Remove this flag before configuring keys or SSO.

## GPU support

Install a [CUDA-enabled PyTorch build](https://pytorch.org/get-started/locally/) that matches your driver before installing `gpu-utilizer[pytorch]`. For the built-in synthetic CuPy workloads on CUDA 12, use `gpu-utilizer[cuda]`. These extras are optional.

Check your installation with `gpu-util doctor --require-cuda`. Run `gpu-util benchmark` for a local PyTorch CUDA microbenchmark without external model weights. Queue throughput and latency depend on your handlers, inputs and worker count.

## Testing and hardware limits

[Queue measurements](https://github.com/AndreyKhoroshilovV/gpu-utilizer/blob/v0.5.1/docs/queue-measurements.md) · [Four-model comparison](https://github.com/AndreyKhoroshilovV/gpu-utilizer/blob/v0.5.1/docs/load.md) · [Redis recovery drill](https://github.com/AndreyKhoroshilovV/gpu-utilizer/blob/v0.5.1/docs/recovery.md)

[CI](https://github.com/AndreyKhoroshilovV/gpu-utilizer/actions/workflows/ci.yml) runs CPU tests on Python 3.11–3.14 and exercises the installed package against Redis over gRPC and HTTP. [Hardware tests and limitations](https://github.com/AndreyKhoroshilovV/gpu-utilizer/blob/v0.5.1/docs/ci.md) cover a single RTX 3070. Cluster simulations do not establish throughput on physical multi-GPU servers.

See `docs/native.md` in the source distribution for the ResNet-18 comparison of CPython 3.14, mypyc and mypyc with CinderX. The native wheel still requires a matching CPython interpreter.

- The two-GPU test was skipped. Multi-host scheduling, physical MIG partitions and a live MPS daemon remain untested.
- The LLM adapter and Triton client used simulated HTTP responses. The integration tests did not run against live inference servers.
- Local Keycloak 26.8.4 tests covered browser login, permissions and OAuth access tokens over HTTP and gRPC. Teleport tests used simulated responses.
- [GitHub Actions](https://github.com/AndreyKhoroshilovV/gpu-utilizer/actions/runs/52313811326) tested Python 3.11–3.14 on Ubuntu, checked all three Compose configurations and built all four Docker images. A separate GPU test container ran PyTorch and all five built-in CuPy handlers. GPU execution in the `pytorch` and `cuda12` release images remains untested.
- A 24-hour load test and Redis primary failover remain unverified.

## Server operating limits

- Each attempt runs on one worker and one GPU or provisioned MIG instance. Models are cached per process.
- Bindings default to loopback. Use HTTPS and gRPC with TLS across the network. Restrict Redis access and run only trusted handlers.
- The static server `API_KEY` grants client permissions. Administration requires a separate `ADMIN_API_KEY` or `gpu:admin` from a trusted provider. See `docs/auth.md` in the source distribution for access keys, OAuth, OIDC and Teleport.
- Jobs can run again after a lost acknowledgement. Make external writes idempotent.
- Use the same Redis namespace on the API and its agents. The default is `gpu_utilizer:v2`.

Licensed under MIT.
