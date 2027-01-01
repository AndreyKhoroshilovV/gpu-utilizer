# Run a GPU Utilizer agent on Beam Cloud

[Русский](beam.ru.md) · [Cluster setup](cluster.md) · [Beam Python SDK](https://docs.beam.cloud/v2/reference/py-sdk)

GPU Utilizer 0.5.1 can request one Beam Pod with one GPU. Keep your API and Redis running outside the Pod. Applications submit jobs to the API, which queues them in Redis. The agent connects out to Redis, runs the handlers and writes results back. It exposes no inbound ports.

**Only `gpu-util beam start --apply` requests a billable Pod.** Preview the default PyTorch image without credentials, the Beam SDK or cloud access.

```bash
gpu-util beam start --gpu L4 --queues images --duration 300 --dry-run
```

Omitting both flags also prints the plan. A preview cannot confirm GPU availability, image access, the Redis connection or pricing. Check the rates and spending limits in the intended Beam workspace before applying. An idle Pod may still cost money.

## Prepare the service and secrets

1. Use a Redis endpoint reachable from both the API and Beam. Restrict network access. Create a Beam secret named `REDIS_URL` with a password-protected TLS URL such as `rediss://user:PASSWORD@redis.example.org:6380/0`. URL-encode credentials. Query options are rejected. The agent ignores local `.env` files.
2. On the API host, configure the same Redis database, `NAMESPACE=demo` and [API authentication](auth.md). Start `gpu-util serve --api-only`. Reserve the `beam-demo` queue for this handler. Avoid other agents with unrestricted queues in this namespace.
3. On the operator's machine install `uv` and GPU Utilizer 0.5.1. Supply `BEAM_TOKEN` from your secret manager for remote operations. Keep credentials out of the image, command arguments and source tree. The plan references only the Redis secret by name.

## Package the handler

The client does not upload your working directory. Save this small CUDA check as `jobs.py` in a dedicated build directory. It returns 49 for an input of 7.

```python
from gpu_utilizer import gpu_task


@gpu_task("beam.square", queue="beam-demo")
def square(ctx, value):
    import torch

    return torch.tensor(value, device=f"cuda:{ctx.device}").square().item()
```

Create a `Dockerfile` beside it. The [base image](../Dockerfile) includes PyTorch and sets `PYTHONPATH=/app`. Disable its HTTP health check because this agent runs without an API server.

```dockerfile
FROM ghcr.io/andreykhoroshilovv/gpu-utilizer:0.5.1-pytorch
COPY jobs.py /app/jobs.py
HEALTHCHECK NONE
```

Replace `example` with your registry owner. Build the image, check its imports and publish it to a registry Beam can read. Review what the image contains before sharing it.

```bash
IMAGE=ghcr.io/example/beam-jobs:0.5.1
docker build -t "$IMAGE" .
docker run --rm "$IMAGE" python -c "import jobs, torch"
docker push "$IMAGE"
```

Preview the actual image. Repeat `--handler-module` for additional installed modules. Use an immutable image digest instead of a tag when reproducibility matters.

```bash
gpu-util beam start --gpu L4 --queues beam-demo --namespace demo \
  --image "$IMAGE" --handler-module jobs --duration 300 --dry-run
```

Check the image, queues, namespace, handler modules, GPU, CPU and RAM in the JSON. Defaults are 4 CPUs, 16,384 MiB of host RAM and 3,600 seconds. The agent accepts 60–86,400 seconds. Beam queue names also reject the template prefix `${{`.

## Start, submit and stop

After approving the cost, replace `--dry-run` with `--apply` **once**. Save the returned `task_id` and `container_id`. If a request times out or the response is incomplete, check the [Beam dashboard](https://platform.beam.cloud/) before retrying. A second request can create another paid Pod.

Wait for the agent to appear in the [cluster dashboard](dashboard.md#cluster-dashboard). On the application host, set `GPU_UTIL_URL` to your API endpoint and `API_KEY` to a client key with `jobs:submit` and `jobs:read`. Use TLS across the network. The client needs neither Beam credentials nor direct Redis access.

```python
from gpu_utilizer import GPUTask, GPUUtilizer

task = GPUTask(model="demo", handler="beam.square", queue="beam-demo")
with GPUUtilizer() as client:
    job_id = client.submit_sync(task, 7)
    print(job_id)
    result = client.wait_for_result_sync(job_id, timeout=120)
    print(result.status, result.result_data)
```

Use the GPU Utilizer job ID for results. Use the Beam task ID to inspect the cloud task.

```bash
gpu-util beam status "$TASK_ID"
```

At the end of `--duration` the agent begins draining. The plan sets `keep_warm_seconds` to the duration plus 60 seconds. Neither timer guarantees a billing cutoff. For an early stop, [drain the remote GPU](cluster-api.md) and wait for active jobs to finish. The next command requests immediate termination of the **container** and can interrupt work. Verify termination in Beam.

```bash
gpu-util beam stop "$CONTAINER_ID" --confirm
```

## Verification and limits

- Select an explicit [supported NVIDIA GPU type](../gpu_utilizer/beam/client.py), such as `L4` or `H100`. The agent requires one visible full CUDA GPU with NVML telemetry. CPU fallback, MIG and multiple GPUs per Pod are unsupported. The Pod does not mount your API host's artifact directory. The example uses small inline inputs and outputs.
- The [local integration test](../tests/test_beam_live.py) exercises queue filtering and GPU release with CUDA and a private Redis server over TLS. It requires no Beam account.
- Remote commands use an isolated Python 3.11 environment with `beam-client==0.2.246` and `beta9==0.1.304` to avoid protobuf conflicts. The first call may download dependencies.
- The [SDK contract test](../tests/beam_sdk_contract.py) uses the real SDK with simulated runtime preparation and network transport for creation, status and termination. No cloud Pod was launched. Image pulling, secret injection, connectivity, execution on Beam GPUs, shutdown timing and actual cost remain unverified.
