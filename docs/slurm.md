# Run GPU Utilizer on Slurm

[Русский](slurm.ru.md) · [Cluster setup](cluster.md) · [Deployment](operations.md)

[Slurm](https://slurm.schedmd.com/overview.html) schedules access to a shared cluster. Ask it for two nodes with a GPU each for an hour. When the request reaches the front of the queue, Slurm starts one GPU Utilizer agent per node. The agents can process thousands of Redis jobs, retain models in VRAM and form batches until the allocation ends.

```mermaid
flowchart LR
  L[Login node] -->|sbatch| S[Slurm]
  S -->|srun| A[Agent on node 1]
  S -->|srun| B[Agent on node 2]
  C[Application] -->|HTTP or gRPC| API[API service]
  API <--> R[(Redis)]
  R <--> A
  R <--> B
  A --> G1[Allocated GPU]
  B --> G2[Allocated GPU]
```

There are two kinds of IDs. A Slurm job ID identifies the allocation. Each application job has its own GPU Utilizer ID for results, retries and cancellation. The local `@gpu` queue stays in the calling process. Use the [server API](../README.md#scale-beyond-one-machine) to reach remote agents.

## Prepare the nodes

- Use an existing Linux cluster with the Slurm commands on the login node and `srun` on the batch host. Install GPU Utilizer 0.5.0 or later on the login node. Install the same build, the handler package and its dependencies on every compute node. The integration adds no Python dependencies.
- Keep Redis and `gpu-util serve --api-only` running outside the allocation. Configure API authorization on the service. Compute nodes need private access to Redis and any shared artifacts.
- Prepare an agent-only `.env` in a trusted working directory visible on every node. Restrict its permissions to the submitting account. Substitute your own Redis address and installed handler module.

```dotenv
REDIS_URL=redis://redis.internal:6379
NAMESPACE=vision
ARTIFACT_ROOT=/shared/vision/artifacts
HANDLER_MODULES=["vision.jobs"]
QUEUES=["vision"]
SHUTDOWN_GRACE=30
```

Match `REDIS_URL`, `NAMESPACE` and `ARTIFACT_ROOT` on the API. The generated job uses [`sbatch --export=NIL`](https://slurm.schedmd.com/sbatch.html) to avoid copying the login environment, including tokens and a stale CUDA mask. Slurm still supplies its own variables. A virtual environment activated on the login node does not activate on compute nodes. Use `--agent-path` for a shared executable or a wrapper that loads site modules and forwards `"$@"`. For custom `srun` paths use your site's batch script as shown below.

## Request GPUs

Preview the exact script anywhere, including on a laptop. This does not contact Slurm.

```bash
gpu-util slurm submit --time 01:00:00 --partition gpu --nodes 2 \
  --gpus-per-node 1 --cpus-per-task 4 --mem 32G --queues vision \
  --workdir /shared/vision --agent-path /shared/venv/bin/gpu-util --dry-run
```

On the login node, omit `--dry-run` to reserve resources under your Slurm account. Adjust the partition to match the site. Optional `--account`, `--qos` and `--gpu-type a100` select billing, service class and a site-defined GPU type. `--time` is required. Idle agents hold the allocation until you release it or the time limit approaches.

```bash
allocation=$(gpu-util slurm submit --time 01:00:00 --partition gpu --nodes 2 \
  --gpus-per-node 1 --cpus-per-task 4 --mem 32G --queues vision \
  --workdir /shared/vision --agent-path /shared/venv/bin/gpu-util)
gpu-util slurm status
gpu-util slurm status "$allocation"
```

Already inside `salloc` or a batch script with GPUs? Start the [job step](https://slurm.schedmd.com/srun.html) directly in the shared working directory. This uses the step's environment. Set the time limit and warning signal in the allocation request.

```bash
srun --ntasks-per-node=1 --kill-on-bad-exit=1 /shared/venv/bin/gpu-util slurm agent --queues vision
```

## Inspect and release

- `status` returns JSON for your active agents' allocations. `PENDING` includes the scheduling reason. `RUNNING` means Slurm started the job. Check `gpu-util cluster status` on the API and `slurm-<id>.out` for actual agent readiness. The agent ID includes the cluster, job, step, task rank and node.
- `status "$allocation"` also checks recent exits via `scontrol`. Older records require [`sacct`](https://slurm.schedmd.com/sacct.html) with job comments retained. Missing records do not imply success. After a submission timeout, check `status` before retrying to avoid duplicate allocations.
- `gpu-util slurm cancel "$allocation" --drain` sends `SIGINT` to the named `srun` step. Agents stop accepting work, allow up to `SHUTDOWN_GRACE` seconds for running tasks and release their leases. A job may already be `RUNNING` during its prolog. If [squeue](https://slurm.schedmd.com/squeue.html) cannot identify exactly one matching agent step, the command returns an error. Retry after the agents are ready. Verify the final state with `status`. A graceful stop can finish as `COMPLETED`.
- `gpu-util slurm cancel "$allocation"` uses [`scancel`](https://slurm.schedmd.com/scancel.html). Use it for pending jobs or a forced stop. This can interrupt handlers. The client matches your user, the exact allocation ID, job name and marker before signalling. Jobs submitted manually remain under your control through Slurm.
- By default `--signal-before 60` requests `SIGINT` before the time limit. Slurm can send it up to 60 seconds early. Leave room for shutdown, especially for short jobs. `--signal-before 0` disables the warning. Node loss or immediate preemption can bypass cleanup. Use idempotent handlers and [retry settings](cluster.md).

## Python

```python
from gpu_utilizer.slurm import SlurmClient, SlurmJob

client = SlurmClient(timeout=30)
job = SlurmJob(
    time="01:00:00", partition="gpu", nodes=2, queues="vision",
    workdir="/shared/vision", agent_path="/shared/venv/bin/gpu-util",
)
print(job.preview())
# On the login node, submit once and retain the reference.
# allocation = client.submit(job)
# print(client.status(allocation))
# client.cancel(allocation, drain=True)
```

## Resource boundaries

Queue names must be 1–128 characters long. Commas, leading or trailing whitespace, CR, LF and NUL are invalid. In `--queues`, commas separate names. For example, `--queues images,urgent` selects two queues. Use the same names when submitting jobs.

Jobs already stored in Redis keep their exact queue names. If a name contains a comma or surrounding whitespace, only an agent without a queue filter can process it. Use such an agent only where it may serve every queue in the namespace.

A numeric [job step](https://slurm.schedmd.com/srun.html) needs a GPU grant in `SLURM_STEP_GPUS` or `SLURM_GPUS_ON_NODE`. Only the batch script can fall back to `SLURM_JOB_GPUS`. A stale CUDA mask alone cannot grant access.

One agent owns all GPUs assigned to its step on a node. Slurm can [renumber devices](https://slurm.schedmd.com/gres.html). The agent resolves `CUDA_VISIBLE_DEVICES` through CUDA and NVML, checks the count and verifies UUIDs again before acquiring Redis leases. Each worker sees only its assigned UUIDs. Missing telemetry, ambiguous masks and mixed MIG allocations fail closed. A single visible MIG instance uses logical device 0. Enforce hardware access with the cluster's device cgroups.

After a crash, the new Slurm agent waits up to 16 seconds for the previous 15-second Redis lease to expire. It checks UUIDs and attempts to acquire all locks atomically every half second. A healthy agent keeps its lease. A persistent conflict fails the new allocation. A stop request interrupts the wait.

The CPU budget is capped at `SLURM_CPUS_PER_TASK` (one CPU when absent). The agent limits the number of workers to that budget where possible and divides the budget among them. This caps even an explicit `WORKER_CPU_THREADS`. Two workers sharing two CPUs each get one OpenMP/MKL thread. If `MIN_WORKERS` or the GPU count requires more workers than CPUs, the agent warns and assigns one thread per required worker. Request more CPUs to avoid contention. Set `MAX_WORKERS` to at least the GPU count and leave `SERVER_ID` unset in a shared configuration so hosts remain distinct.

## Reproduce the integration tests

The [CI job](../.github/workflows/slurm.yml) runs a disposable single-node Slurm 24.11 cluster, Redis, MariaDB and Slurm accounting. The [tests](../tests/test_slurm_cluster.py) exercise the installed package, two concurrent workers, early and active drains, recovery after `SIGKILL`, a CPU-only step, status lookup after controller cleanup and queue validation. No existing cluster or credentials are needed.

Both modes also inject failures. The tests corrupt the response after a real submission, check for duplicate jobs, simulate command timeouts and verify that the client rejects foreign accounting records. A [batch probe](../tests/slurm/allocation_probe.py) exercises CPU limits and invalid device assignments with simulated GPU and MIG identities.

Run from the checkout in Bash. The following commands simulate CUDA device discovery and NVML readings on a CPU runner.

```bash
(
  set -e
  docker build -f Dockerfile.slurm -t gpu-utilizer:slurm-test .
  network=$(docker network create --internal "gpu-utilizer-slurm-$$")
  trap 'docker network rm "$network"' EXIT
  docker run --rm --init --hostname slurm-test --network "$network" gpu-utilizer:slurm-test
)
```

For a real CUDA driver check, add `--gpus device=0 -e GPU_UTILIZER_SLURM_CUDA=1` before the image name in `docker run`. This path reads and writes device memory on an RTX 3070. Both modes use a simulated Slurm GRES file. Multi-node hardware, physical MIG, federation and production device isolation remain unverified.
