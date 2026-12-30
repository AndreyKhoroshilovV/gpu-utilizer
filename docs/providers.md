# GPU consolidation and infrastructure providers

[Русский](providers.ru.md) · [Settings](../gpu_utilizer/providers/config.py) · [Controller](../gpu_utilizer/core/consolidation.py) · [Adapters](../gpu_utilizer/providers/cloud.py)

**Start in preview mode.** The default settings are `enabled=false`, `dry_run=true` and `manage_cloud=false`. A preview does not contact the cloud SDK, send commands or change the controller's desired state. The live cluster still publishes heartbeats and collects forecasts.

## Try logical consolidation first

Run a [split deployment](../README.md#deployment) with authenticated administration. All processes need the same Redis primary and namespace. Use a unique agent ID and a stable `SERVER_ID` shared by all agents on one host. Set `PLACEMENT_MODE=cluster` on agents. This example assumes four GPUs on `lab-a` and at least one device labeled `interactive` via `DEVICE_GROUPS='{"0":"interactive"}'`. The strategy favors busy, warm devices. The controller independently decides which devices can drain.

```bash
export PLACEMENT_MODE=cluster
export PLACEMENT_STRATEGY=consolidation
export CONSOLIDATION='{"enabled":true,"dry_run":true,"min_active":2,"group_min":{"interactive":1},"headroom":0.25,"hysteresis":0.10,"max_migrations":1,"resources":[{"name":"lab","server_id":"lab-a","gpu_count":4}]}'
gpu-util serve --api-only
```

From an authenticated admin client with `GPU_UTIL_URL` and `API_KEY` set, inspect the plan.

```bash
gpu-util cluster devices
gpu-util cluster consolidate --dry-run
gpu-util providers list
gpu-util providers request lab stop --dry-run
gpu-util providers status
```

Only after checking topology, limits and ownership, set `dry_run=false` on the controller to enable **automatic** reconciliation. The policy runs every 15 seconds by default. CLI mutations additionally require `--apply`. A provider request persists the desired state in Redis. A `start` request keeps the named resource active. A `stop` request prioritizes a drain subject to all limits. Set the opposite intent to reverse it. A static server supports logical drain and resume only. External calls always require an explicitly configured resource. With an empty resource list, logical consolidation covers all eligible agents in the namespace. A nonempty list also restricts logical drains to those server IDs. Mark essential hosts `reserved=true`.

## How the controller decides

1. Require six observed 30-second Redis windows before reducing capacity. Estimate required throughput from recent arrivals, known scheduled jobs, minimum throughput and sufficiently confident forecasts. For 200 jobs/s with 25% headroom and 10% hysteresis, a reduction must leave at least 275 jobs/s. Eight 100 jobs/s devices can shrink to three if the other checks pass.
2. Add enough capacity to clear pending work in one `interval_s` before applying headroom. One waiting job can fit on the remaining devices. A job waiting at least two intervals blocks reductions and reverses previous drains. If no slots are free, a sustained backlog can also trigger a start. Physical stops always require an empty runnable queue.
3. Check `min_active`, `group_min`, fresh telemetry, free slots, CPU pressure, temperature, VRAM and workload compatibility. A resource's `group` supplies the group for devices reporting `default`. An explicit device group takes precedence. An automatic start to meet a group floor selects a resource in that group. Among eligible idle GPUs, the controller prefers releasing expensive capacity, then devices with high power per unit of capacity. Power ranking needs at least three samples.
4. Allow 300 s of observed activity age and 180 s of idle time by default. A busy GPU can drain individually when its utilization stays below 75% for `min_idle_s` and the survivors have spare capacity, free slots and enough VRAM. The agent stops admissions. Resumable handlers can checkpoint if preemption policy permits. Other jobs finish normally. A running CUDA kernel stays on its device. The controller waits for a fresh acknowledgement with zero workers, jobs and reserved memory.
5. Wait through a 60 s cooldown before further reductions. Rising demand, an SLO risk, lost telemetry or deteriorating p95 or throughput can reverse controller-owned drains. Manual drains remain under operator control.

Count only usable devices toward `min_active` and `group_min`. A device without a worker or handler, with neither a slot nor an active job, at 90 °C or above, at 95% GPU load or above, or at the configured CPU limit cannot protect a reduction. Temporary pressure can trigger rollback. High temperature alone does not request another cloud instance.

After a restart the controller rechecks remaining handlers, queues, tenants and model versions. It reserves a shared cold variant once, taking the highest declared weight size and working memory requirements. An outstanding start counts toward the capacity already requested for the group. The controller waits for registration before using that capacity for a drain. A new owner of the same GPU does not inherit the previous controller's authority to reverse a manual drain.

### Moving the last warm replica

Set `PREDICTIVE_WARMUP=true` on agents and register a model loader with a handler that enables `warmup=True`. A planned drain may first issue a targeted `warmup` on a surviving GPU. This requires a matching workload description, a known weight estimate, compatible tenant, queue, handler, model version, precision and hardware, and room for both weights and workspace. The command carries placement metadata only. Input data and arbitrary job tags stay out of it.

The source remains available until a fresh report from the destination shows the exact model variant resident in VRAM. A queued command or a CPU-offloaded copy cannot confirm the transfer. Failed warmups leave the last copy protected. A plan with no compatible destination keeps the device. Scaling all the way to zero is a separate case with no surviving replica and requires a subsequent cold start.

When several GPUs can host a replica, the controller matches each destination's measured load time to the workload profile. It ranks the estimated GPU cost of loading the replica first, then load time and free VRAM after placement. For example, a 500 ms load at $2/h costs about $0.000278. A 2 s load at $1/h costs about $0.000556. A known estimate ranks ahead of an unknown one. If prices are missing, the controller can still compare measured times.

The preview exposes `estimated_load_ms` and `estimated_load_usd` for a warmup. The dashboard shows a dash for missing measurements. The estimate covers GPU time during loading. It excludes storage, network fees and billing increments. When testing a placement against a p95 target, a cold model with no matching load measurement cannot count toward available capacity. A confirmed warm replica can.

## Configure existing cloud resources

Install only the needed extras in the persistent API process, for example `pip install '.[aws,gcp,kubernetes]'` or `uv sync --extra kubernetes` from source. Use standard SDK credentials with narrowly scoped permissions. Put no credentials in `CONSOLIDATION`. Run the controller with `gpu-util serve --api-only` outside the managed GPU pool. Keep Redis, artifact storage and any required services running independently. Only this deployment supports cloud changes and `min_active=0`. At zero, a new pending job or capacity shortfall can trigger startup of an allowed stopped resource. Static hosts must keep the agent process running for resume.

Set `CONSOLIDATION` to the following JSON on the controller, replacing example IDs, rates and capacities. Keep only the resources you control. The provider-side tag or label `gpu-utilizer` must exactly equal the resource's `name`. On GPU agents set `CONSOLIDATION='{"manage_cloud":true}'` to collect post-drain NVML samples, and match `SERVER_ID` to `server_id`. Agents need no cloud write credentials.

```json
{
  "enabled": true,
  "dry_run": true,
  "manage_cloud": true,
  "interval_s": 15,
  "min_active": 1,
  "max_operations": 1,
  "resources": [
    {
      "name": "east", "provider": "aws", "server_id": "ec2-east",
      "resource_id": "i-0123456789abcdef0", "region": "us-east-1",
      "gpu_count": 1, "allow_start": true, "reserved": true
    },
    {
      "name": "west", "provider": "gcp", "server_id": "gce-west",
      "resource_id": "inference-1", "project": "example-project", "zone": "us-west1-a",
      "gpu_count": 1, "dedicated": true, "allow_start": true, "allow_stop": true,
      "hourly_rate": 2.4, "capacity_rps": 100, "startup_s": 120, "min_billing_s": 60
    },
    {
      "name": "vision", "provider": "kubernetes", "server_id": "vision-0",
      "resource_id": "vision", "namespace": "gpu", "gpu_count": 1,
      "dedicated": true, "allow_start": true, "allow_stop": true
    }
  ]
}
```

- **AWS** uses [DescribeInstances](https://docs.aws.amazon.com/boto3/latest/reference/services/ec2/client/describe_instances.html), [StartInstances](https://docs.aws.amazon.com/boto3/latest/reference/services/ec2/client/start_instances.html) and [StopInstances](https://docs.aws.amazon.com/boto3/latest/reference/services/ec2/client/stop_instances.html). Only standard EBS-root instances are accepted. Stopping also requires `DescribeInstanceTypes` to rule out instance storage, which [can lose data on stop](https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/Stop_Start.html).
- **GCP** uses the zonal [InstancesClient](https://docs.cloud.google.com/python/docs/reference/compute/latest/google.cloud.compute_v1.services.instances.InstancesClient), rejects [Local SSD](https://docs.cloud.google.com/compute/docs/instances/stop-start-instance) and reuses the [request ID](https://docs.cloud.google.com/compute/docs/reference/rest/v1/instances/stop) when retrying.
- **Kubernetes** changes the scale of one existing, dedicated [StatefulSet](https://kubernetes.io/docs/concepts/workloads/controllers/statefulset/) between zero and one using [AppsV1Api](https://github.com/kubernetes-client/python/blob/master/kubernetes/docs/AppsV1Api.md). It checks the resource version and rejects PVC deletion on scale-down. Scaling a pod to zero frees its GPU reservation. Releasing a billed node depends on the cluster's [node autoscaler](https://kubernetes.io/docs/concepts/cluster-administration/node-autoscaling/). Avoid competing controllers for the same replica count.

## Kubernetes example

Create the `gpu` namespace, a `gpu-agent-env` Secret with `REDIS_URL`, `NAMESPACE` and `HANDLER_MODULES`, and an agent image containing the handlers. Replace the local image name below. Configure shared artifact storage separately if jobs use it. The cluster needs a [GPU device plugin](https://kubernetes.io/docs/tasks/manage-gpus/scheduling-gpus/). Attach the [scoped service account](https://kubernetes.io/docs/reference/access-authn-authz/rbac/) to the external API deployment via `spec.template.spec.serviceAccountName: gpu-controller`. The agent starts at zero replicas. An external controller can instead select a kubeconfig `context`.

```yaml
apiVersion: v1
kind: ServiceAccount
metadata: {name: gpu-controller, namespace: gpu}
---
apiVersion: rbac.authorization.k8s.io/v1
kind: Role
metadata: {name: control-vision, namespace: gpu}
rules:
  - apiGroups: ["apps"]
    resources: ["statefulsets"]
    resourceNames: ["vision"]
    verbs: ["get"]
  - apiGroups: ["apps"]
    resources: ["statefulsets/scale"]
    resourceNames: ["vision"]
    verbs: ["get", "update"]
---
apiVersion: rbac.authorization.k8s.io/v1
kind: RoleBinding
metadata: {name: control-vision, namespace: gpu}
subjects:
  - {kind: ServiceAccount, name: gpu-controller, namespace: gpu}
roleRef: {apiGroup: rbac.authorization.k8s.io, kind: Role, name: control-vision}
---
apiVersion: v1
kind: Service
metadata: {name: vision, namespace: gpu}
spec:
  clusterIP: None
  selector: {app: vision}
  ports: [{name: identity, port: 8080}]
---
apiVersion: apps/v1
kind: StatefulSet
metadata: {name: vision, namespace: gpu, labels: {gpu-utilizer: vision}}
spec:
  serviceName: vision
  replicas: 0
  selector: {matchLabels: {app: vision}}
  template:
    metadata: {labels: {app: vision}}
    spec:
      automountServiceAccountToken: false
      terminationGracePeriodSeconds: 120
      containers:
        - name: agent
          image: gpu-utilizer:dev
          command: ["gpu-util", "agent", "--agent-id", "vision-0", "--gpu-ids", "0"]
          envFrom: [{secretRef: {name: gpu-agent-env}}]
          env:
            - {name: SERVER_ID, value: vision-0}
            - {name: PLACEMENT_MODE, value: cluster}
            - {name: CONSOLIDATION, value: '{"manage_cloud":true}'}
          resources:
            limits: {nvidia.com/gpu: 1}
```

## Safety and recovery

Set `dedicated=true` only after verifying that stopping the entire target cannot interrupt other services. NVML cannot detect unrelated CPU services. Include **all** physical GPUs in `gpu_count`. A stop requires both start and stop permissions, fresh telemetry, explicit absence of external GPU processes, drained acknowledgements for every device and an additional idle period. Incomplete NVML reports, MIG partitions or mismatched device UUIDs veto shutdown. The controller rechecks pending jobs, inventory revisions, live leases and resume requests after provider discovery. A failed Redis commit prevents submission. An SDK call already sent cannot be recalled atomically with Redis.

A logical drain can finish even if NVML is unavailable. Before a physical stop, `min_idle_s` requires a continuous sequence of clean readings after the drain. A missing process list, external workload, invalid memory reading or GPU utilization of 10% or more resets that interval. A new agent lease invalidates the previous owner's drain even if the agent ID and GPU UUID stay the same.

Redis checks the controller and resource locks, operator intent, runnable queues, inventory revisions, GPU leases and conflicting commands in the same transaction that records the stop intent. This covers the GPUs that must remain available, including a manual drain queued on a surviving host. A failed check reports `UnsafeShutdown` and prevents the SDK write. EC2 and Compute Engine recheck the ownership marker before sending the change. Compute Engine also checks the instance ID to detect a replacement under the same name. Redis and cloud APIs cannot provide one atomic transaction across both systems.

Run one authoritative deployment per resource and keep Redis persistence available for restart recovery. On restart the controller rediscovers the actual state before retrying an unconfirmed operation. `max_operations` defaults to one. An unresolved operation keeps its slot across restarts and beyond the `startup_s` estimate. If the provider is unreachable, still transitioning or waiting for the agent to appear, inspect the provider and agent before expecting another start. `ConflictingTelemetry` means that the provider reports a stopped resource while agent inventory still lists its GPUs. The controller waits for the reports to agree before confirming the stop or reversing it.

`min_billing_s` delays a stop until the controller has observed the resource ready for the minimum period. A stopped resource or a failed provider probe resets this clock. Redis retains the start of the observed period across controller restarts. An instance started manually gets its own full period. Startup observations, attempts, provider errors, counters and the latest 100 audit events appear under `gpu-util providers status`. Attempts are limited by `max_attempts` with backoff after failures. Configured rates are estimates. No adapter creates or terminates VMs or deletes storage.

If an agent disappears, `missing_gpus` and up to 32 entries in `missing_devices` identify the gap. Redis preserves this state across controller restarts. Further reductions are blocked until the same device UUID reports on the same server again or the configured provider confirms a stop. A replacement agent can have a different name. Lease expiry alone never confirms a stop.

After `RetryLimit`, resolve the provider error and explicitly submit the same intent again with `--apply`. The controller rediscovers the actual resource state first. If the previous operation succeeded despite a lost reply, it needs no second call. Otherwise the new operator request gets a fresh operation ID and retry budget. Automatic retries share the current operation ID.

The tests cover controlled providers, SDK request objects, a botocore stub, Redis lease failures, targeted warmups, long telemetry gaps and recovery from zero. No paid cloud resource or live Kubernetes workload was changed for validation.
