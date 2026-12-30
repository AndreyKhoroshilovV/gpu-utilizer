# Tenant access and resource ownership

[Русский](tenancy.ru.md) · [Authentication](auth.md)

`TENANT_MODE=single_tenant` is the default. Clients share one namespace, existing scopes apply and jobs may carry caller-supplied user, team and project labels. The server reserves `tenant_id` for multi-tenant deployments.

## Configure a shared service

Use the same settings on every API replica. Configure [credentials](auth.md) separately, keep unauthenticated access disabled and supply `TENANT_BINDINGS` as a JSON object. Start with a dedicated Redis namespace and shared artifact directory for this deployment.

```dotenv
TENANT_MODE=multi_tenant
TENANT_BINDINGS={"static:client":{"tenant_id":"studio","user_id":"alice","team_id":"video","project_ids":["trailers"],"queues":["default"],"models":["encoder"],"handlers":["embed"]}}
BUDGETS=[{"scope":"tenant","id":"studio","max_concurrent_jobs":4,"policy":"hard_limit"}]
```

A client with the configured `API_KEY` and `jobs:submit` can submit `GPUTask(model="encoder", handler="embed")`. The server assigns the four owner fields. Install the trusted handler on the workers first. The budget applies to all jobs attributed to `studio`.

The SDK uses `GPUUtilizer(project_id="trailers")` as a default for both jobs and files. A task may select another permitted project. Its binary input follows that project. To fetch a file from a different project, use `await client.download(url, project_id="other")`. The CLI accepts `gpu-util submit --handler embed --model encoder --project-id trailers`.

`Job` and `JobGroup` keep the selected project for binary results. To reopen a job directly, use `client.job(job_id, project_id="other")`. With an ID alone, the authenticated SDK looks up the job's project before downloading a binary result. The server checks access to the job and the file separately.

| Binding key | Verified source |
| --- | --- |
| `static:client`, `static:admin` | Server's static API or administrator key |
| `key:<id>` | Issued client key ID from the admin key list. Never put its secret in this map |
| `oauth:<sub>` | Access token subject |
| `oidc:<sub>` | Dashboard login subject |
| `teleport:<sub>` | Teleport assertion subject |

Issue a client key, add its ID to the bindings, then reload all API replicas. Unbound client identities receive HTTP 403 or gRPC `PERMISSION_DENIED`. To link a person's dashboard and SDK access, give the two identities identical owner fields. Their credential scopes still apply independently.

## What the server checks

- Each grant requires `tenant_id` and `user_id`. Omit `team_id` for an unassigned team. An empty `project_ids` list permits jobs without a project only. One project is selected automatically. With several, set `task.project_id` explicitly. Conflicting owner fields are rejected before batch admission.
- `queues` defaults to `["default"]`. List the allowed `models` and `handlers` explicitly. The implicit handler name is the task type. The optional lists `service_classes`, `scheduling` and `webhook_urls` default to empty. Callback destinations must also appear in `WEBHOOK_URLS`. Delivery rechecks the owner and destination.
- The four owner fields delimit job access, results, history, events, cancellation, recurring schedules, pipeline dependencies, groups and idempotency. Recent jobs and group operations cover all permitted projects. A result page containing an inaccessible job is rejected in full. Private and missing jobs both return HTTP 404 or gRPC `NOT_FOUND`.
- Artifact addresses use `artifact://<sha256>`. Uploads and downloads resolve inside an owner-specific directory. Select a project with `x-gpu-project-id` in HTTP headers or gRPC metadata. The first permitted project is the default for files. Set the same project on the job. Direct `input_url` and `output_url` and nested file references in input data, tags and checkpoints must resolve in that directory.
- `gpu:admin` is a cluster-wide role. Reserve it for operators. It grants global diagnostics, metrics, usage reports, infrastructure control, key management and the dead-letter queue. Unbound administrators can inspect, cancel and retry jobs across owners. Submitting, accessing groups and handling files require a binding even for administrators.
- Credentials and permissions are checked when the request starts. Existing streams and scheduled jobs can outlive a key. Cancel schedules explicitly if needed.

## File retention

Artifact references can be dictionary keys as well as values, for example when a manifest maps each input URL to its options. With TTL enabled, admission in either mode refreshes existing files before submitting the job to Redis. This gives the submission one TTL interval to become visible to cleanup. Set the TTL above the longest expected submission delay. Redis and the shared filesystem have separate clocks and transactions.

Writers publish a complete file and check the digest before reusing a copy. Cleanup rechecks the modification time under the same lock used for publication and renewal. The shared filesystem must support atomic replacement and locks across replicas. Linux uses a directory lock and Windows uses a temporary lock file in the same directory.

With `ARTIFACT_TTL` greater than zero, cleanup checks the same references as admission, including files nested in lists and objects. It also checks recurring templates, the latest saved checkpoint, stored results and data waiting for delivery to dependent jobs. A pending retry or a replayable dead-letter job keeps its input files. Once no live record references an expired file, the next cleanup can remove it. A reference in another tenant, project, team or user directory does not extend the lifetime of an identical copy.

## Limit custom scheduling requests

The following optional fields belong inside one binding in `TENANT_BINDINGS`. Omitting them keeps the normal task validation rules.

```json
{
  "priorities": [1, 2],
  "preemption_policies": ["cooperative"],
  "slo_limits": {
    "target_p95_ms": {"min": 10},
    "minimum_throughput": {"max": 80},
    "maximum_error_rate": {"min": 0.01, "max": 0.05}
  }
}
```

In this example, clients can request interactive or batch priority. They can omit the preemption policy or request cooperative preemption. They cannot request a P95 below 10 ms or a minimum throughput above 80 jobs/s. Bounds are inclusive and apply before any job in a submission page enters the queue.

When `slo_limits` is present, only the listed numeric fields can be supplied. An empty object disables all client-specified numeric targets. Other supported keys are `target_p50_ms`, `target_p99_ms`, `max_queue_ms` and `maximum_cost_per_job`. Configure server objectives and resource budgets separately.

## Trust boundary

The default handler batch policy isolates users. Trusted handlers can opt into `batch_isolation="project"`, `"team"` or `"shared"`. Even shared batches stay within one tenant. Every input and binary output uses its own artifact partition. Keep shared handlers independent across items and avoid including private input in batch errors. Performance predictors may reuse compatible numerical profiles across users.

If a shared invocation fails across owners, the service returns a generic error to each job. Workers suppress raw child tracebacks for multi-tenant jobs. Protect Redis, the artifact directory, agent connections and host logs separately. The API enforces access to service resources. Handlers run trusted Python with the worker's OS and GPU permissions. Run untrusted code on separately isolated infrastructure.
