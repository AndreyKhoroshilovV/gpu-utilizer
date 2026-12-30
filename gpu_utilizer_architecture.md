# GPU Utilizer architecture

[Русский](gpu_utilizer_architecture.ru.md) · [Quick start](README.md#quick-start) · [Configuration](docs/operations.md) · [What remains untested](README.md#what-remains-untested)

The [Redis-backed server](#server-architecture) is the main deployment mode. [Docker Compose](README.md#quick-start) starts the queue, API and GPU agent together. A single-process queue is also available for experiments.

## Where does a job run?

The [`@gpu` decorator](gpu_utilizer/easy.py) registers a function at import time. A direct call runs that function immediately. For `.delay()` and `.map()`, the client chooses a route **before** submitting any inputs.

```mermaid
flowchart TD
    F["@gpu · delay / map"] --> D{"Server selected?"}
    D -->|No| Q["In-process queue"]
    Q --> T["Device selection and adaptive batching"]
    T --> L["Worker threads and shared model cache per device"]
    L --> J["LocalJob · Python value or exception"]
    D -->|Yes| A["SDK · gRPC or HTTP"]
    A --> R["Authenticated API and Redis"]
    R --> W["Agent and isolated worker process"]
    W --> H["Job · result by ID"]
```

[Local execution](docs/local.md) keeps the inputs, results and model references in the caller's process. The [scheduler](gpu_utilizer/local.py) groups compatible inputs and selects a visible device. The [tuner](gpu_utilizer/local_tuning.py) uses throughput observations and memory estimates to adjust batch sizes and concurrency. The [adapters](docs/adapters.md) prepare batches for each inference library. A worker thread cannot forcibly interrupt a running Python function. Process exit loses queued work.

An explicit client, `gpu.connect()` or `GPU_UTIL_URL` selects server execution. A remote failure reaches the caller without a second execution locally. The [temporary launcher](gpu_utilizer/launcher.py) uses this same route with a short-lived key, a private Redis instance and one worker. For recovery across restarts, deploy a persistent server.

## Server architecture

The application submits a job and gets an ID. While the application handles other requests, an agent finds a GPU and decides which jobs can run together. The worker keeps the model loaded between calls. Each job gets its own result.

<picture>
  <source media="(max-width: 600px)" srcset="docs/figures/architecture.en.mobile.svg">
  <img src="docs/architecture.svg" alt="The client submits a job through the API to Redis. An agent claims the job and runs a worker on a GPU. The result returns through Redis and the API. The server and workers share access to files.">
</picture>

| Concepts and interfaces | System internals | Operation and design choices |
| --- | --- | --- |
| [How a job travels through the system](#how-a-job-travels-through-the-system) | [The Redis queue and the life of a job](#the-redis-queue-and-the-life-of-a-job) | [Monitoring and recovery](#monitoring-and-recovery) |
| [Extended system diagram](#extended-system-diagram) | [How an agent selects work](#how-an-agent-selects-work) | [Performance in practice](#performance-in-practice) |
| [API contract and data transfer](#api-contract-and-data-transfer) | [Inside a GPU worker](#inside-a-gpu-worker) | [How GPU Utilizer compares with other tools](#how-gpu-utilizer-compares-with-other-tools) |
| [Access, isolation and limits](#access-isolation-and-limits) | [Deployment and device ownership](#deployment-and-device-ownership) | [Extending the system and testing changes](#extending-the-system-and-testing-changes) |

## How a job travels through the system

1. **Submission.** The [Python client](gpu_utilizer/api/client.py) and CLI use [gRPC](gpu_utilizer/api/v1/jobs.proto) by default. The dashboard uses [HTTP](gpu_utilizer/api/server.py). The API checks permissions and accepts a handler name, parameters and input data. The handler code must already be installed on the GPU host.
2. **Queueing.** The [queue manager](gpu_utilizer/core/queue_manager.py) writes the job to Redis. Ready jobs enter a list for their priority level. Dependent jobs wait for their predecessors to succeed. Scheduled jobs wait for their start time. Uploaded files live in a [shared store](gpu_utilizer/artifacts.py). The queue holds `artifact://` references.
3. **Placement.** The [agent scheduler](gpu_utilizer/core/scheduler.py) selects and reserves a worker. It then asks Redis for a time-limited claim on each job. Each claim has a lease and a unique attempt token. If another agent has already claimed some of the jobs, the batch can shrink.
4. **Execution.** The [worker pool](gpu_utilizer/workers/worker_pool.py) sends jobs to a child process. Its [runtime](gpu_utilizer/workers/runtime.py) prepares inputs, calls the handler and matches each output to its job.
5. **Results.** The agent commits results to Redis using the attempt tokens. The client can wait for a response or retrieve it later by ID. When collecting a group's results, the Python client restores the input order.

### A single call in practice

In the [signal spectrum example](examples/spectrum.py), the client calls `peak_bin.map(frames)` with 16 frames of 1,024 samples each. Every frame gets a job ID. The handler allows up to 16 jobs per batch and up to 10 ms to collect them. The scheduler may dispatch a smaller batch if a deadline approaches or the GPU has limited free memory. The worker splits a batch into chunks of four frames and can process them on two CUDA streams. [Run the example](docs/gpu-execution.md).

## Extended system diagram

This diagram shows a split deployment. The API server and the agent can run on one machine. They communicate through Redis and a file directory. Adding a second agent gives the queue another source of capacity.

```mermaid
flowchart TB
    Client["Application or CLI"] --> Remote["gRPC · 50051"]
    Web["Operator dashboard"] --> Rest["HTTP · 8000"]
    subgraph API["API server"]
        Remote --> Access["Permission checks"]
        Rest --> Access
        Access --> Jobs["Jobs and results"]
        Access --> Files["Upload and download"]
    end
    Jobs <--> DB[("Redis")]
    Files <--> Disk[("Shared files")]
    subgraph Host["Agent on a GPU host"]
        Registry["Device leases"] --> Plan["Scheduler"]
        Plan --> Pool["Worker pool"]
        Pool --> W1["Process 1 · model cache"]
        Pool --> W2["Process 2 · model cache"]
        W1 --> G["GPU 0"]
        W2 --> G
    end
    DB <--> Registry
    DB <--> Plan
    Disk <-.-> W1
    Disk <-.-> W2
    style API fill:#749de612,stroke:#6585b2
    style Host fill:#34ac8912,stroke:#388975
    classDef blue fill:#e2edff,stroke:#628ed0,color:#163e73
    classDef green fill:#d7f4e9,stroke:#47a187,color:#104f41
    classDef violet fill:#eee6ff,stroke:#9985d4,color:#48307b
    classDef amber fill:#fff0d6,stroke:#d69b38,color:#713b08
    class Client,Web,Remote,Rest,Jobs,Files blue
    class W1,W2,G green
    class DB,Disk violet
    class Registry,Plan,Pool,Access amber
```

### Where state lives

| Owner | State | After a restart |
| --- | --- | --- |
| Application | The relationship between an application operation and a `job_id` | It can query a saved ID while the result is available |
| API | HTTP and gRPC connections, client subscriptions | Clients reconnect and read the current state again |
| Redis | Jobs, attempts, schedules, counters, results and persisted profiles | Durability depends on Redis configuration and backups |
| `ARTIFACT_ROOT` directory | Binary inputs and outputs | References still work if the corresponding files survive |
| Agent | Device snapshots, placement decisions, local reservations | It reacquires devices, creates workers and restores available profiles |
| Child process | CUDA context, weights, graphs and buffers | The next computation needs a fresh warm-up |

### Two kinds of leases

A **device lease** lets an agent dispatch work to a particular GPU. The [agent registry](gpu_utilizer/core/agent_registry.py) checks it. A **job lease** authorizes completion of one attempt. The [queue manager](gpu_utilizer/core/queue_manager.py) checks it. Several attempts can run on one GPU with independent tokens while one agent owns all the worker processes.

If only the API restarts, a standalone agent can continue to work through Redis. Stopping a process with an embedded agent also stops its local workers. This distinction matters when choosing a deployment.

## API contract and data transfer

The [gRPC service](gpu_utilizer/api/rpc_server.py) and [HTTP server](gpu_utilizer/api/server.py) use the same queue. A client can submit a job over one protocol and inspect it over the other. It needs permission for both operations and access to the same namespace.

### Local API documentation

After starting the HTTP server, sign in to the [dashboard](http://127.0.0.1:8000/) with `jobs:read` and open these pages in the same browser. The links use the default address `http://127.0.0.1:8000`.

| Goal | Where to go |
| --- | --- |
| Send an HTTP API request | [Swagger UI](http://127.0.0.1:8000/docs) · enter a key using **Authorize** |
| Browse operations and data models | [ReDoc](http://127.0.0.1:8000/redoc) |
| Import the schema into a client or code generator | [OpenAPI JSON](http://127.0.0.1:8000/openapi.json) |
| Read the gRPC contract without a running server | [jobs.proto](gpu_utilizer/api/v1/jobs.proto) |
| Check availability and workload | [Health](http://127.0.0.1:8000/health) · [Status](http://127.0.0.1:8000/status) · [Agents](http://127.0.0.1:8000/agents) · [Metrics](http://127.0.0.1:8000/metrics) |

The `/health` endpoint is public. Metrics are available with `ENABLE_METRICS=true`. The `--grpc-only` mode does not start the HTTP server.

### Requests, jobs and attempts

| Field | What it identifies | When to use it |
| --- | --- | --- |
| `handler` | A registered function | Select code already installed on the worker |
| `model`, `version` | A model and weight version | Choose the loader and cache entry |
| `task_id` | The `GPUTask` specification | Correlate a call with task diagnostics |
| `job_id` | A queue record | Fetch a result, inspect history or cancel a job |
| `group_id` | A related set of records | Find jobs from one `map` call or cancel a group |
| `idempotency_key` | A repeated submission of one operation | Recover the original ID after losing the submission response |
| Attempt token | The agent's right to commit one execution | Reject a late result after a lost lease |

### The same operations over two protocols

| Operation | gRPC · `gpu_utilizer.v1.Jobs` | HTTP |
| --- | --- | --- |
| Check API availability | `Health` | `GET /health` |
| Submit a job | `Submit` | `POST /jobs` |
| Submit multiple jobs | `SubmitBatch` | `POST /jobs/batch` |
| Follow progress | `WatchJob` | `GET /jobs/{job_id}/events` |
| Read ready results | `GetResults` | `POST /results` |
| Wait for results | `WatchResults` | `POST /results?wait=30` |
| Read attempt history | `History` | `GET /jobs/{job_id}/history` |
| Cancel a job | `Cancel` | `DELETE /jobs/{job_id}` |
| Transfer a file | `Upload`, `Download` | `POST /artifacts`, `GET /artifacts/{digest}` |

The [Protobuf schema](gpu_utilizer/api/v1/jobs.proto) uses typed task fields and carries arbitrary values as UTF-8 in `*_json` fields. The [wire converter](gpu_utilizer/api/wire.py) distinguishes missing fields from explicit zeros. For example, `priority=0` selects the highest priority and `max_retries=0` disables retries.

`SubmitBatch` accepts up to 256 jobs per call. If the queue fills on the sixth submission, the response can contain five accepted IDs and an error. Save those IDs and retry the remaining submissions. The size of a network request does not determine the GPU batch size.

`WatchResults` streams results as they finish, once per distinct ID. HTTP with `wait` returns a list when the wait ends. The Python client restores the requested order and repeated IDs.

### How a large file travels

When given `bytes` or `bytearray`, the [Python client](gpu_utilizer/api/client.py) uploads the content separately first. The job carries an `input_url`. The worker can return a `result_url` in the same way.

```mermaid
sequenceDiagram
    participant C as Client
    participant A as API
    participant F as Shared files
    participant Q as Redis
    participant W as Agent and worker
    C->>A: Upload bytes
    A->>F: Publish file
    A-->>C: Input reference
    C->>A: Submit by reference
    A->>Q: Store the job
    A-->>C: Job ID
    W->>Q: Claim job and lease
    W->>F: Read input
    W->>F: Save output
    W->>Q: Commit reference
    C->>A: Get by ID
    A->>Q: Read reference
    A-->>C: Output reference
    C->>A: Download file
    A->>F: Read output
    A-->>C: Result bytes
```

The [artifact store](gpu_utilizer/artifacts.py) names files by the SHA-256 digest of their content. The server writes the stream to a temporary file and publishes it once the upload finishes. The gRPC message limit is 16 MiB. File streams use 256 KiB chunks. The separate `MAX_ARTIFACT_MB` limit defaults to 512 MiB.

With `ARTIFACT_TTL=0` the operator handles cleanup. With a positive value the service checks file age and references from live records. A reference nested in arbitrary JSON does not protect a file from cleanup.

### Check the full path on CPU

For a local test, use a dedicated Redis database and configure [API access](docs/auth.md). Start the server from the project root with the [example handlers](examples/jobs.py). A single process is sufficient for this experiment.

```powershell
$env:HANDLER_MODULES = '["examples.jobs"]'
$env:MAX_WORKERS = "1"
$env:MIN_WORKERS = "1"
uv run gpu-util serve
```

In a second terminal, set `API_KEY` to a client key with `jobs:submit`, `jobs:read` and `artifacts:write`. Run this example in the same Python environment.

```python
from examples.jobs import reverse, square

jobs = square.map([2, 3, 5, 7])
assert jobs.get(timeout=30) == [4, 9, 25, 49]

job = reverse.delay(b"gpu")
assert job.get(timeout=30) == b"upg"
print(job.job_id, job.result().result_url)
```

The first check exercises the queue and group result collection. The second also checks that the API and worker can share files. Calling `job.get()` downloads the content. Calling `job.result()` preserves the reference and diagnostics.

## Access, isolation and limits

### Where permissions are checked

The API establishes the caller's identity and checks the requested operation. The `@requires` decorator declares the permission on an HTTP route. The gRPC service reads a key or token from `authorization` metadata. See the [permission model](gpu_utilizer/api/permissions.py) and [authentication guide](docs/auth.md).

| Client | Credential | Server checks |
| --- | --- | --- |
| Application or CLI | Key or OAuth 2.0 access token | Validity of the credential and permission for the operation |
| Dashboard | Sign-in using a key or OpenID Connect | Session from an `HttpOnly` cookie and the `X-GPU-CSRF` header for changes |
| Application behind Teleport | Signed assertion from the proxy | Signature, issuer, audience and assigned permissions |
| Internal agent | Direct access to Redis and the file directory | Agents operate outside the user API permission checks |

A submission-only service needs `jobs:submit`. Reading results requires `jobs:read`, uploading files requires `artifacts:write` and cancellation requires `jobs:cancel`. An administrator with `gpu:admin` manages keys, queues and devices. Issued client keys cannot receive administrator privileges.

**Access spans a namespace.** Read permission covers results belonging to other users in that namespace. The fields `user_id`, `team_id` and `project_id` contribute to accounting and grouping. They do not authenticate the owner. A separate process helps contain a handler crash, but the handler runs with the privileges of that process.

### What happens under load

| Setting | When checked | Effect |
| --- | --- | --- |
| `MAX_QUEUE_SIZE`, `MAX_SCHEDULED_SIZE` | Admission to the corresponding priority queue | Ready and scheduled submissions have separate limits. When full, a single `POST /jobs` can return HTTP 429. |
| `USER_LIMIT`, `TEAM_LIMIT`, `PROJECT_LIMIT` | Claiming a job | At the limit for a supplied identifier, the job waits for a slot. |
| `HANDLER_LIMITS`, `max_inflight_jobs`, `concurrency_limit` | Individual running jobs per handler | The tightest applicable cap wins. |
| `max_concurrent_batches`, integer `concurrency` | Simultaneous dispatches per handler | A batch occupies one slot until the last running member leaves. |
| `MAX_WORKERS` | Starting a local process | Caps all worker processes across the agent's devices. |
| `MAX_RESULT_BYTES` | Serializing a result | Limits the size of the result record. Large binary outputs can use files. |

For example, with `TEAM_LIMIT=4` and `HANDLER_LIMITS={"vision.classify":2}`, one team could run two classification jobs and two jobs for other handlers if resources permit. The handler limit also applies to other teams. If two calls have already claimed that capacity, a third must wait.

[Server settings](gpu_utilizer/config/settings.py) come from environment variables and `.env`. The `ALLOW_UNAUTHENTICATED=true` mode is intended for isolated development. See the separate configuration guides for [Keycloak](docs/auth.md#keycloak) and [Teleport](docs/auth.md#teleport-application-access).

## The Redis queue and the life of a job

A [task](gpu_utilizer/models/task.py) describes what to run. The queue assigns each accepted job a `job_id`.
Automatic retries keep that ID. Each claim gets a fresh `attempt` token so a late worker cannot overwrite another attempt's result.

### What Redis stores

[QueueManager](gpu_utilizer/core/queue_manager.py) runs [Lua scripts](gpu_utilizer/core/queue_scripts.py) on one Redis primary. Each script updates related keys atomically and uses Redis server time to compare timestamps.
The table omits the [configured namespace](gpu_utilizer/config/settings.py), which defaults to `gpu_utilizer:v2`.

| Key | Redis type | Contents |
| --- | --- | --- |
| `job:<id>` | Hash | Task JSON, encoded input, state, timestamps, limits, worker, attempt token, progress and errors |
| `p0` … `p4` | Lists | Ready job IDs. An agent can read task descriptions before it claims the inputs. |
| `delay`, `periodic` | Sorted sets | Time of the next eligible run for a delayed job, retry or recurring schedule |
| `running`, `processing` | Hash, sorted set | Active attempts by job ID and their lease expiration times |
| `usage`, `stats:<p>` | Hashes | Concurrent use by handler and owner, plus counters and timing totals by priority |
| `batches:<handler>` | Hash | Number of active job leases for each dispatch ID. Redis removes the field on the final release. |
| `result:<id>` | String | Encoded successful result, which may contain a reference to a [shared artifact](gpu_utilizer/artifacts.py) |
| `job:<id>:history`, `recent` | List, sorted set | Last 128 transitions per job and up to 10,000 recently updated job IDs |
| `dead` | List | Failed job IDs retained for manual replay |

For ordinary completed jobs the record, history and result expire after `RESULT_TTL`, one day by default. For failed or cancelled jobs the API builds the terminal result from the job record.

### State transitions

```mermaid
flowchart TD
    S["Submit"] -->|Unresolved parents| W["waiting"]
    S -->|Future start| D["scheduled"]
    S -->|Ready now| Q["queued"]
    W -->|Success, start in future| D
    W -->|Success, start due| Q
    W -->|Parent failed or cancelled| F["failed"]
    D -->|Start due, space available| Q
    Q -->|Claim| R["running"]
    R -->|Commit result| C["completed"]
    R -->|Retry allowed| T["retrying"]
    T -->|Delay elapsed or zero| Q
    R -->|Yield or release| Q
    R -->|No retry| F
    classDef blue fill:#e2edff,stroke:#628ed0,color:#163e73
    classDef green fill:#d7f4e9,stroke:#47a187,color:#104f41
    classDef violet fill:#eee6ff,stroke:#9985d4,color:#48307b
    classDef amber fill:#fff0d6,stroke:#d69b38,color:#713b08
    classDef rose fill:#ffe3e5,stroke:#d67580,color:#852b39
    class S,Q blue
    class C green
    class R violet
    class T,W,D amber
    class F rose
```

Any nonterminal job can also become `cancelled`. The first terminal transition wins.
A cooperative yield saves `resume_state` and progress in the task, records `yielded` in history and immediately returns the job to `queued`.
Releasing an unstarted claim puts the job back at the front. Neither operation consumes a retry.

### Submission and idempotency

When a client loses a submission response, it can send the same request again with the same `idempotency_key`. The lookup includes `team_id`, `project_id`, `user_id` and `queue`.
Redis compares a fingerprint of the task and input, excluding `task_id` and `created_at`. An identical request returns the existing ID. A changed input or option raises a conflict.
For a one-off job the key stays valid while the job is active and then expires after `RESULT_TTL`.

The [SDK](gpu_utilizer/api/client.py) submits up to 256 jobs per page. If Redis rejects an item, earlier items remain accepted and the page stops there.
`SubmissionError.accepted` lists the IDs the client received. A lost response can leave the client unaware of a successful write.
With `map(..., idempotency_key=...)` the SDK derives a stable group ID and one key per input position. Keep the same input order on retry.

### Groups and dependencies

A `group_id` lets the client inspect or cancel related jobs. Redis keeps a sorted set of members and a count of unfinished jobs.
When the count reaches zero the group index gets a TTL. Each job has its own retention period.
`depends_on` requires all distinct parent IDs to exist and all parents to succeed. An unknown parent prevents submission. A failed or cancelled parent causes `DEPENDENCY_FAILED` in the dependent job.

Each unfinished parent tracks a `:children` set. The child counts its outstanding parents in `pending_parents`. When a parent finishes, the same Lua script adds its status and ID to `resolved`.
A later `PEEK` processes up to 128 dependency steps. If an agent stops midway, Redis retains the remaining work.

`input_from` selects one parent in `depends_on` whose output becomes the child's input. It cannot be combined with `input_url` or `repeat_every`.
For existing children Redis keeps a temporary `:forward` copy of the successful result until it has processed the parent's children.
This also preserves an `artifact://` reference. A child submitted after its parent finishes needs the parent result to still exist.
The SDK's `>>` operator sets both fields for each successive stage.

With the API and an agent running, this example uses the built-in [echo handler](gpu_utilizer/handlers/builtin.py). The second job receives the first job's complete output, including its ID.

```python
from uuid import uuid4

from gpu_utilizer import GPUTask, GPUUtilizer

group = uuid4().hex
source = GPUTask(model="demo", handler="echo", group_id=group, idempotency_key=group)
with GPUUtilizer() as client:
    first = client.submit_sync(source, {"item": 7})
    duplicate = client.submit_sync(source, {"item": 7})
    assert duplicate == first
    follow_up = GPUTask(
        model="demo", handler="echo", group_id=group,
        depends_on=[first], input_from=first,
    )
    second = client.submit_sync(follow_up)
    output = client.wait_for_result_sync(second, timeout=30).result_data
    assert output["echo"]["job_id"] == first
    print(output["echo"]["echo"])  # {"item": 7}
```

### Delayed jobs and recurring schedules

`scheduled_at` sets the earliest start. The SDK's `perform_in()` converts a delay in seconds into a UTC timestamp.
The service defaults to 10,000 active jobs and 10,000 future jobs per priority, configured separately with `MAX_QUEUE_SIZE` and `MAX_SCHEDULED_SIZE`.
When the active limit is full, a due job in `delay` stays there for another 100 ms before the next check.

`repeat_every` stores the task, input and interval in `schedule:<id>`. The first job ID doubles as the schedule ID. When an interval is due, Redis checks it again, creates a new job and advances the next run in one script.
Missed intervals coalesce into one run. The next interval starts when that run is submitted, so slow runs can overlap.
Later runs get fresh IDs and omit the original dependencies, deadline and idempotency key. `cancel_schedule()` stops future runs. Use `cancel_job()` separately for any run already submitted.

### Leases, retries and recovery

`CLAIM` checks the job state and concurrency limits, removes the ready ID, increments usage and records a lease.
By default the lease lasts 30 seconds (`LEASE_TTL`) and the queue renews it every 10 seconds. Progress updates and result commits require a matching token and an unexpired lease.
A successful commit writes the result, releases usage and records the terminal state in one script.

```mermaid
sequenceDiagram
    participant A as Agent A
    participant Q as Redis
    participant B as Agent B
    A->>Q: Claim job, token A
    Q-->>A: Task and input
    A->>Q: Send result with token A
    Q--xA: No confirmation received
    Note over A,Q: A stops renewing the lease
    alt Redis committed the result
        B->>Q: Check expired leases
        Q-->>B: Job already complete, no lease
    else No commit and a retry remains
        B->>Q: Recover expired lease
        Q-->>B: Job returned to queue
        B->>Q: Claim same job, token B
        A->>Q: Late result with token A
        Q-->>A: Rejected
    end
```

The recovery loop rechecks expiry inside the transition script. A lost lease counts as `WORKER_LOST`. If retries remain, the job goes straight to the front of the queue. Otherwise it fails.
For ordinary retryable errors, `retry_strategy` supports immediate, fixed, linear and exponential delays.
With service defaults, `max_retries=3` gives delays of 1, 2 and 4 seconds after the initial attempt. A delay releases the worker.

The dead-letter queue (DLQ) retains inputs for up to `DEAD_LETTER_QUEUE_SIZE` failed jobs, 1,000 by default.
A skipped stage that never received its required input cannot be replayed and stays out of the DLQ.
`retry_dead()` consumes one DLQ entry and creates an independent job, linked by `replay_of` and `replayed_as`. A replay starts without the original dependencies, deadline, schedule or idempotency key.

Cancellation releases the claim and blocks a later result. `cancel_group()` cancels outstanding members individually and returns the count.
External writes can survive cancellation or a lost lease. To prevent duplicates, use a unique order key in the destination database, for example.
Recovery depends on Redis retaining the queue data across restarts.

### Notifications and results

The `wake` Pub/Sub channel signals work, progress and completion. Waiters read the actual state from Redis.
`watch_job()` can combine several progress updates. `watch_results()` registers listeners before its first read, then rechecks outstanding IDs every 500 ms to recover missed notifications.

For a configured `callback_url` the terminal transition also adds the job ID to `webhooks`. The [delivery loop](gpu_utilizer/api/operations.py) posts job metadata to an exact match in `WEBHOOK_URLS`.
It sends the job ID as `Idempotency-Key` and signs the body with HMAC-SHA256 when `WEBHOOK_SECRET` is set.
After six failed delivery attempts it drops the notification. Receivers should handle duplicates and fetch the result by ID.

[Queue tests](tests/test_queue_features.py) cover competing claims and recovery. [Workflow tests](tests/test_workflows.py) cover result forwarding, cancellation and progress.

## How an agent selects work

Each agent has its own [scheduler](gpu_utilizer/core/scheduler.py). It reads queue metadata, checks the local pool, ranks compatible offers when peers are available and reserves a local process before claiming jobs in Redis.
Two agents can therefore consider the same jobs while one prepares a plan.

```mermaid
flowchart TD
    A["Queue event or timer"] --> B["Ready jobs by priority"]
    B --> C["Agent queues and compatible inputs"]
    C --> D{"Worker available?"}
    D -->|No| E["Check the next candidates"]
    E --> C
    D -->|Yes| F{"Wait for more?"}
    F -->|Yes| A
    F -->|No| G["Reserve a process"]
    G --> H["Claim jobs individually"]
    classDef blue fill:#e2edff,stroke:#628ed0,color:#163e73
    classDef green fill:#d7f4e9,stroke:#47a187,color:#104f41
    classDef amber fill:#fff0d6,stroke:#d69b38,color:#713b08
    classDef violet fill:#eee6ff,stroke:#9985d4,color:#48307b
    class A,B,C blue
    class G,H green
    class D,F amber
    class E violet
```

### Queue traversal

The agent must be running and retain ownership of its devices to dispatch new work. Dispatch stops when ownership is lost or expires.
`peek_and_count` returns the ready queue depth and the first pages by priority. The page size follows the largest batch size among registered handlers, with a floor of 64 and a ceiling of 1,024.
A snapshot lasts up to 50 ms. A queue event, a scheduled job becoming due or an exhausted page triggers an earlier refresh.

[Priorities](gpu_utilizer/models/task.py) range from `0 REALTIME` and `1 INTERACTIVE` through `2 BATCH`, `3 BACKGROUND` and `4 BEST_EFFORT`. `SCHEDULING_POLICY` controls traversal order.

| Policy | How the scheduler picks the next job |
| --- | --- |
| `priority`, the default | Visit classes from 0 to 4 in arrival order within each class. If the first job cannot run now, check later candidates. |
| `fair_share` | Rotate through classes with weights 8, 4, 2, 1, 1. A successful dispatch consumes one turn regardless of batch size. Shares of jobs and GPU time can differ from these weights. |
| `sjf` | Within each priority on the current page, prefer feasible batches with the shortest predicted duration. Fall back to the worker's measurement. Unknown durations come last. |

`QUEUES` restricts the named queues an agent serves. When a higher priority fills an entire page, the agent looks deeper in that class for runnable jobs, bounded by the initial depth. A successful claim shifts offsets, so the agent reloads the head before moving to a lower class.
When it runs out of options, the loop waits for an event or timer. The `metrics.scheduling` entry for each agent reports reasons for waiting and up to 32 examples per pass.

With `PREDICTIVE_WARMUP=true` and at least two idle workers, the agent can preload a frequent model from later requests when the handler permits warm-up. It avoids the process selected for the first job and does not evict other models.

### Which inputs can run together

A client group collects results. The scheduler independently forms a batch for a single handler invocation. For example, one group of 16 jobs may run as two batches of eight, while requests from different groups may share a batch.
`batch_size` describes the contents of one request. `max_batch_size` limits how many requests share a call.

The [compatibility key](gpu_utilizer/core/admission.py) compares several sets of fields.

| What must match | Fields |
| --- | --- |
| Execution | Handler name, model, version, framework and task type |
| Input format | `batch_key`, `batch_size`, `data_format` and the `shape`, `dtype` and `precision` tags |
| Routing and ownership | Queue, priority and the owner IDs required by the worker policy |
| Execution constraints | Timeout, batch and concurrency limits, memory estimates, caching mode, CUDA and GPU compute capability requirements |

The [registered handler](docs/gpu-execution.md#sharing-a-batch) controls `batch_isolation`. The default `"user"` requires matching team, project and user. `"project"` permits different users on the same team and project. `"team"` requires a matching nonempty team to share across projects. `"shared"` allows all owners. If workers for this handler on the agent disagree, the scheduler falls back to `"user"`. The selected worker checks its registration again after dispatch, including on child restart. Redis checks quotas and accounts for each original owner separately. Result routing uses the job ID.

With one CPU worker and Redis Lua emulation, the [scheduler test](tests/test_scheduler.py) submits 16 compatible jobs. The [predictor test](tests/test_prediction.py) separately cycles through owners at a fixed workload and batch width, requesting a prediction before each of 1,200 observations.

| Users | Batches by default | Batches with sharing | Time estimates keyed by owner | Time estimates keyed by computation |
|---:|---:|---:|---:|---:|
| 1 | 1 | 1 | 1,196 | 1,196 |
| 4 | 4 | 1 | — | — |
| 16 | 16 | 1 | 1,136 | 1,196 |
| 256 | — | — | 176 | 1,196 |
| 257 | — | — | 0 | 1,196 |
| 300 | — | — | 0 | 1,196 |

Four observations train the first estimate. With more than 256 owners, cycling through owner-specific profiles evicted each one before its next observation. Sharing measurements solves that case even for isolated batches. More than 256 distinct computations can still exhaust the cache. Dashes mark cases outside each test.

Compatible requests retain arrival order. Resumable jobs, jobs with saved state and requests with `allow_batching=False` run individually.
The batch size respects the request and handler size caps, remaining job quotas and any temporary cap after an out-of-memory error. A separate batch limit controls how many dispatches can run concurrently. All members of one dispatch share a Redis batch ID and keep their own attempt tokens and deadlines.

The scheduler checks whether at least one more request could fit. If it cannot, there is no benefit in waiting. Otherwise the initial collection window is the smaller `max_batch_wait_ms` of the request and handler. Adaptive scheduling may shorten it.
The `time.perf_counter()` timer runs from the earliest wait in the group. Canceling the head leaves the other members' timer intact.
If the remaining wait plus predicted execution time would reach the earliest deadline, the scheduler dispatches immediately. When duration is unknown, the check uses only the remaining wait.

### Device and memory admission

A candidate needs an idle worker with the requested handler on a GPU outside maintenance mode. With valid telemetry, a temperature of 90 °C or above blocks dispatch. Explicit CUDA and GPU compute capability requirements use numeric version components.
`STRICT_TELEMETRY=true` or MIG operation requires reliable readings for both the device and the selected worker.

The scheduler computes a separate budget in MiB for each GPU.

```text
available = measured free memory − VRAM_RESERVE_MB − local reservations
need(n) = missing weights + max(n × per-input floor, worker peak, predicted peak, auto estimate)
reservation(n) = max(need(1), …, need(n))
```

Local reservations include active batches, warm-ups and weights loading as new processes start. This accounts for allocations that NVML may not yet reflect.
Weights add zero if the target process already holds the model. Otherwise the scheduler uses the higher of the request and handler weight estimates.
The per-input floor normally equals the larger of `memory_estimate` and the handler's `memory_mb`. Automatic memory estimation can replace the initial default with a trained prediction. An explicit floor still applies.

The scheduler checks sizes from one up to the first size that fails. Accounting for the highest requirement among smaller sizes protects against partial claims. If a smaller batch fits without evicting a model, the agent prefers it. If temporary reservations alone prevent admission, the agent can wait for them to clear.
When cache space must be reclaimed, the plan records the shortfall in `reclaim_mb`. Before launch, the agent checks that enough memory was freed.

**Worked example.** A GPU reports 3,328 MiB free. The operator reserves 256 MiB and other assignments consume another 512 MiB of the budget. That leaves 2,560 MiB. At 512 MiB per input with no higher measured peaks, a warm process can take five of eight requests.
If it also needs 1,536 MiB of weights, only two requests fit without eviction. Another application can still allocate memory after the reading.

### How agents agree on a device

[The registry](gpu_utilizer/core/agent_registry.py) renews an exclusive lease for each hardware UUID. A revision identifies its current offer. Each reader follows a change index, including explicit departures, and indexes reports by handler in memory. Agents can see different revisions during an update. A preferred device only influences the order of attempts. Redis checks ownership and the accepting agent's revision before granting each attempt.

```mermaid
flowchart TD
    Q[Queue candidates] --> L{Local admission}
    L -->|No safe worker| B[Backfill or recheck]
    L -->|Worker found| D{Distributed ranking}
    D -->|Off| C[Claim in Redis]
    D -->|On| F[Filter stale and incompatible offers]
    F --> R[Compare service time, costs and risk]
    R -->|Local choice| C
    R -->|Peer preferred| W[Bounded wait]
    W -->|Still queued| L
    C -->|Lost lease or exceeded quota| B
    C -->|Accepted items| P[Execute one batch]
    P --> U[Settle each attempt]
```

The [placement index](gpu_utilizer/core/placement.py) reuses the [workload profile](gpu_utilizer/core/prediction.py) independently of ownership. A shared batch still requires the same tenant and matching effective [service policies](gpu_utilizer/core/objectives.py). [Accounting](docs/accounting.md) reserves each member's share and records overlapping device intervals once. The [CPU controller](docs/cpu-tuning.md) limits host-wide demand before Redis grants the jobs.

The [forecaster](gpu_utilizer/core/forecast.py) combines measured arrivals and scheduled releases. A short controller lease serializes [consolidation](docs/providers.md) and resource changes. The API can run that controller with all GPU processes stopped. [Deployment, job lifecycle and recovery](docs/cluster.md) · [Tests and limits](docs/ci.md).

### Choosing between eligible GPUs

The agent first prefers a process with the model loaded, then a plan without eviction. Among cold processes it prefers one with fewer resident models. Further preferences in order are a larger batch, a smaller fraction of reserved VRAM, lower GPU utilization and shorter execution time.

With `GPU_HOURLY_RATES` set, the agent compares costs within the best group sharing the first three ranking criteria. This requires at least two distinct GPUs and known rates and time predictions for every option in the group.
Incomplete data preserves the usual ranking. The comparison uses `USD per job = hourly rate × batch time in ms / (3,600,000 × batch size)`.

| Illustrative option | USD per hour | Batch size | Prediction | USD per job |
| --- | ---: | ---: | ---: | ---: |
| GPU 0 | 1.20 | 8 | 48 ms | 0.0000020 |
| GPU 1 | 1.80 | 5 | 18 ms | 0.0000018 |

Both processes are warm and need no eviction. Without rates, GPU 0 wins with a batch of eight jobs. With rates, the agent selects GPU 1. Its higher hourly rate still yields a 10% lower estimated cost per job.
This calculation uses the planned batch size. Actual cost may differ after a partial claim. The [agent cost estimate](gpu_utilizer/core/agent_metrics.py) separately accounts for idle time.

### Reservations and leases

```mermaid
sequenceDiagram
    participant S as Scheduler
    participant P as Process pool
    participant Q as Queue
    S->>P: Reserve the selected process
    P-->>S: Reservation confirmed
    S->>Q: Request leases for selected IDs
    Q-->>S: Accepted IDs and attempt tokens
    alt Jobs available and admission still valid
        S->>P: Dispatch remaining inputs
    else Empty claim or changed conditions
        S->>Q: Return any acquired leases
        S->>P: Release the process
    end
```

The [pool](gpu_utilizer/workers/worker_pool.py) rechecks process availability in `reserve`. If reservation fails, the scheduler skips the lease request.
[`claim_tasks`](gpu_utilizer/core/queue_manager.py) checks each job independently. Another agent may have claimed a job or a concurrency limit may have been reached. A request for five IDs can return three jobs, each with its own attempt token.

After claiming, the scheduler checks device ownership, maintenance mode, applicable telemetry requirements and the queue list.
It associates accepted attempts with the plan in a `Flight`. After reclaiming memory, it removes canceled and expired jobs before execution.
Completion releases the process and wakes the scheduler. With `ENABLE_PREEMPTION=true`, priority 0 and 1 jobs may ask a lower-priority single resumable job to yield if its process can run the incoming work.

### How measurements influence the next decision

The [resource predictor](gpu_utilizer/core/prediction.py) receives one observation per fully acknowledged successful batch. The profile key uses the GPU plus the execution and input format rows of the table above. It excludes all three owner IDs, queue and priority. The number of grouped jobs varies within a profile. An individual request’s `batch_size` stays fixed. The agent stores up to 256 profiles with the latest 64 observations each.
With `PERSIST_PROFILES=true`, numeric samples and profile dimensions persist per device for seven days without request inputs.

- Execution time excludes model loading. After four usable samples, the predictor fits a line to the median duration at each size. For memory it uses maxima and shifts the line up to cover every observed peak.
- With just one measured size, duration predictions apply only to that size. With several sizes, the range extends from the smallest to twice the largest. Automatic memory estimation adds a 25% margin and sets a 64 MiB minimum.
- Adaptive batching compares sizes with at least three measurements each. A smaller size can replace the measured upper limit if it delivers over 5% more jobs per second. The planner also compares observed throughput across sizes on the selected worker after three samples at the largest available size.
- A `GPU_OOM` in a multi-job batch caps the same computation on that GPU across owners and queues at half the failed size rounded down, with a minimum of one, for 60 seconds. Any stricter active cap remains in force.

### When the agent adds or removes a process

With `AUTO_SCALING=false`, the operator sets the pool size. With autoscaling enabled, `MIN_WORKERS` and `MAX_WORKERS` bound the whole agent. With `ADAPTIVE_SCHEDULING=false`, autoscaling relies on queue depth without comparing performance windows.
The pool first restores coverage on devices without workers. To add a replica, ready demand must reach `SCALE_UP_THRESHOLD` and exceed the number of eligible idle workers.
Each step starts at most one extra process. For GPUs with telemetry, utilization at or above 95% or temperature at or above 85 °C blocks growth. A cold model copy and its working data must fit.

With `ADAPTIVE_SCHEDULING=true`, a [per-GPU tuner](gpu_utilizer/core/tuning.py) compares adjacent pool sizes under sustained demand.
The first completion after warm-up starts a window. Evaluation requires at least `max(6, 2 × process count)` further batches and either 150 ms of observations or 32 batches. Throughput counts acknowledged jobs per second. Latency is mean batch service time excluding queue delay.

If throughput improves by less than 3% or the latency ratio exceeds `max(1.5, 1.25 × throughput ratio)`, the agent restores the best process count and delays another probe for 30 seconds.
If workload overlap drops below 50%, the tuner collects a new baseline. Memory pressure can reduce the target even during the cooldown. With an empty queue, the pool retires excess processes after `SCALE_DOWN_THRESHOLD` minutes of inactivity.

Behavioral tests cover [ordering and claims](tests/test_scheduler.py), [deadlines and batch size](tests/test_batch_tuning.py), and [predictions, pricing and process counts](tests/test_prediction.py).

## Inside a GPU worker

### Process boundary and message protocol

[WorkerPool](gpu_utilizer/workers/worker_pool.py) creates a `GPUWorker` for the selected device.
In the parent process, [GPUWorker.execute_batch](gpu_utilizer/workers/gpu_worker.py) checks that the
jobs are compatible and the worker is idle. Handlers run in a long-lived child process. [TaskProcess](gpu_utilizer/workers/task_process.py) starts it with `spawn`. Before importing handlers,
`_child_main` sets `CUDA_VISIBLE_DEVICES`. The selected card appears as `cuda:0` inside the process.

```mermaid
sequenceDiagram
    participant W as Worker
    participant P as Process interface
    participant R as Child process
    participant A as Artifact store
    W->>P: Batch of compatible jobs
    P->>R: run, handler name, list of inputs
    opt Input supplied by reference
        R->>A: Read input by artifact URI
        A-->>R: Bytes
    end
    loop During execution
        R-->>P: Progress for one job
    end
    opt Handler returned bytes
        R->>A: Store output
        A-->>R: Artifact reference
    end
    R-->>P: Ordered results and metrics
    P-->>W: One response for the batch
```

`TaskProcess._exchange` serializes commands with an `asyncio.Lock`. A duplex `Pipe` handles
one command at a time. Blocking reads and writes run outside the event loop.
Each `run` item carries the `job_id`, task description and input data. The parent can coalesce progress updates by `job_id` and maps final values back to jobs in the original order.

The shortest `timeout` among the jobs applies to the whole batch. A handler exception returns
a traceback and fails the batch. On timeout, the parent kills the child process.
The next run after a process loss loads handlers again and starts with fresh local caches.

### From input data to device memory

Two independent buffers serve different parts of the path to the GPU. Each belongs to a different process.

| Stage | Contents | When the memory can be reused |
| --- | --- | --- |
| [SharedInputs](gpu_utilizer/workers/shared_inputs.py) in the parent | Large `bytes`, `bytearray` and `str` values in OS shared memory | After the first reply, including progress. The child has reconstructed its own input values by then |
| [_PinnedPool](gpu_utilizer/workers/runtime.py) in the child | A microbatch tensor in page-locked host memory | Once a CUDA event confirms that the copy has finished and the shape and dtype match |

`SHARED_MEMORY_THRESHOLD_BYTES` defaults to 1,048,576. For strings, the threshold applies to
the character count before UTF-8 encoding. `SharedInputs` inspects up to three levels of dictionaries
and lists with up to 64 elements each. A zero threshold or allocation failure routes the data
through the `Pipe`. If the data is absent and `input_url` starts with `artifact://`, the worker
reads the artifact before running the `before` hooks and `prepare` for each job.

With `transfer=True`, preparation must return dense PyTorch CPU tensors of matching shape and dtype
without gradients. `torch.stack` adds a batch dimension. The worker copies the tensor on a dedicated
CUDA stream. The pool defaults to `PINNED_POOL_MB=64` and holds up to 32 buffers. When the pool is
disabled, full with copies in flight or out of pinned memory, the worker uses ordinary memory and
a blocking copy. With `transfer=False`, a batched handler receives a list of prepared values and manages transfers itself.

### Microbatches and CUDA streams

[Runtime._invoke](gpu_utilizer/workers/runtime.py) creates a `TaskContext` for each job and splits the
batch by `microbatch_size`. The handler receives the first item's context. `ctx.batch` contains
the contexts of the current microbatch only.

An independent decoder enables [two CPU pools](docs/cpu-tuning.md). `prefetch` sets the lookahead and `max_preparing_batches` limits active CPU microbatches. The worker reserves output slots in input order so a slow first read always has room. When decoding is the last preparation step, the worker takes the slot before decoding.

```mermaid
flowchart LR
    A["Read and decode"] --> B["Reserve ready_queue_size slot"]
    B --> C["Prepare on CPU"]
    C --> D["Copy to GPU"]
    D --> E["CUDA compute"]
    E --> F["Collect results"]
```

1. By default `_pipeline` prepares the first microbatch synchronously. Two coordination threads can stage the next transfer and finish the previous output while the GPU computes. For thread-safe CPU hooks a [separate bounded pool](docs/gpu-execution.md#reading-and-decoding-on-cpu) can read artifacts and prepare inputs concurrently. The window covers the current microbatch and up to `prefetch` more within this dispatch. On failure it cancels pending reads and drains running callbacks before the next batch.
2. `_compute` selects a compute stream. `wait_event` makes it wait for the copy and
   `record_stream` protects the input tensor's storage from premature reuse.
3. A batched handler returns a list or tuple with one result per input. A length mismatch fails
   the batch. `_finish` preserves submission order and runs `finalize` and the `after` hooks per item.
4. Byte results go to the artifact store. For a `Checkpoint`, the worker validates the state and
   returns it with the progress value. Ordinary results must serialize to JSON without `NaN` or infinities.

The [gpu_task decorator](gpu_utilizer/handlers/__init__.py) allows `cuda_streams > 1` with `transfer=True`
and a configuration that supports multiple microbatches. The worker assigns calls to streams in round-robin order only for independent inference jobs with resumption disabled and no saved state. The number of
microbatches caps the stream count. Fewer than two distinct streams means sequential execution.

One Python thread submits operations to CUDA. Handlers must treat shared weights as read-only.
After a load or restore, the other streams wait for an event signaling that the weights are ready.
To avoid delaying submission of the next microbatch, return device tensors and move `.cpu()` and
`.tolist()` calls into `finalize`. On error the worker waits for running CPU callbacks and
synchronizes the parallel compute streams.

### When weights are loaded

[ModelManager](gpu_utilizer/memory/residency.py) lives in the child process. `ctx.model()` looks up
a variant by name, version and `precision` tag. The loader handles any precision conversion.
`MODEL_WARMUP` runs registered loaders before the worker signals readiness. The handler still runs the first forward pass.

```mermaid
flowchart TD
    Miss["Cache miss"] -->|Load| GPU["Weights in VRAM"]
    GPU -->|Offload| RAM["Weights in host memory"]
    RAM -->|Restore| GPU
    RAM -->|Evict| Drop["Entry removed"]
    GPU -->|Evict directly| Drop
    Drop -->|New request| Miss
    classDef blue fill:#e2edff,stroke:#628ed0,color:#163e73
    classDef green fill:#d7f4e9,stroke:#47a187,color:#104f41
    classDef amber fill:#fff0d6,stroke:#d69b38,color:#713b08
    classDef rose fill:#ffe3e5,stroke:#d67580,color:#852b39
    class Miss blue
    class GPU green
    class RAM amber
    class Drop rose
```

`MODEL_CACHE_MB=0` removes the application-level cache limit. A positive budget covers declared weight
sizes and CUDA graph memory. Activations and scratch buffers need additional headroom. If the worker cannot reclaim enough space, `make_room` immediately raises `MemoryError`.

The worker releases graphs first, including those of pinned models. It then considers variants of
known positive size, excluding pinned entries and those protected by the current request.
A higher `idle_seconds * size_mb / ((hits + 1) * (loaded_ms + 1))` score puts a variant earlier
in the eviction order. Frequently used weights that are expensive to reload stay in VRAM longer.

`MODEL_CPU_CACHE_MB=0` disables automatic CPU offload. With a positive budget, the worker tries
`model.to("cpu")`, making room in RAM by evicting the least recently used entries. If offload is
impossible, the worker removes the entry. A subsequent request for a variant in RAM reserves space in VRAM and moves the weights back. With `requires_model_cache=False`, the worker evicts the unpinned
variant after the batch even on failure.

### CUDA Graphs in the image classifier

In [examples/image_tasks.py](examples/image_tasks.py), `vision.classify` accepts up to 16 images and
processes them in groups of up to 8. Normalizing 13 inputs produces tensors of shape `(8, 3, 224, 224)`
and `(5, 3, 224, 224)`. Both calls share one ResNet18 and one compute stream. This excerpt from `classify` shows how to enable graph capture.

```python
with torch.inference_mode():
    model = ctx.model()
    if os.getenv("GPU_IMAGE_CUDA_GRAPHS") == "1":
        logits = ctx.cuda_graph(model, images)
    else:
        logits = model(images)
    scores = logits.softmax(dim=1)
```

`GPU_IMAGE_CUDA_GRAPHS` is specific to this example. [CudaGraphCache](gpu_utilizer/memory/cuda_graphs.py)
distinguishes model variants and instances, input shapes and dtypes, devices and streams. Groups of
8 and 5 images need different graphs. The first call returns the eager result and runs the forward
pass again for capture, so the forward must be deterministic and free of side effects. On replay,
the worker copies the input to a static buffer, runs the graph and clones the output before returning.

Capture requires a cached PyTorch model in `eval()` mode, `inference_mode()` without `autocast`,
a nonempty contiguous CUDA tensor and a single CUDA tensor output. Parallel microbatches, resumable
jobs and incompatible inputs use eager execution. On replay failure the worker drops the graph and
propagates the error to avoid running the operation twice.

The LRU cache defaults to `CUDA_GRAPH_CACHE_SIZE=4` and `CUDA_GRAPH_CACHE_MB=256`. Moving or removing
weights releases their graphs. After eviction or offload, `_trim` releases unused blocks from PyTorch
and CuPy allocators. On an out-of-memory error the worker also attempts to drop all graphs and reports
`oom_count`. Live tensors remain in memory while references exist.

For diagnostics, compare `pinned_pool_hits`, `model_loads` and `cuda_graph_replays` with batch duration. `transfer_seconds` and `gpu_seconds` sum CUDA event intervals. When operations overlap, their sum
can exceed elapsed wall time.

Each process retains its own CUDA state across jobs. Live contexts do not move between workers. The separate [memory pool manager](gpu_utilizer/memory/pool_manager.py) tracks blocks outside the main execution loop. That loop does not defragment physical GPU memory in the background.

## Deployment and device ownership

### A single machine or separate agents

| Deployment | How to start it | Resource ownership |
| --- | --- | --- |
| Local development | [docker-compose.dev.yml](docker-compose.dev.yml) | CPU, Redis and file storage for testing the full path without CUDA |
| One GPU host | [docker-compose.yml](docker-compose.yml) or `gpu-util serve` with Redis available | API and agent share a process. Workers run in child processes. |
| Split deployment | [docker-compose.gpu.yml](docker-compose.gpu.yml) | The API and agent have independent lifecycles and share a Redis database and the `artifacts` volume. |
| Multiple hosts | An API with `--api-only` and a separate `gpu-util agent` on each host | Agents compete for jobs in a shared queue and manage their own devices. |

Here is one way to distribute two queues across hosts. The client chooses a queue. The agent still selects the device.

```text
API
 ├── Redis · queue namespace
 │    ├── host A · vision agent · images queue
 │    │    ├── GPU 0 · processes 1 and 2
 │    │    └── GPU 1 · process 3
 │    └── host B · mixed agent · images and audio queues
 │         └── GPU 0 · process 1
 └── Shared file directory · mounted on both hosts
```

The devices and process numbers illustrate one possible placement. The commands specify eligible GPUs and queues. The scheduler adjusts the process count.

```bash
gpu-util serve --api-only
```

On host A with two GPUs, start an agent for images.

```bash
gpu-util agent --agent-id vision --gpu-ids 0,1 --queues images
```

On host B, install the handlers for both queues and start a second agent.

```bash
gpu-util agent --agent-id mixed --gpu-ids 0 --queues images,audio
```

These commands assume a shared `REDIS_URL` and `NAMESPACE`, access to the same files through `ARTIFACT_ROOT` and the required modules in `HANDLER_MODULES`. If host B disappears, A can still process images. Audio jobs will wait for a suitable agent. Each worker loads its own copy of model weights onto the GPU.

### Ways to share a single GPU

| Option | Who configures it | Memory behavior |
| --- | --- | --- |
| CUDA streams | Handler author | Multiple sequences of operations in a process can reuse the same weights. |
| Multiple processes | Agent | Each process owns a cache. Two copies of a model use memory twice. |
| NVIDIA MPS | An operator starts the Linux service and workers connect | Processes share compute resources. The active thread percentage does not reserve a GPU memory budget. |
| NVIDIA MIG | An administrator provisions the hardware partition | An agent leases a whole GPU Instance because its Compute Instances share GPU memory. |

The [MPS client](gpu_utilizer/workers/mps.py) preserves the environment without probing in `inherit` mode. The `auto` mode checks connectivity and allows normal startup if the service is unavailable. The `required` mode stops startup without confirmation. A device UUID mismatch stops startup even in `auto` mode. [MPS configuration and limits](docs/gpu-execution.md).

For MIG, specify the full `MIG_UUID` and `GPU_IDS=[0]`. [Device validation](gpu_utilizer/utils/devices.py) associates the partition with its parent and GPU Instance. Locks span namespaces within one Redis database. Agents using different databases have no shared device registry.

One attempt uses one device. Multiple GPUs can process different batches concurrently. The scheduler does not automatically shard a model across devices or provision cloud hosts.

### An external language model server

Use the [language model agent](gpu_utilizer/workers/llm_agent.py) when a separate local engine already owns the weights and schedules generation. The agent selects `llm.generate` jobs matching its model name. Each available slot accepts a request independently.

```bash
gpu-util llm-agent --base-url http://127.0.0.1:8001/v1 --model local --slots 8
```

The engine owns the GPU in this setup. The agent calls its `completions` interface over HTTP. Up to eight requests can run concurrently in this example. The engine batches tokens. This agent does not reserve a GPU in the registry, so account for the engine's memory usage when placing regular workers.

## Monitoring and recovery

### Finding where a job spends time

Start with one `job_id` and compare its history with the agent's state. Queue delay and compute time have different causes. If the job has yet to reach a worker, optimizing the model code may change nothing.

| Observation | Where to look | What to check |
| --- | --- | --- |
| A job waits despite free GPU memory | `GET /agents`, `metrics.scheduling` in `/status` | Whether an agent serves the queue, knows the handler and has fresh telemetry and an available worker |
| Backlog is high but batches are small | `batch_items`, `batches`, input tags | How many requests are compatible. Compare shape, precision, priority and the allowed wait. |
| Adding a process increased latency | `model_loads`, `model_evictions`, `model_load_ms` | Whether competing copies of the weights cause evictions and repeated model loads |
| The GPU sits idle between calls | `cpu_prepare_seconds`, `transfer_seconds`, `gpu_seconds` | Whether the CPU can prepare inputs in time. Compare runs using the same inputs. |
| Familiar jobs run again | `lost_leases`, `retries`, `process_restarts` and job history | Whether an agent disappeared, a process restarted or the handler failed |
| A result exists but the file is unavailable | `result_url` and `ARTIFACT_ROOT` on both hosts | Whether the API sees the directory the worker wrote to |

The [dashboard](docs/dashboard.md) shows agent snapshots and model history. With `ENABLE_METRICS=true` the protected `/metrics` endpoint exposes [Prometheus metrics](gpu_utilizer/api/metrics.py) with the `gpu_utilizer_` prefix. Check `utilization_available` to distinguish zero utilization from a missing reading. Account for process and agent restarts when comparing intervals.

### Four independent time limits

| Parameter | What it bounds |
| --- | --- |
| `max_batch_wait_ms` | How long to collect compatible jobs before dispatching a batch |
| `deadline` | Absolute time checked before execution |
| Job `timeout` | Execution time in the child process |
| `timeout` on `job.get()` | How long the client is willing to wait |

The job can keep running after the client stops waiting. Check the original ID before submitting again. Request cancellation to stop a job. Cancelling one member of a batch preserves the other members' results.

### Servicing a device

An administrator can stop new placements on a local GPU and wait for active jobs. These commands apply to an API with an embedded worker pool.

```bash
gpu-util status
gpu-util admin drain 0 --timeout 120
```

If work is still running after 120 seconds, the device stays closed to new assignments. Inspect active attempts before maintenance. Reopen the device afterwards.

```bash
gpu-util admin resume-gpu 0
```

Use a normal shutdown signal for a standalone agent. `SHUTDOWN_GRACE` sets the time allowed for active work to finish. [Scheduler tests](tests/test_scheduler.py) verify that an active attempt can finish during a drain.

### What to recover after a failure

1. **A child process disappeared.** Check the error and attempt in the job history. The next run needs to load models again. For an out-of-memory error, check concurrent processes and batch size.
2. **A GPU host disappeared.** Check whether any agents still serve the same queues and handlers. Once its lease expires, a job can become available again. Use a stable operation ID for external writes.
3. **Redis restarted.** The Compose configurations enable the append-only file. Artifacts live on a separate volume. After restoring the database, check several `job_id` and `result_url` pairs before resuming bulk processing.
4. **A job reached the dead-letter queue.** Fix the cause and check for external writes already performed. Then replay the original job. If a chain failed, start with the first failed stage.

The test environment has no measured recovery time bound for a lost host or data loss bound for a storage failure. Timeouts and lease durations do not provide those guarantees.

## Performance in practice

### Why a fourth worker slowed down the queue

The [RTX 3070 run](docs/benchmark-python311-admission.json) started with a backlog of 1,536 jobs. It used pretrained ResNet-18, super-resolution and Whisper Tiny encoder models with synthetic inputs. Throughput was measured after warm-up.

<picture>
  <source media="(max-width: 600px)" srcset="docs/figures/workers.en.mobile.svg">
  <img src="docs/figures/workers.en.svg" alt="Three processes handled 789.96 jobs per second and four handled 720.89. Average batch size fell from 16 to 12.4 jobs.">
</picture>

With the same 16-job limit, three workers received 96 batches and four received 124. Each dispatch produced fewer results on average and required more interprocess exchanges overall. Throughput dropped by 8.7%. The first configuration disables batching, so use the last two configurations to isolate the effect of worker count.

Warm-up also matters for short runs. Three processes took 33.99 seconds to warm up and 1.94 seconds to drain the backlog. Restarting the processes for every such queue would make steady-state throughput a poor estimate of application performance.

### Why one request can wait longer than the batching window

In the [timer experiment](docs/latency.md), the scheduler chose a 3 ms window. On the Windows test host running Python 3.11, `time.monotonic()` had a resolution of 15.625 ms. The loop could wake up, read the same clock value and wait again.

| Interval clock | Median batch wait | End-to-end request p95 |
| --- | ---: | ---: |
| `time.monotonic()` | 8.64 ms | 33.92 ms |
| `time.perf_counter()` | 3.09 ms | 24.85 ms |

Each mode ran 300 requests after warm-up. The scheduler uses `time.perf_counter()` to measure the batch collection interval. Absolute job deadlines still use wall-clock time.

### What a half-hour run shows

<picture>
  <source media="(max-width: 600px)" srcset="docs/figures/soak.en.mobile.svg">
  <img src="docs/figures/soak.en.svg" alt="Two workers completed 19,832 jobs in half an hour. Mean GPU utilization was 74.93 percent and peak memory use was 5,624 MiB.">
</picture>

[This run](docs/load-soak.json) used four models, Whisper Tiny, Real-ESRGAN x4plus, Stable Diffusion Tiny and BiRefNet Lite. Elapsed time includes the initial weight load. There were no out-of-memory errors or crash restarts. NVML measures the entire GPU, including other applications. The workload differs from the fixed backlog above, so the two throughput figures are not directly comparable.

### Designing your own benchmark

1. **Interactive photo processing.** Set a latency budget and measure sparse requests, then mix in archive work. Compare a short batching window with zero wait.
2. **Archive processing.** Fill the queue in advance. Keep the model, inputs and batch limit constant. Vary only the process count and record throughput, peak memory and model reloads.
3. **A shared lab GPU.** Mix short and long jobs. Check latency by priority class and how long a checkpointed job takes to resume.

This command compares measured configurations for a given job count, hourly price in dollars and memory budget in MiB. It reads a local report.

```bash
gpu-util recommend docs/benchmark-python311-scaling.json --jobs 100000 --hourly-rate 0.5 --max-vram-mib 4096
```

Separate measurements of [mypyc native modules](docs/mypyc.md) and [the CinderX build](docs/native.md) help when time is spent in Python code. Check the effect on the entire queue with the same models, transport and process count.

## How GPU Utilizer compares with other tools

Consider a photo service. It needs to classify each new upload quickly and recompute features for the entire archive at night. Both jobs use the same model. Their queueing, latency and resource requirements differ.

| Tool | What it manages | When to choose it for this service |
| --- | --- | --- |
| [Sidekiq](https://github.com/sidekiq/sidekiq/wiki/The-Basics) | Background Ruby jobs in Redis | A Rails application needs to store a job and execute it outside the web request. |
| [Celery](https://docs.celeryq.dev/en/stable/userguide/canvas.html) | Python tasks, groups, chains and their results | Most work consists of connected steps, from ingesting the image to sending a notification. |
| [NVIDIA Triton Inference Server](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/user_guide/batcher.html) | Inference requests to deployed model instances | The central requirement is a model server with configurable queues and batching. |
| [Ray Core](https://docs.ray.io/en/latest/core/scheduling/accelerators.html) and [Ray Serve](https://docs.ray.io/en/latest/serve/advanced-guides/dyn-req-batch.html) | Distributed tasks, actors and services | The application already distributes computations across a cluster or needs long-lived stateful actors. |
| [Kubernetes and NVIDIA GPU Operator](https://docs.nvidia.com/datacenter/cloud-native/gpu-operator/latest/gpu-sharing.html) | GPU access for containers on cluster nodes | The operator needs to assign devices to applications and manage sharing. |
| **GPU Utilizer** | Redis jobs and worker processes with local copies of models | The same GPUs serve interactive and archive work. Jobs need priorities, a memory check before dispatch and results retrievable by ID. |

### Where batching happens

[Triton](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/user_guide/batcher.html) supports priorities, bounded queue delay and dynamic request batching. It has a sequence batcher for stateful requests. In [Ray Serve](https://docs.ray.io/en/latest/serve/advanced-guides/dyn-req-batch.html), a handler can collect requests until it reaches its batch size or wait limit.

In GPU Utilizer the agent decides **before sending input to a worker**. It sees the queue, free memory, outstanding reservations and the models loaded in each process. Two identical images at different priorities stay in separate batches. Different `user_id` values also run separately unless the registered handler permits sharing. See the [measured comparison with Celery and direct PyTorch](docs/load.md#comparing-queues).

If a handler calls a model server, a request can wait for a batch twice. When measuring latency, start with batching at one layer. Then compare throughput and 95th-percentile latency at the same arrival rate.

### Who allocates GPUs

[Ray Core](https://docs.ray.io/en/latest/core/scheduling/accelerators.html) lets a task or actor request a fraction of an accelerator. [Time-slicing on Kubernetes](https://docs.nvidia.com/datacenter/cloud-native/gpu-operator/latest/gpu-sharing.html) lets multiple containers access one card without isolating their GPU memory. In GPU Utilizer an agent leases a device, then distributes work among its processes based on their memory requirements.

For example, if two containers see the same GPU UUID and share a Redis database, the second agent cannot acquire the card while the first holds its lease. One agent can run several workers on that card. MIG mode handles hardware partitions.

### Combining an application queue with the GPU queue

`Application → prepare photo → GPU job → store result`

If [Sidekiq](https://github.com/sidekiq/sidekiq/wiki/The-Basics) or [Celery](https://docs.celeryq.dev/en/stable/userguide/canvas.html) already handles uploads, the application can keep that step. Once the image is ready, submit a job through the API and store its ID. The next step can fetch the result by ID or receive a notification. Decide which component retries each operation so that retrying an outer job does not repeat a completed computation.

See [GPU Utilizer, Celery and direct PyTorch](docs/load.md#comparing-queues) and [Triton and Ray Serve over HTTP](docs/load.md#triton-and-ray-serve). Both experiments used the same JPEG files and ResNet-18 weights. The first submitted a burst of IDs. The second sent one tensor request at a time. Compare each path to its own PyTorch control. Neither experiment measures production cost.

## Extending the system and testing changes

### Where application code connects

| Extension point | Application responsibility | Example |
| --- | --- | --- |
| `@gpu_task` | Accept inputs and return one result per input | [Squaring numbers and handling bytes](examples/jobs.py) |
| `@gpu_model` | Load a model version onto the device and declare its weight size | [Window function for signal analysis](examples/spectrum.py) |
| `prepare`, `finalize` | Separate CPU preparation and output conversion from computation | [Image classification](examples/image_tasks.py) |
| `register_middleware` | Observe inputs and successful outputs with `before` and `after` | [Handler registration](gpu_utilizer/handlers/__init__.py) |
| `ctx.progress`, `ctx.checkpoint` | Report progress or save data for resumption | [Resumable summation](examples/jobs.py) |

The worker imports the module on startup. A handler name connects the client call to the registered function. If a host lacks the module, the job may remain queued until an eligible agent appears. Registering a model loader leaves the source of the weights up to the application.

### Test map

| Change | Properties to check | Tests |
| --- | --- | --- |
| Transport or job format | Explicit zeros, access errors, response ordering | [gRPC](tests/test_grpc.py), [HTTP](tests/test_api_integration.py) |
| Queue transitions | One active attempt per job, stale commit rejection and retries | [Leases and failure recovery](tests/test_reliable_queue.py), [Redis](tests/test_queue_redis.py) |
| Process lifecycle | Shared memory cleanup on errors, restart after a hang | [Worker communication](tests/test_worker_ipc.py), [execution](tests/test_task_execution.py) |
| Device handling | Independent placement and draining | [Device selection](tests/test_devices.py), [two physical GPUs](tests/test_multi_gpu.py) |
| End-to-end requests | Client, live server, Redis, worker and reading the response | [Integration harness](tests/test_live.py) |

Start with local diagnostics and scheduler tests. For integration tests, configure a dedicated Redis database following the [instructions](docs/ci.md).

```bash
uv run gpu-util doctor --json
uv run python -m pytest -q tests/test_scheduler.py tests/test_prediction.py tests/test_batch_tuning.py
```

### Hardware validation limits

[CUDA streams](tests/test_parallel_streams.py), [graphs](tests/test_cuda_graphs.py) and [model caching](tests/test_model_residency.py) have been tested on one RTX 3070. The API and a standalone agent ran on the same host. Tests for [MIG](tests/test_devices.py) and [MPS](tests/test_mps.py) used simulated driver responses. Physical MIG partitions, a live MPS service, [two physical GPUs](tests/test_multi_gpu.py) and multiple hosts remain unverified.

[Reproduce the tests](docs/ci.md) · [Benchmark results](docs/benchmark.md) · [Load tests](docs/load.md)
