# GPU Utilizer dashboard

[Русский](dashboard.ru.md) · [Access control](tenancy.md)

The dashboard opens in English by default. Choose **English** or **Русский** on the
sign-in page or under **Settings → Language**. Anyone with dashboard access can
change the language, including read-only users. The change takes effect immediately
without reloading the page. If the browser allows local storage, it remembers your
choice for the dashboard and the sign-in page.

Open the [local dashboard](http://127.0.0.1:8000/) and sign in with a key that has `jobs:read`
or use [single sign-on (SSO)](auth.md). When you use a key, the dashboard exchanges it
for a session with an `HttpOnly` cookie. To switch accounts, select **Settings → Sign out**.
If you use Teleport, sign out through the proxy.

After sign-in, open these pages in the same browser.

[Swagger UI](http://127.0.0.1:8000/docs) · [ReDoc](http://127.0.0.1:8000/redoc) · [OpenAPI JSON](http://127.0.0.1:8000/openapi.json) · [Status](http://127.0.0.1:8000/status) · [Agents](http://127.0.0.1:8000/agents) · [Metrics](http://127.0.0.1:8000/metrics)

Administrators can open **API keys → Create key**, set an expiration time
and revoke a key with **Revoke**. Copy the secret when you create the key.
By default, the key can only submit jobs and cannot sign in to the dashboard.
Your permissions determine which actions you can see.

The summary and lists refresh every five seconds while the tab is visible.
Click **Refresh** to request a new snapshot. Charts use the browser's
local time. The **Light mode / Dark mode** toggle saves your preference
in the browser.

To try a job, select **Submit job → Use example → Submit and wait**.
The form resets and the `echo` handler returns the input without running CUDA.
The job dialog shows progress, results, attempt history and raw JSON.
In **Jobs**, filter the fetched list by ID, handler, queue
or status. **Recent** shows the last 40 jobs.

## Diagnosing an idle GPU

1. In **Overview**, compare GPU utilization, queue depth, active worker
   count and P95 latency. **ETA** estimates how long pending and running jobs
   will take based on the average processing rate of active agents. If jobs
   remain and the rate is zero, no estimate is available. Pauses, missing
   handlers and new submissions can change the completion time substantially.
2. In **GPU telemetry**, select an agent and GPU index. The **5m** view combines
   30-second historical samples with live readings collected every five seconds in this tab.
   The **1h** and **24h** views show server history at 30-second intervals.
   Click **Expand charts** to enlarge the charts and press Esc to exit.
   Hover over a chart or focus it with Tab and navigate with the arrow keys.
   The green line shows utilization as a percentage. The purple line shows
   VRAM usage in MiB. Gaps indicate missing readings.
   Only memory readings may be available on a MIG instance.
3. Go to **Diagnostics → Blocked jobs** for reasons and up to 32 examples
   per agent from the last scheduling pass. The counters reflect agent
   observations, so the same job may appear on several nodes.
   Select an ID to see the current job state.

| Reason | What to check |
|---|---|
| Insufficient VRAM | Free memory, reservations, batch size and loaded models |
| Missing telemetry | Agent access to NVML and the selected device |
| Ineligible device | CUDA requirements, compute capability and temperature |
| Missing handler or unserved queue | Modules and named queues configured on the agent |
| All workers busy or limit reached | Busy processes and concurrency limits |
| Warm-up or batch formation | How often the model loads and how long a batch can wait |
| GPU maintenance | **Drain** mode on the local agent |

## Reading the metrics

- **Timings** shows cumulative time spent on CPU preparation and finalization,
  GPU execution, data transfers and Redis requests. Intervals can overlap.
  The longest stage sets the scale. The handler determines whether GPU
  execution and transfer measurements are available.
- **Handlers** groups successful batch profiles by handler name.
  Averages are weighted by observation count. The estimated rate for one
  process is the item count divided by total batch time, excluding cold
  model loads. **Throughput** shows the rate across the system.
- **Model history** combines recent agent events with Redis history.
  The time range follows **GPU telemetry**. The table covers all devices
  and shows up to 200 recent loads, evictions, CPU offloads and restores.
  Agent and Redis buffer sizes limit the available history.
- **GPU OOM**, **Process restarts**, **Lost leases** and **Retries** help
  distinguish memory errors and process crashes from job redelivery.
  Process counters cover the agent's lifetime. Redis supplies retry and
  lost lease counts. The time selector only affects historical data.

Prometheus exports per-device readings using `device_uuid` and `gpu_id`. If a device UUID is unavailable, the server uses `server_id` and the local GPU index. Ambiguous series are omitted. Prediction counters sum the reports from active agents. Restarting an agent with a new process ID leaves the time series labels unchanged. A reservation lasts for one claimed attempt, so `gpu_utilizer_cluster_reservation_expirations` and `gpu_utilizer_lost_leases` count the same expirations. Do not add them together.

## Jobs and maintenance

**Submit job** enqueues a job. **Submit and wait** also opens the monitoring
dialog. In **Jobs**, click an ID or **History**. For unfinished jobs,
the browser opens an SSE stream to display updates from `ctx.progress(fraction)`
in the handler. Closing the dialog ends the subscription. The job continues running.
If the connection drops, reopen the dialog.

To cancel a group, enter its exact ID, click **Find group**, check the list
of jobs and confirm **Cancel group**. This applies to every active job
in that group.

You need `gpu:admin` to manage keys, **Dead letter**, priorities, scaling
and GPUs, or to retry failed jobs.
In **Overview**, **Drain** applies to devices on the embedded local agent.
It stops new placements on the GPU and waits up to 30 seconds for busy
processes to finish. If any remain, the device stays in maintenance mode.
Once they finish, select **Finish drain** and verify that the device has
zero workers. **Resume** allows new placements.

## Cluster dashboard

Sign in to the dashboard with an authenticated `gpu:admin` account and open **Cluster**. The report loads on entry and refreshes every 30 seconds while the view is visible. The refresh button requests a new report immediately. Cluster commands use the same permissions over HTTP and gRPC. Users in `multi_tenant` mode without administrator rights see their own jobs and account settings.

| View | What to check |
| --- | --- |
| Capacity | Physical server IDs, agents, GPU load, available memory, worker slots, queued jobs and estimated throughput |
| Placement | Cached models by device, CPU offloads, reservations and recorded scheduler decisions. **Explain** shows the final selection reason, requested and effective strategies, timing estimates and sampled device exclusions |
| Cost & usage | Hourly rates, UTC usage by team, project or model, cost per 1,000 successful jobs, budget limits and alerts |
| SLO | Measured and target latency percentiles, throughput and errors, remaining error budget, queue limits, deadlines, cost limits and predicted risks |
| Forecast | Arrivals per 30-second interval with gaps for missing observations, confidence, scheduled demand and per-horizon forecast errors. **Partial schedule** flags an incomplete count |
| Infrastructure | Providers, managed resources, operating state, planned changes and operation history |

**Window** checks an SLO over the latest five minutes, up to 1,024 samples per rule on each agent. It shows **Insufficient data** below 20 samples. **Compliance** counts individual attempts that met the per-job limits. A window can breach its minimum throughput even with 100% individual compliance.

A dash means a reading is unavailable. Latency percentiles without observations and ratios without a denominator are absent from Prometheus. A measured zero is displayed as zero. The dashboard distinguishes identically named teams, users and projects by tenant. It hides incomplete rental totals when a device has no configured rate. Potential hourly savings sum the rates of idle GPUs with valid telemetry. Actual savings depend on whether the provider stops billing. **Preview changes** always requests a dry run. Draining a device and editing the placement policy require explicit confirmation. A queued command can take time to reach the agent.

## Verify two existing physical hosts

The [opt-in integration test](../tests/test_cluster_hosts.py) runs two small `echo` jobs on an existing service. It never starts servers or provisions cloud resources. Use two physical hosts with different hostnames, hardware GPU UUIDs and operator-assigned `SERVER_ID` values. Keep at least one worker ready per host. Use the same Redis namespace everywhere and restrict each test queue to its own host.

| Setting | First host | Second host |
| --- | --- | --- |
| `SERVER_ID` | `rack-a` | `rack-b` |
| `AGENT_ID` | `agent-a` | `agent-b` |
| `QUEUES` | `["probe-a"]` | `["probe-b"]` |

Provide `GPU_UTILIZER_TEST_CLUSTER_ADMIN_KEY` via your environment or a secret manager. For a separate submitting identity, also set `GPU_UTILIZER_TEST_CLUSTER_JOB_KEY`. It needs submit, read and cancel scopes and access to both queues, handler `echo` and model `echo`. For multiple projects select one with `GPU_UTILIZER_TEST_CLUSTER_PROJECT`. If you omit the job key the administrator must also have permission to submit.

```powershell
$env:GPU_UTILIZER_TEST_CLUSTER_URL = 'https://gpu.example.org'
$env:GPU_UTILIZER_TEST_CLUSTER_SERVERS = '{"rack-a":"probe-a","rack-b":"probe-b"}'
python -m pytest -q -s tests/test_cluster_hosts.py -k two_physical_servers
```

The check rejects ambiguous routes, duplicate hostnames and shared GPU IDs. It matches each returned nonce, job ID and worker ID to the live inventory, then prints the two execution records. The overall timeout is 60 seconds. The client attempts to cancel unfinished probes and each job carries its own deadline. This checks routing and worker execution. The operator is responsible for physical host identity. The echo handler runs on CPU and yields no GPU performance measurement.

## Testing the dashboard

`tests/dashboard.mjs` requires Node.js 22+ and a local Chrome or
Chromium installation. Set `CHROME_BIN` to the browser executable
and run `node --test tests/dashboard.mjs`. The test skips if the variable is unset.
The test uses local HTTP and SSE fixtures, a temporary browser profile
and disabled GPU acceleration. To capture screenshots, set
`DASHBOARD_SCREENSHOTS=1`. Look for the files in `.bench-cache`.
