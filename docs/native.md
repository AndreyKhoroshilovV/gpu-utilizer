# Native builds with mypyc and CinderX

[Русский](native.ru.md)

The [build script](../scripts/build_native.py) produces an installable wheel for one CPython version, platform and architecture. The wheel contains native extensions (`.pyd` on Windows, `.so` on Linux), their shared library, Python code and regular package resources. CPython is required at runtime. A standard `uv build` produces the portable `py3-none-any` variant.

## Compiled modules

The [module list](../gpu_utilizer/_native.py) determines what goes into the native build. CPython imports extensions under the same names as the source modules. Both builds expose the same API to clients, handlers and the CLI.

| Module | Responsibility |
| --- | --- |
| `gpu_utilizer.core.admission` | Worker selection, compatibility checks and job batching |
| `gpu_utilizer.core.prediction` | Runtime and memory usage predictions |
| `gpu_utilizer.core.tuning` | Automatic worker count tuning |
| `gpu_utilizer.core.capacity` | Configuration selection based on measurements |
| `gpu_utilizer.api.wire` | Job and result conversion for gRPC |

The rest of the code, including the asynchronous scheduling loop, stays in Python. When enabled, the CinderX JIT selects frequently executed functions throughout the process, including eligible handler and dependency code. It may compile only a subset of functions. CUDA kernels and built-in PyTorch operations run in their respective libraries.

The mypyc build uses an explicit list. Add modules after checking compatibility and behavior in the installed package. For example, `core.agent_metrics` stays in Python because compilation bound a timer call statically and prevented a test from replacing the clock. A compilation error in any selected module stops the build so missing binaries cannot go unnoticed.

## Build and install

You need the project source, uv, CPython with header files and a [C compiler for mypyc](https://mypyc.readthedocs.io/en/latest/getting_started.html). Windows builds were tested with MSVC from Build Tools 2022 and the Windows SDK. Installing a prebuilt wheel requires no compiler.

This PowerShell example uses Windows x64 and CPython 3.14.11. Run the commands from the project root. If uv cannot find this version, pass the path to its `python.exe` via `--python`.

```powershell
uv run --isolated --locked --no-dev --group mypyc --python 3.14.11 python -m scripts.build_native
uv venv --python 3.14.11 .bench-cache/hybrid
$bin = (Resolve-Path .bench-cache/hybrid/Scripts).Path
$wheel = (Resolve-Path dist/native/gpu_utilizer-0.2.0b1-cp314-cp314-win_amd64.whl).Path
uv pip install --python "$bin/python.exe" "${wheel}[cinderx]"
```

The builder writes to `dist/native`. Override the directory with `--out-dir`. For Python 3.11, change the interpreter version, select the wheel tagged `cp311-cp311` and install it without `[cinderx]`. The native modules will run alongside standard CPython.

## Run and verify

Start the service from your application directory outside the GPU Utilizer source tree. Otherwise, the local `gpu_utilizer` directory may shadow the installed package. Avoid running `uv sync` for the source project inside an environment with the native wheel installed.

Set `GPU_UTILIZER_CINDERX` in the process environment **before the first import** of `gpu_utilizer`. The application reads its `.env` file later. Child workers inherit the variable. Set it in each environment for independently started agents and clients.

| Value | Behavior |
| --- | --- |
| `off` (default) | GPU Utilizer leaves CinderX unloaded and any external JIT untouched. The mypyc extensions run independently. |
| `auto` | Enables automatic compilation when CinderX is available. If initialization fails, the process logs a warning and continues. |
| `required` | The process exits with an error if CinderX is missing or fails to start. Useful for verifying hybrid mode. |

With Redis running, execute the following commands from your application directory.

```powershell
$env:GPU_UTILIZER_CINDERX = "required"
& "$bin/gpu-util.exe" doctor --json
& "$bin/python.exe" -m gpu_utilizer.cli serve
```

`checks.mypyc.detail` lists the modules loaded from extensions. `Python modules` indicates a standard installation. `checks.CinderX` shows JIT status in the current process. The short-lived `doctor` process may report zero compiled functions. You can inspect a running service or worker from inside its process.

```python
from gpu_utilizer.acceleration import cinderx_status

print(cinderx_status())
```

Use a separate test Redis instance for automated verification. Run the check from the repository root. `-I` isolates the installed package from the source tree. The script creates a temporary project, opens the dashboard and submits jobs over gRPC and HTTP. An extra job checks actual extension imports and JIT mode in the separate client, service and worker processes. Select `off` to check mypyc alone.

```powershell
$smoke = (Resolve-Path scripts/release_smoke.py).Path
$env:GPU_UTILIZER_TEST_REDIS_URL = "redis://127.0.0.1:6379/14"
& "$bin/python.exe" -I $smoke --native
```

## Verified configurations

Wheels built on Windows x64 for CPython 3.11.14 and 3.14.11 passed installation checks with Redis, gRPC, HTTP and a separate worker. In a [3.14.11 run with CinderX 2026.12.21.0](native-runtime.json), after 1,100 warm-up and 400 measured `numbers.square` CPU requests, the JIT had compiled 463 functions in the shared client and server process, including 97 from `gpu_utilizer`. All five native modules were loaded alongside the JIT.

Each native build passed 78 authorization tests. A separate Redis instance was used to verify key issuance, HTTP and gRPC submissions and rejection after revocation. The Python 3.14 run had CinderX enabled.

Native wheels for Linux and other architectures remain untested.

## CUDA on the RTX 3070

On December 28, 2026, we compared three runtime configurations for the [ResNet-18 queue](cuda-runtime.json) on CPython 3.14.11. The client and gRPC server share one process. A single worker runs in a child process. Single-request time includes submission, Redis, scheduling, transfer to the worker, inference and receipt of the response.

| Runtime | p50, ms | p95, ms | p99, ms | Jobs/s over total time | Median jobs/s | Jobs/s range |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CPython | 30.85 | 35.96 | 37.90 | 265.1 | 249.4 | 248.7–304.5 |
| CPython + mypyc | 30.91 | 34.57 | 36.05 | 271.7 | 260.1 | 248.1–315.9 |
| CPython + mypyc + CinderX | 30.93 | 33.94 | 35.36 | 293.1 | 318.2 | 251.8–320.2 |

**Single requests.** Median latency was close to 31 ms in all three modes. Compared with standard CPython, the hybrid runtime reduced p95 by 5.6% and p99 by 6.7%. There was no visible p50 improvement.

**Groups of 256 jobs.** Each mode completed 3,072 measured jobs. Total time was 11.59 s for CPython, 11.30 s for mypyc and 10.48 s for the hybrid runtime. Over the combined time the hybrid delivered **10.5%** more throughput than CPython. Differences in individual rounds were 5.14%, 27.95% and 0.98%. Given this variation, repeat the measurement on your model before choosing a runtime.

In all three hybrid runs, the shared client and server process and the separate worker each loaded five native modules. CinderX compiled 104 project functions in the shared process and 25 in the worker. RMS values for all 12 grouped inputs matched across all nine runs.

### Measurement conditions

* Windows 11 x64, GeForce RTX 3070 8 GiB, driver 610.88, PyTorch 2.16.0 with CUDA 13.2, torchvision 0.29.2, Redis 8.12.2, CinderX 2026.12.21.0.
* One warmed-up ResNet-18 with pretrained weights. Inputs were 3 × 224 × 224 FP16 tensors generated with 12 fixed seeds. Batches held up to eight inputs with up to 5 ms of waiting. Asynchronous transfers were enabled and CUDA Graphs were disabled.
* Each run started with 1,100 warm-up and 300 measured single requests, followed by one warm-up group of 256 jobs and four measured groups. The client waited for every response before submitting the next group. This test did not measure concurrent client traffic.
* The benchmark checks status, IDs, output shape and RMS consistency for repeated inputs within 1%. A separate job after the timed runs reports CUDA, mypyc extensions and JIT status from inside the worker.
* Three rounds rotated the run order. The table shows the median of each run's p50, p95 and p99 across three runs. Overall throughput divides total jobs by the combined time of 12 groups. The median and range show run-to-run variation. The [JSON](cuda-runtime.json) includes individual latencies, group durations, JIT counters and run settings. A preliminary round reached 200 jobs/s in hybrid mode while Docker downloaded dependencies in the background. We excluded that entire round and repeated the measurements after the downloads finished.

### Reproducing the benchmark

Build the native wheel as described above and the standard wheel with `uv build --wheel --no-sources`. Prepare the [weights and Redis](load.md#setup). Run these commands from the project root in a separate PowerShell session. To prevent local sources from shadowing the build, each wheel is unpacked into its own directory. `PYTHONPATH` lists the selected package first and the repository containing the benchmark second.

```powershell
$root = $PWD.Path
$work = Join-Path $root ".bench-cache/runtime314"
$env:UV_PROJECT_ENVIRONMENT = "$work/venv"
uv sync --locked --python 3.14.11 --no-install-project --extra pytorch --extra cinderx
if ($LASTEXITCODE) { throw "uv sync failed" }
$python = "$work/venv/Scripts/python.exe"
& $python -m zipfile -e dist/gpu_utilizer-0.2.0b1-py3-none-any.whl "$work/pure"
& $python -m zipfile -e dist/native/gpu_utilizer-0.2.0b1-cp314-cp314-win_amd64.whl "$work/native"

$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
$env:PYTHONSAFEPATH = "1"
$order = @("mypyc", "hybrid", "cpython")
foreach ($round in 1..3) {
    foreach ($mode in $order) {
        $package = if ($mode -eq "cpython") { "pure" } else { "native" }
        $env:PYTHONPATH = "$work/$package;$root"
        $env:GPU_UTILIZER_CINDERX = if ($mode -eq "hybrid") { "required" } else { "off" }
        & $python -B -P -m scripts.latency_benchmark --model resnet18 --warmup 1100 --jobs 300 --batch-wait-ms 5 --burst-jobs 1024 --raw --output "$work/$round-$mode.json"
        if ($LASTEXITCODE) { throw "Benchmark failed for $mode" }
    }
    $order = $order[1, 2, 0]
}
```

Check `environment.mypyc_modules`, `worker.mypyc_modules` and `worker.cinderx.enabled` before comparing results. The [measurement methodology](latency.md) explains timing boundaries and percentile calculations. The [mypyc microbenchmarks](mypyc.md) require the standard source version.
