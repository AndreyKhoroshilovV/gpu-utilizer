# Continuous integration and physical GPU tests

[Русский](ci.ru.md)

[CI](../.github/workflows/ci.yml) runs on branch pushes, pull request creation and updates, and manual dispatch in GitHub Actions. [Release](../.github/workflows/release.yml) calls it for tags matching `v*`. The CI token has read-only access to repository contents.

| Job | Checks |
|---|---|
| quality | Ruff checks code, imports and formatting on Python 3.11. ty checks types and treats warnings as failures. See the [local commands](../README.md#development). The Linux runner installs Redis and runs [AOF replay and stale attempt rejection](recovery.md) in a dedicated step. A missing test, missing observation, failure or skip fails this step. |
| test | Ubuntu installs dependencies from `uv.lock` on Python 3.11, 3.12, 3.13 and 3.14. Tests without the `gpu` marker use a local Redis 8 service. This includes HTTP and gRPC tests. Python 3.11 also requires at least 98% line coverage. |
| slurm | The [Slurm workflow](../.github/workflows/slurm.yml) starts a single-node cluster in an internal Docker network. It runs the installed package against real Slurm and Redis with simulated GPU telemetry. You can [run it with CUDA locally](slurm.md#reproduce-the-integration-tests). |
| wheel | Build a wheel from the source distribution. Verify version, tag, license, both CLI entry points and dashboard files in a clean environment. Run the local queue example, dependency report and local diagnostics without a server. The [installed package test](../scripts/release_smoke.py) creates a project, checks rejection without a key, issues a temporary key, runs gRPC and HTTP jobs against Redis 7 and checks rejection after revocation. The `distributions` artifact contains the source archive, wheel and `SHA256SUMS`. |
| image | Build `api`, `cuda12`, `pytorch` and `dev`. Check the CLI and write access to the artifact directory in each image. For `api` and `dev` also check HTTP, gRPC and rejection of unauthenticated submissions. |

CI does not publish packages or images. A CUDA image build on a CPU runner checks packaging. GPU execution has a separate test.

The quality job also regenerates protobuf bindings, checks provider contracts with optional SDKs and runs a small cluster simulation and Redis restart test. For a two-host deployment, follow the [operator test](dashboard.md).

## README badges

After a successful push check on the current `main` commit, the [badge workflow](../.github/workflows/badges.yml) publishes Linux CPU test counts and line and branch coverage from the Python 3.11 job. Both READMEs display the same [metrics](https://github.com/AndreyKhoroshilovV/gpu-utilizer/tree/badges). Failed checks leave the last successful measurements visible. The CI badge shows the current status. PyPI supplies the package version.

For the CUDA badge, use the setup below with an empty, dedicated Redis database (index above zero). Replace the final pytest command with `uv run --no-sync python -m scripts.cuda_badge --publish`. This runs the suite and pushes the OS, package version and counts to the `badges` branch on `origin` only after both live classification tests pass and pytest succeeds. Use `--output cuda.json` instead of `--publish` to preview locally. Ordinary pytest runs never publish.

## Full suite with CUDA

Use an idle GPU with NVML, CUDA-enabled PyTorch, a dedicated Redis test database and `redis-server` on PATH for the load tests. Classification needs `.bench-cache/resnet18.pth`. [Prepare weights](load.md#setup) if it is missing. The test verifies SHA-256 before loading the model. Set `GPU_BENCH_WEIGHTS` to use another directory.

Run the commands from the repository root in a fresh PowerShell session. If the driver is unavailable, the CUDA check fails before pytest starts.

```powershell
uv sync --locked --extra pytorch --extra aws --extra gcp --extra kubernetes
if ($LASTEXITCODE) { throw "uv sync failed" }
$env:GPU_UTILIZER_TEST_REDIS_URL = "redis://127.0.0.1:6379/15"
$env:GPU_UTILIZER_TEST_LOAD = "1"
$env:GPU_UTILIZER_TEST_CUDA = "1"
$env:GPU_UTILIZER_TEST_MULTI_GPU = "1"
uv run --no-sync python -c "import torch; print(torch.cuda.get_device_name(0), torch.version.cuda); assert torch.ones(1, device='cuda').item() == 1"
if ($LASTEXITCODE) { throw "CUDA check failed" }
uv run --no-sync python -m pytest -q -rs
```

On Linux, set the same variables with `export`. Containers need `docker run --gpus all`. Use `127.0.0.1` for Redis in the same container. On a Compose network, use the test Redis service address.

Use `-rs` to show skip reasons. A single RTX 3070 covered CUDA Graphs, parallel streams, transfers, the model cache and classification with cold and preloaded models. The physical two-GPU test needs another card. Linux skips the [non-Linux MPS startup check](../tests/test_mps.py), which ran on Windows.

## Code coverage

The [coverage check](../scripts/check_coverage.py) compares the raw counts for lines and branches separately. The project requires at least 98% of executable Python lines. Its branch count is reported for comparison. The `gpu_utilizer/slurm` package requires 100% of lines and branches in the Python 3.11 CPU suite. The standalone Slurm workflow measures its own coverage across the installed client and agent processes, including failure scenarios. Its results are independent of the contract tests that simulate Slurm commands.

To check Slurm locally from the repository root in Bash, use an environment with the `dev` and `coverage` groups. The subshell keeps the branch option local to this run. Use separate data files for line-only and branch measurements.

```bash
(
  set -euo pipefail
  export GPU_UTILIZER_COVERAGE_BRANCH=true COVERAGE_RCFILE="$PWD/pyproject.toml"
  export COVERAGE_FILE="$(mktemp -d)/.coverage"
  uv run --no-sync python -m coverage run -m pytest -q tests/test_slurm.py tests/test_slurm_lease.py
  uv run --no-sync python -m coverage combine
  uv run --no-sync python -m coverage json --include='gpu_utilizer/slurm/*' --fail-under=0 -o - |
    uv run --no-sync python -m scripts.check_coverage --slurm-only
)
```

The disposable cluster must exercise 100% of Slurm lines and branch outcomes independently of the unit suite. This includes fault injection at the CLI, OS and GPU discovery boundaries, with simulated MIG identities. Process data is combined inside the container. Only the test log and coverage summary persist in CI.

### Historical line coverage

The December 30, 2026 badge reports **100% line coverage** across Windows and Linux (18,101 of 18,101 measured Python statements). The Windows suite with CPython 3.11.14, Redis 8.12.2, PyTorch 2.16.0 and an RTX 3070 passed 1,903 tests. The four skips require POSIX locks, a second physical GPU or a second GPU host.

Coverage.py 7.18.1 tracks subprocesses and excludes generated `jobs_pb2.py` and `jobs_pb2_grpc.py` files. It skipped three unreadable subprocess files in the Linux run. The two input databases and the combined database passed SQLite integrity checks.

For a full CUDA run, set the variables above and replace the final pytest command with this block. For CPU coverage, keep PyTorch installed and use a dedicated test Redis database. In a fresh shell set `$env:CUDA_VISIBLE_DEVICES = "-1"`, leave the load and GPU opt-ins unset and add `-m "not gpu"` after `pytest`. CPU tests use real PyTorch tensors and simulated CUDA events to check transfer ordering. Measuring overlap on hardware requires a separate CUDA run.

```powershell
uv sync --locked --group coverage --extra pytorch --extra aws --extra gcp --extra kubernetes
if ($LASTEXITCODE) { throw "uv sync failed" }
$dir = Join-Path $PWD ".bench-cache/coverage-$([guid]::NewGuid())"
New-Item -ItemType Directory -Path $dir | Out-Null
$env:COVERAGE_RCFILE = Join-Path $PWD "pyproject.toml"
$env:COVERAGE_FILE = Join-Path $dir ".coverage"
uv run --no-sync python -m coverage run -m pytest -q -rs
if ($LASTEXITCODE) { throw "pytest failed" }
uv run --no-sync python -m coverage combine
if ($LASTEXITCODE) { throw "coverage combine failed" }
uv run --no-sync python -m coverage report --show-missing
if ($LASTEXITCODE) { throw "coverage check failed" }
```

### Combining Windows and Linux

After moving the Windows memory probe inside the platform check, the Linux CPU suite and a focused Windows run with CUDA and load tests (404 passed, 4 skipped) covered **18,101 of 18,101 statements**. The comparison verified identical Python files and `pyproject.toml` on both platforms. The earlier full Windows run is listed separately.

Run both suites against the **same source and tests**, from the repository root. Keep each run's `.coverage` file after its local `coverage combine` step. Copy the files into `.bench-cache/windows.coverage` and `.bench-cache/linux.coverage` in one checkout with the coverage group installed. Coverage.py uses relative paths to match the files.

Windows exercises CUDA on an RTX 3070 and the Windows file lock. The [Linux run](#linux-cpu-check) exercises `fcntl.flock` and registration of the local queue's fork handler. Check the combined report for **zero missing lines**. The CPU-only CI job keeps its own 98% floor. This report covers Python statements in `gpu_utilizer`. It does not measure branch coverage, Lua statements, JavaScript or the number of supported hardware configurations.

```bash
uv run --no-sync python -m coverage combine --keep --data-file=.bench-cache/combined.coverage .bench-cache/windows.coverage .bench-cache/linux.coverage
uv run --no-sync python -m coverage report --data-file=.bench-cache/combined.coverage --show-missing --fail-under=100
```

Run `python -m scripts.cluster_recovery` to start a private Redis, save an RDB, restart the server and verify rejection of duplicate and stale results. A connection warning is expected during the restart.

The Windows x64 wheels loaded five mypyc modules on CPython 3.11.14 and 3.14.11, with CinderX enabled on 3.14. Each wheel passed 391 focused tests covering cluster management, placement, forecasting, accounting, consolidation, agent registration and batching. Physical MIG, MPS on Linux, H100/A100, multiple physical hosts and live cloud operations still require separate validation.

## Dedicated host test

Use two idle physical NVIDIA cards at indices 0 and 1 with at least 2 GiB free on each, NVML, CUDA-enabled PyTorch with device UUID support and a dedicated Redis server. Each run uses a unique namespace and removes only its own records. Device leases are shared across agents on the same Redis server. Keep other applications off both GPUs.

This Linux example assumes unrestricted device visibility and no MIG partitions.

```bash
uv sync --locked --extra pytorch
GPU_UTILIZER_TEST_REDIS_URL=redis://127.0.0.1:6379/14 \
GPU_UTILIZER_TEST_MULTI_GPU=1 \
  .venv/bin/python -m pytest -q -rs tests/test_multi_gpu.py
```

The test first checks physical devices through NVML. pytest reports why it skipped a run if fewer than two devices qualify, `CUDA_VISIBLE_DEVICES` is set or MIG is enabled. Two processes multiply matrices on CUDA. The test verifies results and checks device UUIDs against assignments. Another job must complete on the second card after the first card finishes. Look for `1 passed`. A `skipped` result gives no evidence about two-GPU execution.

## Linux CPU check

The isolated Docker container ran CPython 3.11.18, PyTorch 2.15.0+cpu and Redis 7.0.15. It passed 1,877 tests, skipped 16 and excluded 14 marked `gpu`. Coverage.py recorded 18,069 of 18,101 lines (**99.82%**). Both POSIX weight lease tests ran, including eviction between opening a file and acquiring its lock.

The image adapter needed Pillow and torchvision. A follow-up with both installed passed 145 tests, including the image adapter. Only the Windows loader lock was skipped. The commands below include these dependencies.

To reproduce the test selection, use Linux with `redis-server` on `PATH` and a dedicated Redis test database. The load tests start their own disposable processes. Leave CUDA and multi-GPU opt-ins unset. Use a fresh Python 3.11 environment. The offline container had dependencies staged in advance.

```bash
uv sync --locked --extra monitoring --extra aws --extra gcp --extra kubernetes --group coverage
uv pip install --torch-backend=cpu "torch==2.15.0" "torchvision==0.29.2" "pillow==13.0.0"
export CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=1
export COVERAGE_RCFILE="$PWD/pyproject.toml"
export COVERAGE_FILE="$(mktemp -d)/.coverage"
GPU_UTILIZER_TEST_LOAD=1 GPU_UTILIZER_TEST_REDIS_URL=redis://127.0.0.1:6379/14 \
  AWS_EC2_METADATA_DISABLED=true uv run --no-sync python -B -m coverage run -m pytest -q -rs -m "not gpu"
uv run --no-sync python -B -m coverage combine
uv run --no-sync python -B -m coverage report --show-missing
```
