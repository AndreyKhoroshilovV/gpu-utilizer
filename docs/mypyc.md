# CPU microbenchmarks with mypyc

[Русский](mypyc.ru.md)

To build an installable package, see [native wheels with mypyc and CinderX](native.md). This guide describes a standalone microbenchmark.

The [benchmark](../scripts/benchmark_mypyc.py) runs the same scheduler computations in CPython and a mypyc extension. You need the source tree, Python headers and a C compiler. Windows testing used MSVC from Build Tools 2022 and the Windows SDK. No Redis or GPU is required.

Run from the repository root in an isolated uv environment.

```shell
uv run --isolated --locked --group mypyc python -m scripts.benchmark_mypyc --rounds 12 --output mypyc.json
```

Omit `--output mypyc.json` for terminal output only. The `mypyc` group installs build tools into the temporary environment. A child process builds and imports the extension in a temporary directory, removed at exit. Installed modules remain intact. The benchmark stops if it detects a compiled package so the baseline stays pure Python.

## Reading the results

The benchmark compiles the source of `batch_key`, `batch_groups`, `_fit` and the `tuning` module together. Before timing it compares results and job order within batches. Any mismatch aborts the run.

Each pair runs both implementations repeatedly on identical inputs. The order alternates, so use an even number of pairs. The table shows the median of mean times per call in microseconds. Positive `saved_us` means less time per call. JSON includes per-round means, Python and mypy versions, platform and repetitions.

[Per-round measurements](benchmark-mypyc.json) used Windows x64, CPython 3.11.14 and mypy 2.5.0. Each scenario ran 12 pairs after warmup. The grouping rows used the scheduler method in this run. Run the command above to measure `admission.batch_groups` locally.

| Computation | CPython, µs | mypyc, µs |
| --- | ---: | ---: |
| [Compatibility key](../gpu_utilizer/core/admission.py) for one job | 0.90 | 0.84 |
| [Group](../gpu_utilizer/core/admission.py) one job | 1.54 | 1.50 |
| Group 16 jobs | 23.00 | 21.39 |
| Group 64 jobs | 95.40 | 84.30 |
| [Predict duration](../gpu_utilizer/core/prediction.py) from 64 observations | 8.88 | 6.16 |
| Predict peak memory from 64 observations | 8.52 | 4.99 |
| [Tune worker count](../gpu_utilizer/core/tuning.py) from 64 batch completions | 74.20 | 48.53 |

Grouping includes key computation. The last row covers growing the pool from one to four workers and shrinking it to three. These synthetic inputs exclude networking, queueing, IPC and model execution. A separate benchmark measures [client latency](latency.md).
