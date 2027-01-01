# GPU Utilizer 0.4.0 implementation plan

[Русский](plan-0.4.ru.md)

| Phase | Existing implementation | Work and check | State |
| --- | --- | --- | --- |
| 1 | Python SDK, local queue, HTTP and gRPC, Redis leases, scoped access, 708 passing tests | Preserve the working tree, extend optional task and result fields and run protocol tests | Protocol and SDK regression tests passed |
| 2 | Per-agent admission, global fenced jobs, local pricing and warm models | Add expiring snapshots, distributed ranking, bounded fallback, authority checks, diagnostics and remote drain | Two schedulers on Redis passed, multi-host pending hardware |
| 3 | Handler and owner limits, shared batches, agent totals | Add identity bindings, artifact ownership, durable usage, reservation and reconciliation | Ledger, short warmup intervals, nested artifact references, retention and access tests passed |
| 4 | Priority, fair share, deadlines, preemption, measured profiles | Add server policies, job objectives, risk-aware decisions and observed compliance | Policies, committed rejections, stale attempts, mixed deadlines and SLO windows tested |
| 5 | Parallel preparation and bounded prefetch | Tune CPU use against a measured baseline, share budgets on each host and persist selected settings | Separate decoding, ordered buffer limits, CUDA transfer failures, host budgets, probes and rollback tested |
| 6 | Warmup for queued jobs | Add arrival history, known scheduled jobs, forecasts, errors and proactive capacity | Redis history, partial intervals, recurring capacity and per-worker warmup feedback tested |
| 7 | Autoscaling processes and draining a GPU | Plan safe consolidation and rollback with reserve capacity | Simulated 8-to-3 consolidation, recovery from zero and rollback tested |
| 8 | Static devices | Add isolated, opt-in provider integrations with default dry-run and recovery | SDK contract tests passed, live cloud excluded |
| 9 | Existing management API, SDK, CLI and translated dashboard | Connect controls, observability and views | [Typed SDK and OpenAPI](cluster-api.md), gRPC, CLI, dashboard and trace checks passed |
| 10 | CUDA, Redis, queue and model benchmarks, native builds | Exercise failure paths, simulate scale with real Redis, compare single-agent performance, document deployment and recovery | [Windows CUDA and Linux CPU tests](ci.md#code-coverage) covered all Python statements in the package. Two physical GPU configurations remain unverified. Both native wheels passed their focused checks. [The single-agent comparison](scale.md#latest-run-with-batch-reservations) measured +4.09% for single-agent CPU echo in default mode |

See [test setup and remaining hardware checks](ci.md).
