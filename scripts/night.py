"""Supervise the four-model replay. Use the same offline interpreter throughout."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import platform
import re
import shutil
import statistics
import subprocess
import sys
import time
import zipfile
from datetime import datetime
from pathlib import Path

from scripts.night_data import (
    CANDIDATES,
    LIMITS,
    SEEDS,
    append,
    dump,
    mode,
    raw,
    read,
    trace,
)

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / ".bench-cache"
OUTPUT = CACHE / "night"
OPTIONAL = [CACHE / "extra-models", CACHE / "queue-comparison/packages"]
EXE = sys.executable
if os.name == "nt":
    for loc in OPTIONAL:
        if loc.is_dir():
            sys.path.append(str(loc))


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT)


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def key(data):
    return hashlib.sha256(
        json.dumps(data, sort_keys=True, default=str).encode()
    ).hexdigest()


def times():
    return dict(start=time.time(), monotonic=time.monotonic())


def sources():
    files = {}
    for path in git("ls-files", "-co", "--exclude-standard", "-z").decode().split("\0"):
        p = ROOT / path
        if (
            not path
            or not p.is_file()
            or path.startswith(
                (
                    "scripts/night_report",
                    "scripts/night_series",
                    "scripts/night_checks",
                    "tests/test_night",
                )
            )
        ):
            continue
        if path.split("/")[0] in (
            "gpu_utilizer",
            "tests",
            "scripts",
            "examples",
            "pyproject.toml",
            "uv.lock",
            ".github",
            "docs",
        ) and p.suffix in (
            ".py",
            ".proto",
            ".pyi",
            ".toml",
            ".lock",
            ".js",
            ".css",
            ".html",
            ".json",
            ".md",
            ".yml",
        ):
            files[path] = sha(p)
    return files


def environment():
    import importlib.metadata as md

    import psutil  # ty: ignore[import-not-found]  # Optional standalone benchmark dependency.
    import pynvml as nv

    import gpu_utilizer
    from gpu_utilizer._native import native_modules
    from gpu_utilizer.acceleration import cinderx_status

    nv.nvmlInit()
    gpu = nv.nvmlDeviceGetHandleByIndex(0)
    cpu = platform.processor()
    if os.name == "nt":
        import winreg

        with winreg.OpenKey(
            winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
        ) as h:
            cpu = winreg.QueryValueEx(h, "ProcessorNameString")[0].strip()
    assert Path(gpu_utilizer.__file__).resolve().parent == ROOT / "gpu_utilizer"
    import inspect

    from gpu_utilizer.core.scheduler import GPUScheduler

    assert "placement_mode" in inspect.signature(GPUScheduler).parameters
    return dict(
        python=platform.python_version(),
        exe=EXE,
        os=platform.platform(),
        cpu=cpu,
        cores=psutil.cpu_count(False),
        logical=psutil.cpu_count(),
        ram=psutil.virtual_memory().total,
        gpu=nv.nvmlDeviceGetName(gpu),
        driver=nv.nvmlSystemGetDriverVersion(),
        bytes=nv.nvmlDeviceGetMemoryInfo(gpu).total,
        packages={d.name: d.version for d in md.distributions() if d.name},
        source=gpu_utilizer.__file__,
        native=native_modules(),
        jit=cinderx_status(),
        version=gpu_utilizer.__version__,
        accelerator="eager FP16, no compile, no CUDA graphs",
        affinity=psutil.Process().cpu_affinity(),
    )


def assets():
    out = {"mix.json": sha(CACHE / "mix.json")}
    mix = read(CACHE / "mix.json")
    assert mix == read(ROOT / "examples/load-mix.json")
    for item in mix:
        f = Path(item["input"])
        out[str(f.as_posix())] = sha(CACHE / f)
        for p in (CACHE / item["weights"]).rglob("*"):
            if p.is_file() and p.suffix in (
                ".py",
                ".json",
                ".safetensors",
                ".pth",
                ".txt",
                ".model",
                ".bin",
                ".yaml",
                ".wav",
            ):
                out[p.relative_to(CACHE).as_posix()] = sha(p)
    assert (
        out["realesrgan/RealESRGAN_x4plus.pth"]
        == "4fa0d38905f75ac06eb49a7951b426670021be3018265fd191d2125df9d682f1"
    )
    return out


def private(out):
    return CACHE / "night-private" / out.name


def env_for(out, cfg):
    home = private(out)
    (home / "tmp").mkdir(exist_ok=True, parents=True)
    env = dict(os.environ)
    from scripts.load_redis import executable

    env["PATH"] = (
        str(Path(executable()).resolve().parent) + os.pathsep + env.get("PATH", "")
    )
    for k in (
        "REDIS_URL",
        "MODEL_WARMUP",
        "SLO_POLICIES",
        "API_KEY",
        "COVERAGE_FILE",
        "COVERAGE_RCFILE",
        "COVERAGE_PROCESS_START",
        "CUDA_VISIBLE_DEVICES",
        "GPU_UTIL_URL",
        "GPU_UTILIZER_TEST_REDIS_URL",
        "NIGHT_CFG",
        "WORKER_CPU_THREADS",
    ):
        env.pop(k, None)
    dirs = [ROOT, *OPTIONAL]
    if cfg.get("old"):
        dirs.insert(0, home / "base")
    env.update(
        PYTHONPATH=os.pathsep.join(map(str, dirs)),
        PYTHONUTF8="1",
        PYTHONDONTWRITEBYTECODE="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        TOKENIZERS_PARALLELISM="false",
        GPU_UTILIZER_CINDERX="off",
        GPU_BENCH_TRUST_LOCAL_CODE="1",
        HF_HUB_OFFLINE="1",
        HF_HUB_DISABLE_PROGRESS_BARS="1",
        HF_HOME=str(home / "hf"),
        HF_MODULES_CACHE=str(home / "mod"),
        TEMP=str(home / "tmp"),
        TMP=str(home / "tmp"),
        AWS_EC2_METADATA_DISABLED="true",
        NIGHT_PRIVATE=str(home),
        NIGHT_CFG=json.dumps(cfg),
    )
    return env


def limited(out, args, budget, cfg=None, log=None, observe=None):
    """External watchdog. Track child PIDs by identity, including test Redis."""
    import psutil  # ty: ignore[import-not-found]  # Optional standalone benchmark dependency.

    if budget < 1 or (out / "STOP").exists():
        raise TimeoutError("Stopped by deadline or STOP")
    until = time.monotonic() + budget
    env = env_for(out, cfg or {})
    path = private(out)
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    seen = set()
    with (path / "latest.log").open("wb") as stream:
        child = subprocess.Popen(
            [EXE, "-B", "-u", "-X", "utf8", *args],
            cwd=path,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=stream,
            stderr=subprocess.STDOUT,
            creationflags=flags,
        )
        main = psutil.Process(child.pid)
        try:
            while child.poll() is None:
                try:
                    seen.update(main.children(recursive=True))
                except psutil.NoSuchProcess:
                    break
                if (out / "STOP").exists() or time.monotonic() >= until:
                    raise TimeoutError("STOP requested or child deadline reached")
                if (
                    observe
                    and observe.exists()
                    and time.time() - observe.stat().st_mtime > 165
                ):
                    raise TimeoutError("Child heartbeat stopped")
                try:
                    child.wait(timeout=0.8)
                except subprocess.TimeoutExpired:
                    pass
            rc = child.wait(timeout=5)
        finally:
            if child.poll() is None:
                try:
                    seen.update(main.children(recursive=True))
                except psutil.NoSuchProcess:
                    pass
                child.kill()
                child.wait(timeout=8)
            for proc in seen:
                try:
                    if proc.is_running():
                        proc.kill()
                except psutil.NoSuchProcess:
                    pass
    if rc != 0:
        data = (path / "latest.log").read_text(encoding="utf-8", errors="replace")
        # No model outputs, command lines or Redis credentials in public results.
        lines = [
            item[:180]
            for item in data.splitlines()
            if re.search(r"^\w*(?:Error|Exception):", item)
        ]
        detail = (
            re.sub(r"(?i)redis(s)?://[^ ]+", "<private>", lines[-1])
            if lines
            else "process failure"
        )
        if log:
            dump(log, dict(exit=rc, kind=detail.partition(":")[0]))
        raise RuntimeError(f"Exit {rc} {detail}")


def workload(group, flow, seconds, cfg, seed=1337, **options):
    return dict(group=group, flow=flow, seconds=seconds, seed=seed, cfg=cfg, **options)


def register_trace(out, s):
    data = {
        k: v
        for k, v in s.items()
        if k not in ("cfg", "id", "trace", "drain", "window", "trial_s")
    }
    ident = key(data)[:24]
    f = out / "traces" / (ident + ".jsonl.gz")
    if not f.exists():
        tmp = f.with_suffix(".partial")
        raw(tmp, trace(s))
        os.replace(tmp, f)
    s["trace"] = ident
    return sha(f)


def matrix(g, window, rate):
    all_runs = []
    for i, seed in enumerate(SEEDS):
        letters = ("AFCDGBE", "DBGFEAC", "EGBCADF")[i]
        for j, letter in enumerate(letters):
            for flow in ("sat", "open") if (i + j) % 2 == 0 else ("open", "sat"):
                all_runs.append(
                    workload(
                        "matrix",
                        flow,
                        120 if flow == "sat" else 90,
                        g if letter == "G" else mode(letter),
                        seed,
                        window=window,
                        rate=rate if flow == "open" else 0,
                    )
                )
    return all_runs


def ident(s):
    return f"{s['group']}-{s['cfg']['letter']}-{s['flow']}-{s['seed']}-{key(s)[:9]}"


def begin(out):
    out.mkdir(exist_ok=False, parents=True)
    t = times()
    dump(
        out / "clock.json",
        dict(
            **t,
            run_id=out.name,
            soak=t["start"] + 505 * 60,
            report=t["start"] + 575 * 60,
            deadline=t["start"] + 600 * 60,
        ),
    )


def base_tree(out):
    old = private(out) / "base"
    obj = git("rev-parse", "v0.3.0b1^{commit}").decode().strip()
    z = zipfile.ZipFile(io.BytesIO(git("archive", "--format=zip", obj, "gpu_utilizer")))
    if not old.exists():
        z.extractall(old)
    for name in z.namelist():
        if not name.endswith("/"):
            assert (old / name).read_bytes() == z.read(name)
    return obj


def age(clock):
    wall = time.time() - clock["start"]
    delta = time.monotonic() - clock["monotonic"]
    if delta < 0 or abs(delta - wall) > 60:
        return max(delta, wall)
    return delta


def check_ref(out):
    d = private(out)
    return {
        f.name: sha(f)
        for f in [
            d / "reference.json",
            d / "asr.json",
            *[d / f"ref{k}.npy" for k in (1, 2, 3)],
        ]
    }


def manifest(out):
    import psutil  # ty: ignore[import-not-found]  # Optional standalone benchmark dependency.

    from scripts.load_redis import executable
    from scripts.night_models import SHAPES

    cur = environment()
    current = sources()
    inp = assets()
    old = base_tree(out)
    assert shutil.disk_usage(out).free > 5 * 1024**3
    clock = read(out / "clock.json")
    redis = Path(executable()).resolve()
    now = dict(
        sha=git("rev-parse", "HEAD").decode().strip(),
        old_sha=old,
        source_sha256=current,
        files=inp,
        environment=cur,
        redis_sha256=sha(redis),
        clock=clock,
        limits=LIMITS,
        seeds=SEEDS,
        criteria=dict(
            slo=[2, 3, 10],
            target=0.95,
            reject=0.01,
            queue_slope="max(.1,3% planned RPS)",
            generator="miss or p95 > max(25 ms, half interarrival)",
        ),
    )
    p = out / "manifest.json"
    if p.exists():
        prior = read(p)
        for k, v in now.items():
            if key(v) != key(prior[k]):
                raise RuntimeError("Resume mismatch: " + k)
        if prior["controls"] != check_ref(out):
            raise ValueError("Reference content mismatch")
        return prior
    if not (private(out) / "reference.json").is_file():
        limited(out, ["-m", "scripts.night_models"], min(240, 30300 - age(clock)))
    ref = read(private(out) / "reference.json")
    changed = git("diff", "HEAD", "--name-only", "-z").decode().split("\0") + git(
        "ls-files", "-o", "--exclude-standard", "-z"
    ).decode().split("\0")
    dirty = {s: current.get(s) for s in changed if s in current}
    pairs = {}
    for f in ("load-mixed.json", "load-soak.json"):
        old_data = read(ROOT / "docs" / f)
        pairs[f] = dict(
            python=old_data["python"],
            hardware=old_data["gpu"],
            input_match={
                x["model"]: inp[x["input"]] == old_data["input_sha256"][x["model"]]
                if x["model"] in old_data.get("input_sha256", {})
                else None
                for x in read(CACHE / "mix.json")
            },
        )
    meta = private(out) / "cuda.json"
    limited(
        out,
        [
            "-c",
            "import json,torch,sys; assert torch.ones(1, device='cuda').item()==1; json.dump(dict(cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version()),open(sys.argv[1],'w'))",
            str(meta),
        ],
        50,
    )
    now.update(
        run_id=out.name,
        branch=git("branch", "--show-current").decode().strip(),
        dirty=bool(changed[:-2]),
        changed=dirty,
        fingerprint=key(current),
        reference=ref,
        slo_p95_ms=[r["p95"] for r in ref],
        controls=check_ref(out),
        hardware_reference=pairs,
        version="0.4.0 development",
        shape=SHAPES,
        plan_minutes=[40, 100, 45, 50, 35, 25, 40, 50, 45, 15, 70, 25],
        idle_sha256=sha(out / "idle.jsonl") if (out / "idle.jsonl").exists() else None,
        available_disk=shutil.disk_usage(out).free,
        free_ram=psutil.virtual_memory().available,
        **read(meta),
        background_cpu_pct=psutil.cpu_percent(0.35),
        background_processes=len(psutil.pids()),
        models="Local fixed inputs plus mirrored image, cropped WAV and seed 74 controls. No result cache.",
        redis=subprocess.check_output(
            [str(redis), "--version"], text=True, timeout=10
        ).strip(),
        candidate_grid=CANDIDATES,
        options={
            "OpenMP": 1,
            "MKL": 1,
            "torch_intra": 1,
            "gpu_task.prefetch": "0..4, auto 0..4",
            "scope": "user/project",
            "gpu_task.microbatch_size": "fixed per model",
            "async_buffer": 2048,
            "poll_s": 0.38,
        },
        actual="runs/<id>/observed.json and batches.jsonl.gz",
        requested="runs/<id>/plan.json",
    )
    dump(p, now)
    return now


class Supervisor:
    def __init__(self, out):
        self.out = out
        for sub in ("traces", "runs", "results"):
            (out / sub).mkdir(exist_ok=True)
        self.m = manifest(out)
        self.clock = self.m["clock"]
        self.checkpoint = out / "checkpoint.json"
        self.completed = read(self.checkpoint) if self.checkpoint.exists() else {}
        self.overheads = []
        self.begin = time.monotonic()
        self.start_age = self.elapsed()
        self.costs = []
        self.stage = ""

    def elapsed(self):
        return age(self.clock)

    def remaining(self, cut=505):
        return 60 * cut - self.elapsed()

    def log(self, kind, **data):
        entry = dict(t=time.time(), elapsed=self.elapsed(), event=kind, **data)
        append(self.out / "timeline.jsonl", entry)
        if kind in {"error", "skip", "invalid", "stop"}:
            append(self.out / "exceptions.jsonl", entry)
        print(datetime.now().isoformat(timespec="seconds"), kind, data, flush=True)

    def prepare(self, specs):
        order = []
        for s in specs:
            s = s.copy()
            s["id"] = ident(s)
            h = register_trace(self.out, s)
            order.append(dict(plan=s, sha=h))
        return order

    def one(self, spec, cut=505):
        from scripts.night_analysis import summarize

        s = spec["plan"]
        uid = s["id"]
        target = self.out / "results" / (uid + ".json")
        if uid in self.completed:
            r = self.completed[uid]
            if (
                any(sha(self.out / "runs" / uid / f) != h for f, h in r["raw"].items())
                or r["trace"] != spec["sha"]
                or sha(target) != r["sha"]
                or r["fingerprint"] != self.m["fingerprint"]
            ):
                raise RuntimeError("Invalid checkpoint " + uid)
            return read(target)
        if (self.out / "STOP").exists():
            raise InterruptedError("STOP")
        d = s["seconds"]
        budget = min(self.remaining(cut) - 4, d + 120 + s.get("drain", 210))
        if budget < d + 35:
            self.log("skip", id=uid, reason="reserve")
            return None
        run = self.out / "runs" / uid
        if run.exists():
            prior = run.with_name(uid + ".interrupted-" + str(time.time_ns()))
            run.rename(prior)
            self.log("invalid", id=uid, reason="Unfinished trial kept separately")
        run.mkdir()
        dump(run / "plan.json", s)
        start = time.monotonic()
        self.log("starting", id=uid, budget_s=round(budget))
        try:
            limited(
                self.out,
                ["-m", "scripts.night_runner", str(run), str(budget)],
                budget,
                s["cfg"],
                run / "error.json",
                run / "samples.jsonl",
            )
            a = summarize(run, self.m["slo_p95_ms"])
        except Exception as exc:
            self.log("error", id=uid, reason=type(exc).__name__)
            if (self.out / "STOP").exists():
                raise InterruptedError("STOP") from exc
            raise
        a.update(real_seconds=time.monotonic() - start)
        dump(target, a)
        self.completed[uid] = dict(
            sha=sha(target),
            trace=spec["sha"],
            fingerprint=self.m["fingerprint"],
            raw={
                p.name: sha(p)
                for p in run.iterdir()
                if p.is_file() and p.name != "stacks.txt"
            },
        )
        dump(self.checkpoint, self.completed)
        self.overheads.append(a["real_seconds"] - d)
        if not a["usable"] or a["invalid"] or a["failed"]:
            self.log(
                "invalid",
                id=uid,
                failed=a["failed"],
                invalid=a["invalid"],
                usable=a["usable"],
                generator=a["driver_limited"],
            )
        self.log(
            "completed",
            id=uid,
            valid=a["valid"],
            tps=round(a["throughput"], 3),
            goodput=a["goodput"],
            peak_MB=round(a["device"]["mb"]["max"] or 0),
        )
        return a

    def series(self, name, specs, cut=505):
        order = self.prepare(specs)
        dump(self.out / ("schedule-" + name + ".json"), order)
        rows = []
        for item in order:
            try:
                r = self.one(item, cut)
            except (TimeoutError, RuntimeError) as err:
                if (
                    isinstance(err, InterruptedError)
                    or "checkpoint" in str(err)
                    or "Temperature" in str(err)
                ):
                    raise
                if name in ("smoke", "window", "pilot", "capacity", "larger"):
                    raise
                self.log(
                    "skip",
                    id=item["plan"]["id"],
                    reason="Child failed or timed out, see exceptions",
                )
                continue
            if r:
                rows.append(r)
        overhead = statistics.median(self.overheads) if self.overheads else 25
        self.log(
            "series",
            name=name,
            count=len(rows),
            median_overhead_s=round(overhead, 2),
            reserve_s=round(self.remaining()),
            projected_matrix_min=round((4410 + 42 * overhead) / 60, 2),
            projected_remaining_min=round(
                (
                    max(0, 540 * 60 - self.elapsed())
                    + max(0, overhead - 25) * max(0, 140 - len(self.completed))
                )
                / 60,
                1,
            ),
        )
        return rows

    def calibrate(self):
        frozen = self.out / "calibration.json"
        if frozen.exists():
            return read(frozen)
        short = self.series(
            "window",
            [
                workload("window", "sat", 22, mode("E"), 711, window=w)
                for w in (4, 8, 16, 32, 64)
            ],
        )
        if any(not a["usable"] or a["invalid"] for a in short):
            raise RuntimeError("Bad calibration")
        high = max(a["throughput"] for a in short)
        windows = [4, 8, 16, 32, 64]
        idx = next(i for i, a in enumerate(short) if a["throughput"] >= high * 0.95)
        window = windows[idx]
        if idx == 4:
            extra = self.series(
                "larger", [workload("window", "sat", 22, mode("E"), 711, window=96)]
            )[0]
            if extra["throughput"] > high * 1.05:
                self.log(
                    "invalid", id="plateau", reason="No plateau before safety cap 96"
                )
        pilot = self.series(
            "pilot",
            [
                workload("pilot", "sat", 30, mode(item), 719, window=window)
                for item in "AFBCD" + "E"
            ],
        )
        rate = round(0.77 * min(a["throughput"] for a in pilot), 4)
        if rate <= 0:
            raise RuntimeError("No valid pilot rate")
        candidates = [mode("G", c) for c in CANDIDATES]
        trials = self.series(
            "search",
            [workload("search", "open", 30, cfg, 887, rate=rate) for cfg in candidates],
        )

        def pick(rows):
            ok = [
                a
                for a in rows
                if a["usable"] and a["invalid"] == 0 and a["failed"] == 0
            ]
            return sorted(
                ok,
                key=lambda a: (
                    -a["goodput"],
                    a["latency"]["p95"],
                    a["device"]["mb"]["max"],
                ),
            )

        best = pick(trials)
        if not best:
            raise RuntimeError("No validated G available")
        winners = [
            read(self.out / "runs" / r["id"] / "plan.json")["cfg"] for r in best[:2]
        ]
        final = self.series(
            "finalists",
            [workload("finalists", "open", 40, c, 891, rate=rate) for c in winners],
        )
        best = pick(final)[0]
        g = read(self.out / "runs" / best["id"] / "plan.json")["cfg"]
        cap = self.series(
            "capacity", [workload("pilot", "sat", 40, g, 719, window=window)]
        )[0]
        pilot.append(cap)
        rates = {r["letter"]: r["throughput"] for r in pilot}
        final_rate = round(0.77 * min(rates.values()), 4)
        info = dict(
            g=g,
            chosen=best["id"],
            pilot=rates,
            open_rate=final_rate,
            rate_for_search=rate,
            window=window,
            near=min(rates["F"], rates["G"]),
            frozen_at=time.time(),
            slo=self.m["slo_p95_ms"],
            selection="Separate Poisson trace. Timely correct/s, then p95 and VRAM. No main results used.",
        )
        dump(frozen, info)
        self.log("frozen", **info)
        return info


def lock_run(lock):
    if os.name == "nt":
        import msvcrt

        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
    else:
        import fcntl

        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", default=datetime.now().strftime("%Y%m%d-%H%M%S"))
    parser.add_argument(
        "--stage",
        choices=["dry", "smoke", "calibrate", "full", "report"],
        default="full",
    )
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", args.run_id):
        parser.error("Invalid run id")
    out = OUTPUT / args.run_id
    if args.stage == "dry":
        trial = matrix(mode("G", CANDIDATES[0]), 16, 5)
        assert len({ident(s) for s in trial}) == 42
        assert len({r["user"] for r in trace(trial[0])[:1000]}) == 1000
        print("42 windows,", sum(s["seconds"] for s in trial), "seconds. No GPU work.")
        return
    if args.stage == "report":
        from scripts.night_report import generate

        generate(out)
        return
    if args.resume:
        if not (out / "clock.json").is_file():
            parser.error("Missing original clock")
    else:
        begin(out)
    with (out / "lock").open("a+b") as lock:
        lock_run(lock)
        stop = out / "STOP"
        if stop.exists() and args.resume:
            stop.rename(out / f"stop-{time.time_ns()}.txt")
        if age(read(out / "clock.json")) >= 575 * 60:
            parser.error("Measurement budget expired")
        sv = Supervisor(out)
        sv.log("controller", pid=os.getpid(), stage=args.stage, resume=args.resume)
        try:
            if args.stage in ("smoke", "full", "calibrate"):
                sv.series(
                    "smoke", [workload("smoke", "open", 8, mode("A"), 132, rate=4)]
                )
                if args.stage == "smoke":
                    return
            cal = sv.calibrate()
            if args.stage == "full":
                plan = out / "extensions.json"
                hashes = {
                    p: sha(ROOT / "scripts" / p)
                    for p in ("night_series.py", "night_checks.py")
                }
                if plan.exists() and read(plan) != hashes:
                    raise RuntimeError("Series changed")
                dump(plan, hashes)
                from scripts.night_series import measure

                measure(sv, cal)
                if sv.remaining(600) > 60:
                    limited(
                        out,
                        [
                            "-m",
                            "scripts.night",
                            "--stage",
                            "report",
                            "--run-id",
                            out.name,
                        ],
                        sv.remaining(600) - 25,
                    )
                sv.log("finished")
        except (KeyboardInterrupt, InterruptedError):
            sv.log("stop", reason="Manual interruption")
            raise SystemExit(130) from None


if __name__ == "__main__":
    main()
