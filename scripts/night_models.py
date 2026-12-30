"""FP16 benchmark handlers. Keep the four local models and both control variants offline."""

from __future__ import annotations

import hashlib
import inspect
import json
import os
import statistics
import threading
import time
from functools import cache
from pathlib import Path
from typing import Any

from gpu_utilizer import gpu_model, gpu_task
from scripts.external_tasks import _rgb, read_speech

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / ".bench-cache"
MODELS = ("whisper-asr", "birefnet-lite", "realesrgan", "sd-pipe")
SIZES = (512, 256, 128, 256)
SHAPES = (None, (1, 1024, 1024), (3, 512, 768), (64, 64, 3))
# Bounds fixed before calibration. Fraction of the [0,1] signal range.
RMSE = (0, 0.02, 0.012, 0.025)
CFG = json.loads(os.getenv("NIGHT_CFG", "{}"))
MIX = (
    {row["model"]: row for row in json.loads((CACHE / "mix.json").read_text())}
    if (CACHE / "mix.json").exists()
    else {}
)
PREP: dict[str, tuple] = {}
CLOCK = time.perf_counter


def digest(data):
    return hashlib.sha256(data).hexdigest()


@cache
def processor():
    from transformers import AutoProcessor

    return AutoProcessor.from_pretrained(
        str(CACHE / MIX[MODELS[0]]["weights"]), local_files_only=True
    )


def load(k, device=0):
    import torch

    name = MODELS[k]
    root = CACHE / MIX[name]["weights"]
    dst = f"cuda:{device}"
    if k == 0:
        from transformers import WhisperForConditionalGeneration

        processor()
        net = (
            WhisperForConditionalGeneration.from_pretrained(
                str(root),
                local_files_only=True,
                use_safetensors=True,
                dtype=torch.float16,
            )
            .to(dst)
            .eval()
        )
    elif k == 1:
        from transformers import AutoModelForImageSegmentation

        if os.environ.get("GPU_BENCH_TRUST_LOCAL_CODE") != "1":
            raise ValueError("Reviewed local BiRefNet required")
        net = (
            AutoModelForImageSegmentation.from_pretrained(
                str(root),
                trust_remote_code=True,
                local_files_only=True,
                use_safetensors=True,
                dtype=torch.float16,
            )
            .to(dst)
            .eval()
        )
    elif k == 2:
        from spandrel import ModelLoader

        weights = torch.load(
            root / "RealESRGAN_x4plus.pth", map_location="cpu", weights_only=True
        )
        desc = ModelLoader().load_from_state_dict(
            weights.get("params_ema", weights.get("params", weights))
        )
        assert desc.scale == 4 and desc.input_channels == 3
        net = desc.model.to(device=dst, dtype=torch.float16).eval()
    else:
        from diffusers import StableDiffusionPipeline

        net = StableDiffusionPipeline.from_pretrained(
            str(root), local_files_only=True, use_safetensors=True, dtype=torch.float16
        ).to(dst)
        net.set_progress_bar_config(disable=True)
    for module in (net.unet, net.vae, net.text_encoder) if k == 3 else (net,):
        p = next(module.parameters())
        assert p.is_cuda and p.dtype == torch.float16
    return net


def read_input(k, variant):
    import torch

    raw = (CACHE / MIX[MODELS[k]]["input"]).read_bytes()
    if k == 0:
        samples = read_speech(raw)
        if variant:
            samples = samples[: len(samples) // 2]
        return (
            processor()(samples, sampling_rate=16000, return_tensors="pt")
            .input_features[0]
            .half()
        )
    if k == 3:
        obj = json.loads(raw)
        assert obj["steps"] == 4 and obj["seed"] == 73
        return obj["prompt"], 73 + variant
    from PIL import Image, ImageOps
    from torchvision.transforms import functional as f

    img = _rgb(raw)
    assert img.size == (192, 128)
    if variant:
        img = ImageOps.mirror(img)
    if k == 1:
        x = f.to_tensor(img.resize((1024, 1024), Image.Resampling.BILINEAR))
        return f.normalize(x, [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]).to(
            torch.float16
        )
    return f.to_tensor(img).half()


def forward(k, net, x):
    import torch

    with torch.inference_mode():
        if k != 3:
            assert x.is_cuda and x.dtype == torch.float16
        if k == 0:
            tokens = net.generate(x)
            assert tokens.is_cuda
            return tokens
        if k == 1:
            y = net(x)
            return (y[-1] if isinstance(y, (tuple, list)) else y).sigmoid()
        if k == 2:
            y = net(x)
            return torch.where(torch.isfinite(y), y.clamp(0, 1), y)
        generators = [torch.Generator(device="cuda:0").manual_seed(i[1]) for i in x]
        out = net(
            prompt=[i[0] for i in x],
            num_inference_steps=4,
            generator=generators,
            output_type="np",
        )
        return torch.from_numpy(out.images)


def asr_result(row):
    ids = row.tolist()
    tokenizer = processor().tokenizer
    # Whisper uses EOS as padding on some models.
    while ids and ids[-1] == tokenizer.pad_token_id:
        ids.pop()
    text = " ".join(tokenizer.decode(ids, skip_special_tokens=True).casefold().split())
    return dict(
        tokens=len(ids),
        text_hash=digest(text.encode()),
        ids_hash=digest(json.dumps(ids).encode()),
    )


@cache
def reference(k: int, device: str):
    import numpy as np
    import torch

    base = Path(os.environ["NIGHT_PRIVATE"])
    if k == 0:
        return json.loads((base / "asr.json").read_text())
    return torch.from_numpy(np.load(base / f"ref{k}.npy", allow_pickle=False)).to(
        device
    )


def check(k, values, variants):
    import torch

    assert len(variants) == len(values)
    if k == 0:
        refs = reference(0, "cpu")
        return [
            dict(
                valid=(res := asr_result(v)) == refs[u],
                tokens=res["tokens"],
                shape=[res["tokens"]],
            )
            for v, u in zip(values.cpu(), variants, strict=True)
        ]
    assert values.is_cuda or k == 3
    assert tuple(values.shape[1:]) == SHAPES[k]
    refs = reference(k, str(values.device))
    y = values.float()
    # Full content comparison for every result. A NaN or infinity fails this test.
    errors = torch.stack(
        [(y - r).square().flatten(1).mean(1).sqrt() for r in refs], dim=1
    ).tolist()
    return [
        dict(
            shape=SHAPES[k],
            valid=(e[u] <= RMSE[k] and e[u] < e[1 - u]),
            rmse=e[u] if e[u] < 10 else None,
        )
        for e, u in zip(errors, variants, strict=True)
    ]


def prepare(ctx, data):
    t = CLOCK()
    x = read_input(MODELS.index(ctx.task.model), data)
    PREP[ctx.task.task_id] = (t, CLOCK(), threading.get_ident(), data)
    return x


def run_batch(ctx, data):
    import torch

    k = MODELS.index(ctx.task.model)
    model = ctx.model()
    entries = ctx.batch or [ctx]
    if CFG["caps"][k] == 1:
        data = [data] if k == 3 else data.unsqueeze(0)
    times = [PREP.pop(c.task.task_id) for c in entries]
    start = CLOCK()
    y = forward(k, model, data)
    end = CLOCK()
    rows = check(k, y, [t[3] for t in times])
    finish = CLOCK()
    for c, info, row in zip(entries, times, rows, strict=True):
        row.update(
            uid=c.task.user_id,
            team=c.task.team_id,
            project=c.task.project_id,
            model=k,
            task=c.task.task_id,
            job=c.job_id,
            variant=info[3],
            prep=info[:3],
            compute=[start, end, finish],
            micro=len(entries),
            pid=os.getpid(),
            allocated=torch.cuda.max_memory_allocated() // 1048576,
            reserved=torch.cuda.max_memory_reserved() // 1048576,
            threads=torch.get_num_threads(),
        )
    return rows if CFG["caps"][k] > 1 else rows[0]


def register(k):
    def loader(ctx):
        return load(k, ctx.device)

    gpu_model(MODELS[k], memory_mb=SIZES[k])(loader)

    def handler(ctx, batch):
        return run_batch(ctx, batch)

    opts: dict[str, Any] = dict(
        max_batch_size=CFG["caps"][k],
        max_batch_wait_ms=CFG["wait"][k],
        prepare=prepare,
        transfer=k != 3,
        microbatch_size=CFG["micro"][k],
        model_memory_mb=SIZES[k],
        warmup=True,
    )
    if "batch_isolation" in inspect.signature(gpu_task).parameters:
        opts.update(
            prepare_workers=CFG["cpu"],
            prefetch=CFG["depth"],
            batch_isolation=CFG["scope"],
        )
        if CFG["adaptive_cpu"]:
            opts.update(ready_queue_size="auto", max_preparing_batches="auto")
        if CFG["adaptive"]:
            opts.update(batch_size="auto", concurrency="auto", memory="auto")
    gpu_task("night." + str(k), **opts)(handler)


if CFG.get("engine") == "queue":
    for k0 in range(4):
        register(k0)


def make_reference(base):
    import numpy as np
    import torch

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    base.mkdir(exist_ok=True, parents=True)
    models = []
    result = []
    for k, name in enumerate(MODELS):
        t = CLOCK()
        model = load(k)
        models.append(model)
        cold = CLOCK() - t
        refs = []
        for v in (0, 1):
            x = read_input(k, v)
            out = forward(k, model, [x] if k == 3 else x[None].cuda())
            if k == 0:
                row = asr_result(out[0])
                if v == 0:
                    assert (
                        row["text_hash"]
                        == "18e8d559417db8a93707c11b11bb90b56638049a5994006ed4b2705e4d86587f"
                        and row["tokens"] == 10
                    ), row["tokens"]
                refs.append(row)
            else:
                assert (
                    list(out.shape[1:]) == list(SHAPES[k] or ())
                    and torch.isfinite(out).all()
                )
                refs.append(out[0].float().cpu().numpy())
        if k == 0:
            assert refs[0] != refs[1]
            (base / "asr.json").write_text(json.dumps(refs))
        else:
            assert not np.array_equal(*refs)
            np.save(base / f"ref{k}.npy", np.stack(refs))
        times = []
        for i in range(22):
            t = CLOCK()
            x = read_input(k, 0)
            outputs = forward(k, model, [x] if k == 3 else x[None].cuda())
            assert check(k, outputs, [0])[0]["valid"]
            if i >= 2:
                times.append(1000 * (CLOCK() - t))
        row = dict(
            model=name,
            cold_s=cold,
            ms=times,
            p95=sorted(times)[18],
            median=statistics.median(times),
            allocated_mb=torch.cuda.max_memory_allocated() // 1048576,
            reserved_mb=torch.cuda.max_memory_reserved() // 1048576,
            cuda=True,
            fp16=True,
            shape=SHAPES[k] or [10],
            controls=2,
            rmse_bound=RMSE[k],
        )
        result.append(row)
        print(
            name,
            round(cold, 2),
            round(sorted(times)[18], 2),
            row["reserved_mb"],
            flush=True,
        )
    return result


if __name__ == "__main__":
    path = Path(os.environ["NIGHT_PRIVATE"])
    data = make_reference(path)
    (path / "reference.json").write_text(json.dumps(data))
