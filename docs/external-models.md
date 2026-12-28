# Load testing with local weights

[Русский](external-models.ru.md)

The [benchmark](load.md) imports [handlers](../scripts/external_tasks.py) in worker processes. Test each model separately. For memory contention in one pool, use `--mix` as described in [real inputs](load.md#real-inputs-and-comparisons). The built-in mix uses ResNet-18, x3 super-resolution and the Whisper Tiny encoder. Other combinations require their own weights, inputs and measurements.

Prepare a model directory with trusted files and install model dependencies in the test environment. These handlers never download weights automatically. Adjust the initial admission estimates below for your actual model and input size. Start with one process and one job. Do not execute arbitrary user-supplied model code in shared workers.

| Handler | `--weights` directory and dependencies | `--input` file |
|---|---|---|
| `bench.birefnet` | Local [BiRefNet](https://huggingface.co/ZhengPeng7/BiRefNet) snapshot with configuration, model code and safetensors. Install Transformers and dependencies from the model card | Image to mask |
| `bench.realesrgan` | `RealESRGAN_x4plus.pth` and [Spandrel](https://pypi.org/project/spandrel/0.4.2/) 0.4.2. Uses the [original x4plus architecture](https://github.com/xinntao/Real-ESRGAN/blob/master/inference_realesrgan.py) | Small RGB image. The network processes a whole frame |
| `bench.whisper` | Full [Whisper](https://huggingface.co/docs/transformers/en/model_doc/whisper) model in Transformers format with processor, tokenizer and decoder | Mono 16 kHz PCM16 WAV, up to 30 seconds |
| `bench.stable_diffusion` | Full local [StableDiffusionPipeline](https://huggingface.co/docs/diffusers/en/api/pipelines/stable_diffusion/text2img) in Diffusers format with safetensors. Tests with the `dtype` argument used diffusers 0.43.0, transformers 5.27.1 and accelerate 1.16.0 | JSON with `prompt`, optional `seed` and optional `steps` from 1 to 100 |

Review the local BiRefNet model code before setting `GPU_BENCH_TRUST_LOCAL_CODE=1`. Only the BiRefNet handler reads this variable.

```powershell
$env:GPU_BENCH_TRUST_LOCAL_CODE = '1'
uv run --no-sync python -m scripts.load_benchmark --scenario burst --jobs 1 --workers 1 --handler-module scripts.external_tasks --handler bench.birefnet --model birefnet --input photo.jpg --weights models/birefnet --memory-mb 2048 --model-memory-mb 2048 --precision fp16
Remove-Item Env:GPU_BENCH_TRUST_LOCAL_CODE

uv run --no-sync python -m scripts.load_benchmark --scenario burst --jobs 1 --handler-module scripts.external_tasks --handler bench.realesrgan --model realesrgan --input crop.png --weights models/realesrgan --memory-mb 2048 --model-memory-mb 256

uv run --no-sync python -m scripts.load_benchmark --scenario burst --jobs 1 --handler-module scripts.external_tasks --handler bench.whisper --model whisper-asr --input speech.wav --weights models/whisper-full --memory-mb 1024 --model-memory-mb 512

uv run --no-sync python -m scripts.load_benchmark --scenario burst --jobs 1 --handler-module scripts.external_tasks --handler bench.stable_diffusion --model stable-diffusion --input prompt.json --weights models/stable-diffusion --memory-mb 1536 --model-memory-mb 4096
```

Image and generation handlers record tensor shape and RMS. Timing excludes PNG encoding. ASR returns the transcript and token count.

## Mixed workload on the RTX 3070

The [GPU reference run](load-mixed.json) sent 24 FP16 jobs through one process, six per model. The worker loaded four models and recorded 20 cache hits. Submission through receipt of the final result took 24.81 s including initial weight loads. Process startup before submission took 0.70 s. Across 96 NVML samples, mean GPU utilization was 17.21% and peak memory was 3,569 MiB. No crashes, restarts or OOMs occurred.

Whisper generated 60 tokens across six jobs. Image handlers checked for finite outputs and returned dimensions and RMS. The test does not measure recognition, segmentation, upscaling or generation quality.

## Reference inputs on the test host

Prepare directories and files from the [sample mix](../examples/load-mix.json). Copy the JSON to the directory against which the paths resolve. The example uses VRAM estimates for small variants. Recheck them when weights change. The reference host used `.bench-cache/mix.json`. Alongside the `benchmark` group it used `spandrel`, `einops`, `diffusers`, `accelerate`, `timm` and `kornia`.

```powershell
# After reviewing the local BiRefNet code
$env:HF_HUB_OFFLINE = "1"
$env:GPU_BENCH_TRUST_LOCAL_CODE = "1"
try {
    python -m scripts.load_benchmark --scenario burst --jobs 24 --mix .bench-cache/mix.json --workers 1 --page 8 --timeout 240 --output mixed.json
} finally {
    Remove-Item Env:GPU_BENCH_TRUST_LOCAL_CODE
}
```

CPU checks covered input reading, weight loading and output shape. The environment used local files with `HF_HUB_OFFLINE=1`. Supply your own model copies for other data. Git excludes weights, third-party model code and input files.

| Model | Preparation | CPU result |
|---|---|---|
| [Whisper Tiny](https://huggingface.co/openai/whisper-tiny/tree/169d4a4341b33bc18d8881c4b69c2e104e1cc0af) | Full encoder, decoder and processor. Windows speech synthesis with Microsoft Zira Desktop, 16 kHz WAV | Recognized “The quick brown fox jumps over the lazy dog.” in 10 tokens |
| [Real-ESRGAN x4plus](https://github.com/xinntao/Real-ESRGAN/releases/tag/v0.1.0) | Reference image 192×128. Weights SHA-256 `4fa0d38905f75ac06eb49a7951b426670021be3018265fd191d2125df9d682f1` | 768×512, three channels |
| [BiRefNet Lite](https://huggingface.co/ZhengPeng7/BiRefNet_lite/tree/2ae66b9b0d60c56f52edeb37328a1fa5e425bfcc) | The local copy uses fixed Swin-T, BasicDecBlk and BasicLatBlk blocks instead of dynamic selection. Additional backbone weight downloads disabled. Same input, network size 1024×1024 | Mask 1024×1024 |
| [Stable Diffusion Tiny](https://huggingface.co/hf-internal-testing/tiny-stable-diffusion-pipe/tree/3ee6c9f225f088ad5d35b624b6514b091e6a4849) | Converted the PyTorch test set from `.bin` using `weights_only=True` to safetensors. Set PyTorch classes in the local index and matched the checker input to its configured 30×30 size. Four steps, seed 73 | 64×64, three channels |

This scenario checks mixed job execution. Lite and Tiny results cannot predict how many full-size models fit in 8 GiB. Measure separately with the intended weights, resolutions and audio durations.
