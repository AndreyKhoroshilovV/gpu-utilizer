# NVIDIA devices and CUDA core counts

[Русский](gpu-catalog.ru.md)

The agent and `get_gpu_info()` first [query NVML for core counts](https://docs.nvidia.com/deploy/nvml-api/620/api/group__nvmlDeviceQueries.html). A new card can report its count before it appears in the [catalog](../gpu_utilizer/config/gpu_catalog.py).

| `cuda_cores_source` | Meaning of `cuda_cores` |
| --- | --- |
| `nvml` | The driver reported the physical GPU's core count. |
| `catalog` | The driver supplied the model name. The catalog supplied the count. |
| `null` | Insufficient information. `cuda_cores` is also `null`. |

Both fields are empty for MIG partitions and simulated devices. Core counts do not influence scheduling. A catalog entry does not guarantee NVML availability or compatibility with your CUDA version.

## Add a GPU model

Add the full uppercase model name to `CUDA_CORES` without the `NVIDIA` or `GeForce` prefixes. Keep qualifiers such as `Ti`, `SUPER` and `Laptop`. Desktop RTX 5090 and RTX 5090 Laptop GPU configurations differ. For servers, enter the count per GPU.

If capacity affects the count, add a model and capacity pair to `_MEMORY_VARIANTS`. Explicit capacity such as `12GB` in the name takes precedence over rounded driver readings. Without qualifiers the base entry applies. For example, `H100` denotes SXM and `H100 PCIe` has its own entry. OEM and server variants can differ.

Add the actual driver name to the [tests](../tests/test_gpu_catalog.py) and run `python -m pytest tests/test_gpu_catalog.py`. These tests run without physical GPUs.

## Specification references

- NVIDIA lists [CUDA GPUs](https://developer.nvidia.com/cuda/gpus) and compares [desktop GeForce models](https://www.nvidia.com/en-us/geforce/graphics-cards/compare/), [China variants](https://www.nvidia.cn/geforce/graphics-cards/compare/) and [laptop models](https://www.nvidia.com/en-us/geforce/laptops/compare/).
- For workstations, see [professional desktop GPUs](https://www.nvidia.com/en-us/products/workstations/professional-desktop-gpus/), [mobile GPUs](https://www.nvidia.com/en-us/products/workstations/professional-laptops/compare/) and [RTX Spark](https://www.nvidia.com/en-us/products/rtx-spark/specifications/).
- For servers, see [Hopper](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/), [B200 and B300 configurations](https://developer.nvidia.com/blog/boost-gpu-memory-performance-with-no-code-changes-using-nvidia-cuda-mps/) and [Vera Rubin](https://developer.nvidia.com/blog/inside-the-nvidia-rubin-platform-six-new-chips-one-ai-supercomputer/). The catalog uses 152 active SMs per GPU for [GB200](https://github.com/flashinfer-ai/flashinfer/blob/main/flashinfer/experimental/cake_kimi_k3_attn_res/README.md) and [GB300](https://github.com/stas00/ml-engineering/blob/master/training/performance/README.md) based on published measurements.
- For embedded devices, see [Jetson Thor](https://developer.nvidia.com/blog/introducing-nvidia-jetson-thor-the-ultimate-platform-for-physical-ai/) and [Jetson Orin](https://www.nvidia.com/en-us/autonomous-machines/embedded-systems/jetson-orin/).
