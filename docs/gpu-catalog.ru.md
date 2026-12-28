# Модели NVIDIA и число ядер CUDA

[English](gpu-catalog.md)

Агент и `get_gpu_info()` сначала запрашивают [число ядер у NVML](https://docs.nvidia.com/deploy/nvml-api/620/api/group__nvmlDeviceQueries.html). Новая карта может сообщить его даже до появления в [справочнике](../gpu_utilizer/config/gpu_catalog.py).

| `cuda_cores_source` | Что означает `cuda_cores` |
| --- | --- |
| `nvml` | Драйвер вернул число ядер физического GPU. |
| `catalog` | Драйвер отдал имя карты, число ядер взято из справочника. |
| `null` | Данных недостаточно. Поле `cuda_cores` тоже равно `null`. |

У разделов MIG и тестовых устройств оба поля остаются пустыми. Планировщик не использует число ядер при распределении задач. Наличие модели в таблице не гарантирует, что на устройстве доступны NVML и используемая версия CUDA.

## Как добавить модель GPU

Добавьте в `CUDA_CORES` полное название модели прописными буквами без префиксов `NVIDIA` и `GeForce`. Сохраняйте уточнения `Ti`, `SUPER` и `Laptop`. У настольной RTX 5090 и RTX 5090 Laptop GPU разные конфигурации. Для серверных систем указывайте значение на один GPU.

Если число ядер зависит от объёма памяти, добавьте пару из модели и ёмкости в `_MEMORY_VARIANTS`. Явное обозначение `12GB` в названии приоритетнее округлённого показания драйвера. При отсутствии уточнений используется базовая запись. Например, `H100` соответствует SXM, а `H100 PCIe` имеет собственное значение. Варианты OEM и серверные комплектации могут отличаться.

Добавьте реальное имя устройства в [тесты](../tests/test_gpu_catalog.py) и запустите `python -m pytest tests/test_gpu_catalog.py`. Для этих тестов физическая карта не требуется.

## Спецификации для сверки

- NVIDIA публикует [перечень CUDA GPU](https://developer.nvidia.com/cuda/gpus), сравнения [настольных GeForce](https://www.nvidia.com/en-us/geforce/graphics-cards/compare/), [китайских версий](https://www.nvidia.cn/geforce/graphics-cards/compare/) и [ноутбуков](https://www.nvidia.com/en-us/geforce/laptops/compare/).
- Для рабочих станций см. [профессиональные настольные GPU](https://www.nvidia.com/en-us/products/workstations/professional-desktop-gpus/), [мобильные GPU](https://www.nvidia.com/en-us/products/workstations/professional-laptops/compare/) и [RTX Spark](https://www.nvidia.com/en-us/products/rtx-spark/specifications/).
- Для серверов см. [Hopper](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/), [конфигурации B200 и B300](https://developer.nvidia.com/blog/boost-gpu-memory-performance-with-no-code-changes-using-nvidia-cuda-mps/) и [Vera Rubin](https://developer.nvidia.com/blog/inside-the-nvidia-rubin-platform-six-new-chips-one-ai-supercomputer/). Для [GB200](https://github.com/flashinfer-ai/flashinfer/blob/main/flashinfer/experimental/cake_kimi_k3_attn_res/README.md) и [GB300](https://github.com/stas00/ml-engineering/blob/master/training/performance/README.md) в справочнике принята конфигурация со 152 активными SM на GPU по опубликованным замерам.
- Для встраиваемых систем см. [Jetson Thor](https://developer.nvidia.com/blog/introducing-nvidia-jetson-thor-the-ultimate-platform-for-physical-ai/) и [Jetson Orin](https://www.nvidia.com/en-us/autonomous-machines/embedded-systems/jetson-orin/).
