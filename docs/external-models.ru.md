# Нагрузка с локальными весами

[English](external-models.md)

[Стенд](load.ru.md) импортирует [обработчики](../scripts/external_tasks.py) в процессах воркеров. Отдельные запуски проверяют каждую модель. Для конкуренции за память в одном пуле используйте `--mix` из [раздела о реальных входах](load.ru.md#реальные-данные-и-сравнение). Встроенный смешанный сценарий стенда использует ResNet-18, сверхразрешение x3 и энкодер Whisper Tiny. Для оценки других сочетаний требуются свои веса, входы и измерения.

Подготовьте каталог с моделью, доверьтесь только проверенным файлам и установите зависимости модели в тестовое окружение. Эти обработчики не скачивают веса автоматически. Примеры ниже задают начальные оценки памяти для допуска на карту. Скорректируйте их под фактическую модель и размер входа. Для начала используйте один процесс и одно задание. Запускать модели на произвольном пользовательском коде внутри общего воркера небезопасно.

| Обработчик | Каталог `--weights` и зависимости | Файл `--input` |
|---|---|---|
| `bench.birefnet` | Локальный снимок [BiRefNet](https://huggingface.co/ZhengPeng7/BiRefNet), включая конфигурацию, код модели и safetensors. Нужны Transformers и зависимости из карточки модели | Изображение для маски |
| `bench.realesrgan` | `RealESRGAN_x4plus.pth` и пакет [Spandrel](https://pypi.org/project/spandrel/0.4.2/) 0.4.2. Используется [архитектура x4plus из исходного проекта](https://github.com/xinntao/Real-ESRGAN/blob/master/inference_realesrgan.py) | Небольшое изображение RGB. Сеть работает с целым кадром |
| `bench.whisper` | Полная модель [Whisper](https://huggingface.co/docs/transformers/en/model_doc/whisper) в формате Transformers, включая процессор, токенизатор и декодер | WAV PCM16, моно, 16 кГц, до 30 секунд |
| `bench.stable_diffusion` | Полный локальный [StableDiffusionPipeline](https://huggingface.co/docs/diffusers/en/api/pipelines/stable_diffusion/text2img) в формате Diffusers с safetensors. Для аргумента `dtype` использовали diffusers 0.43.0, transformers 5.27.1 и accelerate 1.16.0 | JSON с `prompt`, опционально `seed` и `steps` от 1 до 100 |

Для BiRefNet перед включением `GPU_BENCH_TRUST_LOCAL_CODE=1` проверьте код локальной модели. Эту переменную считывает только обработчик BiRefNet.

```powershell
$env:GPU_BENCH_TRUST_LOCAL_CODE = '1'
uv run --no-sync python -m scripts.load_benchmark --scenario burst --jobs 1 --workers 1 --handler-module scripts.external_tasks --handler bench.birefnet --model birefnet --input photo.jpg --weights models/birefnet --memory-mb 2048 --model-memory-mb 2048 --precision fp16
Remove-Item Env:GPU_BENCH_TRUST_LOCAL_CODE

uv run --no-sync python -m scripts.load_benchmark --scenario burst --jobs 1 --handler-module scripts.external_tasks --handler bench.realesrgan --model realesrgan --input crop.png --weights models/realesrgan --memory-mb 2048 --model-memory-mb 256

uv run --no-sync python -m scripts.load_benchmark --scenario burst --jobs 1 --handler-module scripts.external_tasks --handler bench.whisper --model whisper-asr --input speech.wav --weights models/whisper-full --memory-mb 1024 --model-memory-mb 512

uv run --no-sync python -m scripts.load_benchmark --scenario burst --jobs 1 --handler-module scripts.external_tasks --handler bench.stable_diffusion --model stable-diffusion --input prompt.json --weights models/stable-diffusion --memory-mb 1536 --model-memory-mb 4096
```

Для изображений и генерации сохраняются форма тензора и его среднеквадратичное значение. Время кодирования PNG не входит в эти прогоны. Обработчик ASR возвращает транскрипцию и число токенов.

## Смешанная нагрузка на RTX 3070

В [контрольном запуске на GPU](load-mixed.json) через один процесс прошли 24 задания FP16, по шесть на каждую из четырёх моделей. Зафиксированы четыре загрузки моделей и 20 попаданий в кеш. Этап от подачи до чтения последнего ответа занял 24,81 с. В это время вошла загрузка весов при первом вызове каждого обработчика. Старт процесса до подачи занял 0,70 с. За 96 отсчётов NVML средняя загрузка карты составила 17,21%, максимум занятой памяти составил 3 569 МиБ. Аварийных перезапусков и OOM не было.

Декодер Whisper сгенерировал 60 токенов на шести заданиях. Для изображений обработчик проверял конечность значений и возвращал размеры и RMS. Качество распознавания, выделения фона, масштабирования и генерации по этому тесту оценивать нельзя.

## Контрольные входы на этой машине

Для повторения подготовьте каталоги и файлы из [примера смеси](../examples/load-mix.json). Скопируйте JSON в каталог, относительно которого указаны пути. В примере оценки VRAM подобраны для небольших вариантов. Перепроверьте их при смене весов. На тестовой машине файл находится в `.bench-cache/mix.json`. В дополнение к группе `benchmark` использовались `spandrel`, `einops`, `diffusers`, `accelerate`, `timm` и `kornia`.

```powershell
# После проверки локального кода BiRefNet
$env:HF_HUB_OFFLINE = "1"
$env:GPU_BENCH_TRUST_LOCAL_CODE = "1"
try {
    python -m scripts.load_benchmark --scenario burst --jobs 24 --mix .bench-cache/mix.json --workers 1 --page 8 --timeout 240 --output mixed.json
} finally {
    Remove-Item Env:GPU_BENCH_TRUST_LOCAL_CODE
}
```

На CPU проверены чтение входов, загрузка весов и форма выхода. Окружение использует локальные файлы и `HF_HUB_OFFLINE=1`. Для запуска на других данных подготовьте свои копии моделей. Веса, сторонний код моделей и исходные файлы в Git не входят.

| Модель | Подготовка | Результат CPU |
|---|---|---|
| [Whisper Tiny](https://huggingface.co/openai/whisper-tiny/tree/169d4a4341b33bc18d8881c4b69c2e104e1cc0af) | Полный энкодер, декодер и процессор. Синтез речи Windows, голос Microsoft Zira Desktop, WAV 16 кГц | Распознана фраза «The quick brown fox jumps over the lazy dog.», 10 токенов |
| [Real-ESRGAN x4plus](https://github.com/xinntao/Real-ESRGAN/releases/tag/v0.1.0) | Контрольное изображение 192×128. SHA-256 весов `4fa0d38905f75ac06eb49a7951b426670021be3018265fd191d2125df9d682f1` | Выход 768×512, три канала |
| [BiRefNet Lite](https://huggingface.co/ZhengPeng7/BiRefNet_lite/tree/2ae66b9b0d60c56f52edeb37328a1fa5e425bfcc) | В локальной копии заменили динамический выбор блоков на фиксированные Swin-T, BasicDecBlk и BasicLatBlk. Отключили дополнительную загрузку весов backbone. Тот же вход, размер сети 1024×1024 | Маска 1024×1024 |
| [Stable Diffusion Tiny](https://huggingface.co/hf-internal-testing/tiny-stable-diffusion-pipe/tree/3ee6c9f225f088ad5d35b624b6514b091e6a4849) | Тестовый набор PyTorch перевели из формата `.bin` через `weights_only=True` в safetensors. В локальном индексе указали классы PyTorch, размер входа проверяющей сети привели к 30×30 из её конфигурации. Четыре шага, seed 73 | Выход 64×64, три канала |

Сценарий проверяет совместную работу заданий разных типов. По результатам Lite и Tiny нельзя оценивать максимальное число полноразмерных моделей в 8 ГиБ VRAM. Измеряйте его отдельно на целевых весах, разрешениях и длительностях аудио.
