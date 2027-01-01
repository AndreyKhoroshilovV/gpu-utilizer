# GPU Utilizer

[![CI](https://github.com/AndreyKhoroshilovV/gpu-utilizer/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/AndreyKhoroshilovV/gpu-utilizer/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/gpu-utilizer?logo=pypi&logoColor=white&color=7951C4)](https://pypi.org/project/gpu-utilizer/)
[![Тесты Linux CPU](https://img.shields.io/endpoint?url=https%3A%2F%2Fraw.githubusercontent.com%2FAndreyKhoroshilovV%2Fgpu-utilizer%2Fbadges%2Ftests.json)](https://github.com/AndreyKhoroshilovV/gpu-utilizer/actions/workflows/ci.yml)
[![Тесты CUDA](https://img.shields.io/endpoint?url=https%3A%2F%2Fraw.githubusercontent.com%2FAndreyKhoroshilovV%2Fgpu-utilizer%2Fbadges%2Fcuda.json)](#что-ещё-не-тестировали)
[![Покрытие строк](https://img.shields.io/endpoint?url=https%3A%2F%2Fraw.githubusercontent.com%2FAndreyKhoroshilovV%2Fgpu-utilizer%2Fbadges%2Flines.json)](docs/ci.ru.md#покрытие-кода)
[![Покрытие ветвей](https://img.shields.io/endpoint?url=https%3A%2F%2Fraw.githubusercontent.com%2FAndreyKhoroshilovV%2Fgpu-utilizer%2Fbadges%2Fbranches.json)](docs/ci.ru.md#покрытие-кода)
[![Проверки Ruff и ty](https://img.shields.io/badge/checks-Ruff_%2B_ty-5849C0?logo=ruff&logoColor=white)](#проверки)
[![Лицензия MIT](https://img.shields.io/github/license/AndreyKhoroshilovV/gpu-utilizer?color=346AAF)](LICENSE)

**GPU Utilizer** собирает совместимые задания в батчи и передаёт их Python-функции. Для первого запуска достаточно Python 3.11+ и проекта uv. Оставьте `GPU_UTIL_URL` незаданной.

```bash
uv add gpu-utilizer
```

Сохраните пример в `demo.py` и запустите `uv run python demo.py`.

```python
from gpu_utilizer import gpu


@gpu(batch_size="auto")
def inference(inputs):
    return [sum(row) for row in inputs]


jobs = inference.map([[1, 2], [3, 4], [5, 6]])
print(jobs.get())  # [3, 7, 11]
gpu.shutdown()
```

Очередь запускается в текущем процессе без Redis и ключей. В примере входы складываются на CPU, чтобы проверить порядок результатов. В [примере с PyTorch](examples/auto_batch.py) один вызов модели обрабатывает целый батч на выбранном устройстве. Автоподбор начинает с одного входа и увеличивает батч под нагрузкой.

**Для сервиса основной режим — Redis.** Когда очередь понадобится нескольким приложениям или задания должны пережить выход клиента, запустите [сервер через Docker Compose](#быстрый-запуск). Он поднимет Redis, API, панель и GPU-агент вместе.

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![Redis 7+](https://img.shields.io/badge/Redis-7%2B-B92929?logo=redis&logoColor=white)](#быстрый-запуск)
[![gRPC](https://img.shields.io/badge/gRPC-167779)](#grpc)
[![FastAPI](https://img.shields.io/badge/FastAPI-007F72?logo=fastapi&logoColor=white)](gpu_utilizer/api/server.py)
[![CUDA 12.9 / 13.2](https://img.shields.io/badge/CUDA-12.9_%2F_13.2-477A12?logo=nvidia&logoColor=white)](docs/gpu-execution.ru.md)
[![PyTorch](https://img.shields.io/badge/PyTorch-C44021?logo=pytorch&logoColor=white)](#реальный-pytorch)
[![CuPy](https://img.shields.io/badge/CuPy-2876A6)](gpu_utilizer/handlers/builtin.py)
[![Docker](https://img.shields.io/badge/Docker-146CC2?logo=docker&logoColor=white)](#развёртывание)

![Фотографии, звук и маски изображений поступают из очередей на общую видеокарту](docs/figures/gpu-queue.webp)

[English](README.md) · [Быстрый запуск](#быстрый-запуск) · [Панель](#локальный-api) · [Локальный API](#локальный-api) · [Архитектура](#архитектура) · [Свой обработчик](#свой-обработчик) · [PyTorch](#реальный-pytorch) · [Доступ и SSO](docs/auth.ru.md) · [Замеры](#производительность) · [Проверки](#проверки)

[Установка 0.5.1 через pip или uv](#установка-и-сервер-с-redis) · [Что ещё не тестировали](#что-ещё-не-тестировали).

[Сравнение решений](#сравнение-решений) · [Как включить полную автоматику](#как-включить-полную-автоматику)

## Что такое Sidekiq и зачем здесь очередь

Три человека одновременно загрузили фотографии на сайт. Если обрабатывать снимки по одному, часть GPU может простаивать. Если для каждого запроса загрузить свою копию модели, может закончиться видеопамять.

Сайт ставит в очередь три задания и сразу возвращает каждому пользователю ID его задания. Фоновый процесс (**воркер**) может передать модели совместимые снимки за один вызов. Такую группу называют **батчем**. У каждого задания остаётся свой результат.

По умолчанию разные `user_id` попадут в разные батчи. Чтобы обработать все три фото вместе, оператор может включить `batch_isolation="project"` у [доверенного классификатора](examples/image_tasks.py). Команда и проект должны совпадать. Подробнее о [настройках изоляции батчей](docs/gpu-execution.ru.md#совместный-батч).

`@gpu(batch_size=16, concurrency=1)` запускает один батч до 16 заданий и локально, и на сервере. [Раздельные лимиты](docs/local.ru.md) задают число одновременных батчей (`max_concurrent_batches`) и общее число заданий в работе (`max_inflight_jobs`).

<a href="examples/image_tasks.py">
<picture>
  <source media="(max-width: 600px)" srcset="docs/figures/batching.ru.mobile.svg">
  <img src="docs/figures/batching.ru.svg" alt="Пример батчинга. Три фотографии попадают в один вызов ResNet-18. По ID 01, 02 и 03 возвращаются три отдельные метки.">
</picture>
</a>

[Sidekiq](https://github.com/sidekiq/sidekiq/wiki/The-Basics) — библиотека для Ruby, которая передаёт фоновые задания воркерам через Redis. В серверном режиме GPU Utilizer использует ту же схему в Python. При выборе воркера планировщик учитывает, где уже загружена нужная модель и хватит ли свободной видеопамяти. Если памяти мало, задание может остаться в очереди до освобождения ресурсов.

Для редких запросов к уже загруженной модели прямой вызов может быть быстрее. Сравнивайте время ожидания и число готовых результатов в секунду. [В одном из замеров](#производительность) четвёртый воркер даже снизил скорость.

## Сравнение решений

✅ Есть штатный механизм. 🟡 Частичное покрытие, дополнительная настройка или интеграция. ➖ Нет прямого аналога в базовой поставке.

| Возможность | GPU Utilizer 0.5 | Celery | Triton | Ray Serve | BentoML |
| --- | :---: | :---: | :---: | :---: | :---: |
| Фоновые задания с получением результата по ID | ✅ | ✅ | ➖ | ✅ | ✅ |
| Сохранение очереди после перезапуска сервиса | ✅ | ✅ | ➖ | 🟡 | ➖ |
| Динамический батчинг | ✅ | 🟡 | ✅ | ✅ | ✅ |
| Адаптивный подбор размера батча | ✅ | ➖ | 🟡 | 🟡 | ✅ |
| Маршрутизация к загруженной модели | ✅ | ➖ | 🟡 | ✅ | 🟡 |
| Планирование с учётом свободной VRAM | ✅ | ➖ | 🟡 | 🟡 | 🟡 |
| Кэширование и вытеснение моделей | ✅ | ➖ | 🟡 | ✅ | 🟡 |
| Автомасштабирование | ✅ | ✅ | 🟡 | ✅ | 🟡 |
| [Совместный автоподбор воркеров, батчей, CPU и prefetch](#как-включить-полную-автоматику) | ✅ | ➖ | 🟡 | 🟡 | ➖ |
| Периодические задания | ✅ | ✅ | ➖ | 🟡 | 🟡 |
| Пайплайны обработки | ✅ | ✅ | ✅ | ✅ | ✅ |
| Квоты пользователей и проектов | ✅ | 🟡 | ➖ | 🟡 | 🟡 |
| OAuth/OIDC и управление ключами | ✅ | ➖ | ➖ | 🟡 | 🟡 |
| Запуск внутри Python-процесса | ✅ | 🟡 | ✅ | 🟡 | ✅ |

Для GPU Utilizer учтены оба режима. Некоторые штатные возможности нужно включить явно. Очередь переживёт перезапуск сервиса, если Redis сохранит данные. Локальная очередь живёт до выхода из Python.

[Замеры на одной GPU с PyTorch и Celery](#четыре-модели-на-одной-gpu).

<details>
<summary>Как эти функции устроены в других решениях</summary>

- **Celery** использует брокер и хранилище результатов для [получения ответа по ID](https://docs.celeryq.dev/en/stable/reference/celery.result.html). Есть [автомасштабирование воркеров](https://docs.celeryq.dev/en/stable/userguide/workers.html#autoscaling). Расширение [celery-batches](https://celery-batches.readthedocs.io/en/latest/) собирает задания в батчи.
- **Triton** поддерживает [динамический батчинг](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/user_guide/batcher.html), [управление моделями](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/user_guide/model_management.html) и [запуск внутри Python-процесса](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/client_guide/in_process.html). [Инструменты настройки](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/user_guide/performance_tuning.html) позволяют заранее сравнить разное число экземпляров модели и размеры батчей.
- **Ray Serve** передаёт [фоновые задания](https://docs.ray.io/en/latest/serve/asynchronous-inference.html) обработчику очереди, по умолчанию через адаптер Celery. [Маршрутизация по моделям](https://docs.ray.io/en/latest/serve/model-multiplexing.html) направляет запрос к реплике, которая уже держит модель в памяти. [Лимиты батча](https://docs.ray.io/en/latest/serve/advanced-guides/dyn-req-batch.html) можно менять во время работы.
- **BentoML** поддерживает [адаптивный батчинг](https://docs.bentoml.org/en/latest/get-started/adaptive-batching.html). [Встроенная локальная очередь](https://docs.bentoml.org/en/latest/get-started/async-task-queues.html) теряет задания и результаты при перезапуске. Автомасштабирование доступно в [BentoCloud](https://docs.bentoml.org/en/bentocloud/scale-with-bentocloud/scaling/autoscaling.html).

</details>

## Быстрый запуск

### Сервер с Redis через Docker Compose

[Docker Compose](docker-compose.yml) запускает Redis, API, веб-панель и GPU-агент вместе. Redis хранит данные очереди в отдельном томе. Стандартная конфигурация использует CuPy для CUDA 12. Понадобится Docker с доступом к видеокарте NVIDIA.

В корне репозитория выполните команды для своей оболочки. Когда появится запрос, вставьте случайный ключ администратора из менеджера паролей. Используйте печатные символы ASCII без пробелов.

**PowerShell 7.1+**

```powershell
$env:ADMIN_API_KEY = Read-Host -MaskInput 'ADMIN_API_KEY'
docker compose up --build -d --wait
```

**Bash**

```bash
read -rsp 'ADMIN_API_KEY ' ADMIN_API_KEY
echo
export ADMIN_API_KEY
docker compose up --build -d --wait
```

1. Откройте [веб-панель](http://127.0.0.1:8000/) и войдите с этим ключом.
2. Выберите **Отправить задание → Взять пример → Дождаться ответа**. Обработчик `echo` проверит очередь и воркер на CPU. В том же браузере можно открыть [Swagger UI](http://127.0.0.1:8000/docs).
3. Для приложения выпустите отдельный ключ с правами `jobs:submit` и `jobs:read` в разделе **Ключи API → Создать ключ**. На клиенте сохраните этот ключ в `API_KEY` и задайте `GPU_UTIL_URL=grpc://127.0.0.1:50051`. Установите свой обработчик на воркерах и перед запуском укажите его модуль в `HANDLER_MODULES`.

**Если видеокарты нет**, оставьте тот же ключ и замените команду запуска на `docker compose -f docker-compose.dev.yml up --build -d --wait`. В [конфигурации для CPU](docker-compose.dev.yml) очередь тоже работает через Redis. Варианты с PyTorch и отдельным GPU-агентом описаны в разделе [«Развёртывание»](#развёртывание).

Для остановки выполните `docker compose down` или `docker compose -f docker-compose.dev.yml down` для CPU. Обе команды сохраняют тома с данными.

Если нужно только проверить Python-функцию, можно обойтись [очередью в памяти процесса](#эксперименты-в-одном-процессе-python). При выходе из Python задания пропадут.

### Как включить полную автоматику

На сервере с Redis можно одновременно подбирать число воркеров, размер батча, число потоков подготовки и глубину предзагрузки. **По умолчанию `ADAPTIVE_CPU` выключен.** Для одной GPU и восьми доступных потоков CPU добавьте в `.env` агента следующие настройки.

```dotenv
AUTO_SCALING=true
ADAPTIVE_SCHEDULING=true
ADAPTIVE_CPU=true
CPU_BUDGET=8
MIN_WORKERS=1
MAX_WORKERS=2
HANDLER_MODULES='["tasks"]'
```

Сохраните пример в `tasks.py`. Включите все четыре параметра `"auto"` у доверенного обработчика. В этом примере входные данные суммируются на CPU. Для инференса подставьте свою пакетную функцию и укажите её потребление памяти.

```python
from gpu_utilizer import gpu_task


def prepare_row(ctx, row):
    return [float(value) for value in row]


@gpu_task(
    "numbers.sum", batch_size="auto", max_batch_size=16,
    concurrency="auto", prepare=prepare_row, prepare_workers="auto", prefetch="auto",
    microbatch_size=4, memory_mb=0,
)
def sum_rows(ctx, rows):
    return [sum(row) for row in rows]
```

Для Docker Compose из репозитория сохраните файл в `examples/tasks.py`, задайте `HANDLER_MODULES='["examples.tasks"]'` и выполните `docker compose up -d --build scheduler`. Каталог `examples/` доступен контейнеру только для чтения. При запуске через Python перезапустите агент из каталога с `tasks.py`.

Задайте `GPU_UTIL_URL` и `API_KEY` у клиента и импортируйте `sum_rows` из того же модуля. Вызов `sum_rows.map([[1, 2], [3, 4], [5, 6]]).get(timeout=30)` должен вернуть `[3.0, 7.0, 11.0]`.

Трёх запросов достаточно для проверки подключения. Для подбора параметров нужна длительная нагрузка. Микробатчи по четыре элемента позволяют готовить следующие входы параллельно вычислениям. С правами на диагностику откройте [отчёты агентов](http://127.0.0.1:8000/agents) и проверьте `metrics.scheduling.devices` и `metrics.cluster.cpu` у нужного агента. Фиксированный лимит `max_concurrent_batches` отключает совместный подбор для этого обработчика. [Как работает бюджет CPU](docs/cpu-tuning.ru.md).

### Демо на CUDA и подбор конфигурации

В [окружении с GPU Utilizer 0.5.1](#установка-и-сервер-с-redis) установите сборку PyTorch с CUDA и выберите свободную видеокарту. Команды запускают отдельные временные экземпляры Redis. Установите `redis-server` или запустите Docker и один раз выполните `docker pull redis:7-alpine`.

```shell
gpu-util demo --gpu
gpu-util optimize --output measurements.json
gpu-util recommend measurements.json --jobs 10000 --hourly-rate 0.50 --warm
```

При запуске из исходников добавьте перед каждой командой `uv run --extra pytorch`. В примере `--hourly-rate 0.50` задаёт условную стоимость одного GPU-часа.

Демо открывает панель только для чтения. На ней видно, как очередь собирает запросы в батчи, а воркер разбивает их на вызовы модели в CUDA. Классификатор локально обучается на 64 чистых частотах и проверяет каждое предсказание на сигнале с помехами. Остановка по Ctrl+C. Для проверки в терминале добавьте `--no-browser --waves 10`.

По умолчанию `optimize` сравнивает тот же классификатор при разном числе воркеров и размере батча. Для проверки на CPU добавьте `--device cpu`. Чтобы [измерить свой обработчик и сохранить настройки](docs/cpu-tuning.ru.md#замер-обработчика-перед-запуском), укажите `--handler`, `--inputs` и при необходимости `--apply`. При автоматическом подборе планировщик [помнит неудачные попытки после перезапуска](docs/cpu-tuning.ru.md#история-попыток-масштабирования).

### Установка и сервер с Redis

Для запуска сервера без Docker установите [пакет с PyPI](https://pypi.org/project/gpu-utilizer/0.5.1/) через pip в виртуальное окружение или добавьте его в проект с uv.

```shell
python -m pip install "gpu-utilizer==0.5.1"
```

```shell
uv add "gpu-utilizer==0.5.1"
```

В проекте с uv запускайте команды через `uv run`, например `uv run gpu-util --version`.

[Релиз 0.5.1](https://github.com/AndreyKhoroshilovV/gpu-utilizer/releases/tag/v0.5.1) содержит переносимый wheel, архив исходников и контрольные суммы SHA-256. Для Windows x64 с CPython 3.11 и 3.14 есть [инструкция по нативным сборкам](docs/native.ru.md). Для работы со Slurm нужна версия 0.5.0 или новее.

Для запуска сервера достаточно Python 3.11 или 3.12 и Redis 7+ с Lua. [Команда `gpu-util init`](#запустить-свой-проект-из-wheel) создаёт модуль `tasks.py` с простым примером. Воркер считает квадраты чисел на CPU, поэтому очередь можно попробовать без видеокарты. Задания для [классификации фотографий на GPU](#реальный-pytorch) отправляются так же.

**По умолчанию доступ к заданиям, панели и документации API закрыт.** Создайте случайный ключ в менеджере паролей, используя печатные символы ASCII без пробелов. В примерах ниже PowerShell 7.1+ запрашивает его через `Read-Host -MaskInput` и сохраняет в `ADMIN_API_KEY` текущего терминала. Для приложения выдайте отдельный клиентский ключ. [Ключи, права, OAuth, OIDC и Teleport](docs/auth.ru.md).

В клиентском терминале с правами `jobs:submit` и `jobs:read` можно запустить такой код.

```python
from tasks import square

job = square.delay(7)       # Отправляем задание в очередь
print(job.job_id)           # Этот ID можно сразу вернуть пользователю

print(job.get(timeout=30))  # Ждём до 30 секунд и получаем 49

group = square.map([1, 2, 3, 4])
print(group.get(timeout=30))  # [1, 4, 9, 16]
```

В примере `get()` ждёт ответа. На сайте можно сразу вернуть пользователю `job.job_id` и по этому идентификатору позже [проверить статус или получить результат](#задания-и-группы).

### Посмотреть панель

Для демо нужен Redis 7+ с поддержкой Lua. Если на `127.0.0.1:6379` ещё нет Redis, поднимите его в отдельном контейнере. Для другого адреса задайте `REDIS_URL`.

```shell
docker run --rm -d --name gpu-util-demo-redis -p 127.0.0.1:6379:6379 redis:7-alpine
```

После установки пакета активируйте виртуальное окружение и запустите демо из PowerShell.

```powershell
gpu-util --version
$env:ADMIN_API_KEY = Read-Host -MaskInput 'ADMIN_API_KEY'
gpu-util doctor
gpu-util demo
```

Из корня репозитория запустить демо можно через [uv](https://docs.astral.sh/uv/).

```powershell
uv sync --locked
uv run --no-sync gpu-util --version
$env:ADMIN_API_KEY = Read-Host -MaskInput 'ADMIN_API_KEY'
uv run --no-sync gpu-util doctor
uv run --no-sync gpu-util demo
```

`demo` запускает локальный HTTP-сервер и одного воркера, который считает квадраты чисел. В панели видны очередь, батчи и результаты. Демо использует отдельное пространство ключей Redis. Если другой агент уже занял GPU 0 в той же базе Redis, выделите демо другую базу. При запуске без браузера передайте `--no-browser`, для смены порта — `--port 8001`.

### Локальный API

[Панель](http://127.0.0.1:8000/) · [Swagger UI](http://127.0.0.1:8000/docs) · [ReDoc](http://127.0.0.1:8000/redoc) · [OpenAPI JSON](http://127.0.0.1:8000/openapi.json) · [Проверка API](http://127.0.0.1:8000/health)

После запуска `gpu-util demo` или `gpu-util serve` войдите в панель и откройте документацию в том же браузере. Для демо используйте ключ администратора. Для просмотра нужно право `jobs:read`. В Swagger UI нажмите **Authorize** и введите клиентский ключ без префикса `Bearer`, чтобы отправлять запросы.

Ссылки ведут на `http://127.0.0.1:8000`. Если вы изменили адрес или порт, используйте свой адрес. В режиме `--grpc-only` веб-страницы недоступны.

Остановите демо через Ctrl+C перед запуском своего сервера. Если Redis больше не нужен, остановите созданный контейнер командой `docker stop gpu-util-demo-redis`.

<picture>
  <source media="(max-width: 600px)" srcset="docs/dashboard-mobile.png">
  <img src="docs/dashboard.png" alt="Панель GPU Utilizer с телеметрией RTX 3070 и завершённым заданием echo">
</picture>

Язык панели можно сменить на странице входа или в **Settings → Language → Русский**. Браузер запомнит выбор.

[На компьютере](docs/dashboard.png) · [На телефоне](docs/dashboard-mobile.png) · [Как читать показатели](docs/dashboard.ru.md)

### Запустить свой проект из wheel

После [установки пакета](#установка-и-сервер-с-redis) активируйте виртуальное окружение. Для создания проекта достаточно самого wheel.

```powershell
gpu-util init my_queue
Set-Location my_queue
(Get-Content .env.example) -replace '^ALLOW_UNAUTHENTICATED=true$', 'ALLOW_UNAUTHENTICATED=false' | Set-Content .env
```

В Bash перейдите в каталог командой `cd my_queue` и выполните `sed 's/^ALLOW_UNAUTHENTICATED=true$/ALLOW_UNAUTHENTICATED=false/' .env.example > .env`. Для ввода секретов используйте `read -rs ADMIN_API_KEY` и затем `export ADMIN_API_KEY`.

В `my_queue` появятся `tasks.py`, `client.py`, `.env.example` и `docker-compose.yml`. Если Redis ещё не запущен, выполните `docker compose up -d --wait` из этой папки. Запускайте Python из неё же, чтобы воркер мог импортировать `tasks`.

```powershell
$env:ADMIN_API_KEY = Read-Host -MaskInput 'ADMIN_API_KEY'
python -m gpu_utilizer.cli doctor
python -m gpu_utilizer.cli serve
```

Во втором терминале откройте `my_queue` и активируйте то же окружение. Введите тот же ключ администратора для выпуска клиентских ключей. Команда `issue` возвращает секрет в поле `key` только один раз. По умолчанию ключ действует сутки.

```powershell
$env:ADMIN_API_KEY = Read-Host -MaskInput 'ADMIN_API_KEY'
$env:API_KEY = (gpu-util admin keys issue --name sender --scope jobs:submit | ConvertFrom-Json).key
gpu-util submit --handler numbers.square --data 7 --memory-mb 0
```

Этот ключ позволяет отправить задание и получить его ID. Для чтения результата выдайте второй ключ с дополнительным правом `jobs:read`.

```powershell
$env:API_KEY = (gpu-util admin keys issue --name client --scope jobs:submit --scope jobs:read | ConvertFrom-Json).key
$env:ADMIN_API_KEY = $null
python client.py
```

Ожидаемый результат — `[1, 4, 9, 16]`. Чтобы подключить свой обработчик, измените `tasks.py` и перезапустите сервер.

### Локальная разработка без входа

Только на изолированной машине с привязкой к `127.0.0.1` можно явно разрешить доступ без входа. Для проекта из `gpu-util init` скопируйте `.env.example` в `.env` и оставьте `ALLOW_UNAUTHENTICATED=true`. Для демо в чистом терминале без ключей и SSO выполните следующие команды.

```powershell
$env:ALLOW_UNAUTHENTICATED = 'true'
gpu-util demo
$env:ALLOW_UNAUTHENTICATED = $null
```

В Bash достаточно `ALLOW_UNAUTHENTICATED=true gpu-util demo`. Любой, кто подключится к серверу в этом режиме, сможет управлять очередью. Управление ключами отключено. Перед настройкой ключей или SSO удалите флаг из окружения и `.env` либо задайте `false`.

### Эксперименты в одном процессе Python

Для локального запуска `@gpu` нужны Python 3.11+ и [GPU Utilizer 0.5.1](#установка-и-сервер-с-redis). Оставьте `GPU_UTIL_URL` незаданной. Из корня репозитория запустите [пример](examples/zero_config.py) через uv.

```shell
uv run --locked gpu-util run examples.zero_config
```

Если вы установили пакет через pip или uv, можно сразу запустить такой скрипт.

```python
from gpu_utilizer import gpu


@gpu
def square(value):
    return value * value


if __name__ == "__main__":
    print(square.delay(7).get())            # 49
    print(square.map([1, 2, 3, 4]).get())   # [1, 4, 9, 16]
    gpu.shutdown()
```

При первой отправке задания очередь запускается прямо в процессе Python. Redis, Docker, ключи и открытые порты не нужны. В примере квадраты считает сам Python. Чтобы запустить модель на CUDA, используйте [адаптер PyTorch, Transformers, Diffusers или ONNX](docs/adapters.ru.md) либо [обработчик с отложенной загрузкой модели](docs/local.ru.md#загрузка-и-прогрев-модели).

Чтобы увидеть [автоматический батчинг](examples/auto_batch.py) на тензорах, выполните следующую команду. При первом запуске uv может установить PyTorch. Пример создаст веса локально, сверит 96 результатов и выведет устройство и фактические размеры батчей.

```shell
uv run --locked --extra pytorch gpu-util run examples.auto_batch
```

| Задача | Как сделать |
| --- | --- |
| Передать модели несколько запросов за вызов | Добавьте `@gpu(batch_size="auto")` к функции, которая принимает список и возвращает по результату на каждый вход. Очередь подберёт размер батча по замерам. |
| Узнать выбранное устройство и лимиты | Выполните `uv run --locked gpu-util doctor --local`. Вызовите `gpu.device()` внутри обработчика и `gpu.status()` в том же процессе. |
| Проверить зависимости | Выполните `uv run --locked gpu-util deps`. Укажите профиль и `--install`, чтобы увидеть список недостающих пакетов и подтвердить установку. |
| Попробовать отдельный воркер через gRPC | Выполните `uv run --locked gpu-util run examples.zero_config --server`. Команда запустит временный Redis и воркер, выдаст клиенту ключ с ограниченными правами. Понадобится `redis-server` в PATH или Docker с загруженным образом `redis:7-alpine`. |
| Подключить общую постоянную очередь | Установите обработчик на воркерах и перед отправкой вызовите `gpu.connect(url, api_key=key)`. |

Локальные задания живут до завершения процесса. Для восстановления после сбоя, отложенного запуска и веб-панели нужен [сервер с Redis](docs/operations.ru.md). Подробнее о [локальной очереди и подключении к серверу](docs/local.ru.md).

В [инструкции по восстановлению и откату](docs/recovery.ru.md) есть памятка оператора и двухминутная изолированная проверка.

### Бинарная сборка и CinderX

Для [бинарного wheel](docs/native.ru.md) запустите в корне проекта следующую команду. Нужен компилятор C.

```shell
uv run --isolated --locked --no-dev --group mypyc python -m scripts.build_native
```

В `dist/native` появится wheel для выбранного CPython. Пять модулей mypyc отвечают за батчи, назначение задач, прогноз ресурсов, подбор нагрузки и преобразование gRPC-сообщений. Для JIT остальных Python-функций проверена сборка на CPython 3.14.11 с дополнительной зависимостью `[cinderx]`. Установите `GPU_UTILIZER_CINDERX=required` в окружении до запуска процесса. По умолчанию JIT выключен. Проверить режим можно командой `gpu-util doctor --json` из каталога приложения.

<a href="docs/native.ru.md#cuda-на-rtx-3070">
<picture>
  <source media="(max-width: 600px)" srcset="docs/figures/runtime.ru.mobile.svg">
  <img src="docs/figures/runtime.ru.svg" alt="ResNet-18 на RTX 3070. CPython обработал 265,1 задания/с, mypyc — 271,7, mypyc с CinderX — 293,1. Точки показывают разброс результатов.">
</picture>
</a>

В [трёх сериях с ResNet-18](docs/native.ru.md#cuda-на-rtx-3070) на CPython 3.14.11 гибрид обработал **на 10,5% больше заданий в секунду** по суммарному времени обработки групп. В отдельных сериях прирост составил от 1 до 28%. Медиана одиночного запроса осталась около 31 мс, p95 снизилась с 35,96 до 33,94 мс.

### Примеры из репозитория

Для следующих разделов нужен модуль [examples.jobs](examples/jobs.py) из репозитория. При локальном запуске с Redis на `127.0.0.1:6379` выполните из корня проекта в PowerShell

```powershell
uv sync --locked
$env:ADMIN_API_KEY = Read-Host -MaskInput 'ADMIN_API_KEY'
$env:HANDLER_MODULES = '["examples.jobs"]'
$env:MAX_WORKERS = '1'
uv run --no-sync gpu-util serve --host 127.0.0.1
```

Во втором терминале выдайте ключ для примеров. Загрузка файлов требует права `artifacts:write`, а отмена расписания — `jobs:cancel`.

```powershell
$env:ADMIN_API_KEY = Read-Host -MaskInput 'ADMIN_API_KEY'
$env:API_KEY = (uv run --no-sync gpu-util admin keys issue --name examples --scope jobs:submit --scope jobs:read --scope artifacts:write --scope jobs:cancel | ConvertFrom-Json).key
$env:ADMIN_API_KEY = $null
uv run --no-sync gpu-util health
uv run --no-sync gpu-util inference --handler echo --data '{"message":"hello"}'
uv run --no-sync python -m examples.queue_demo
```

Для Bash задайте `export HANDLER_MODULES='["examples.jobs"]'` и `export MAX_WORKERS=1`. Передайте значение поля `key` через переменную окружения `API_KEY` только клиенту, чтобы работали срок действия и отзыв ключа.

## Архитектура

<picture>
  <source media="(max-width: 600px)" srcset="docs/figures/architecture.ru.mobile.svg">
  <img src="docs/figures/architecture.ru.svg" alt="Задания идут от клиента через API и Redis к планировщику, воркеру и GPU. Результаты возвращаются в обратном порядке. API и воркер используют общее хранилище файлов.">
</picture>

1. **Отправка.** [SDK](gpu_utilizer/api/client.py) и CLI передают имя обработчика и данные. [gRPC](gpu_utilizer/api/rpc_server.py) и [HTTP](gpu_utilizer/api/server.py) записывают задания в [общую очередь Redis](gpu_utilizer/core/queue_manager.py) и возвращают их ID.
2. **Планирование.** [Планировщик](gpu_utilizer/core/scheduler.py) проверяет совместимость запросов, сроки и запас памяти. Он резервирует воркер и получает в Redis аренду с уникальным токеном для каждой попытки.
3. **Выполнение.** [Пул воркеров](gpu_utilizer/workers/worker_pool.py) передаёт батч дочернему процессу. Одна попытка работает на одной GPU или выделенном экземпляре MIG. [Среда выполнения](gpu_utilizer/workers/runtime.py) готовит входы и вызывает обработчик. [Кеш](gpu_utilizer/memory/residency.py) сохраняет модели между вызовами внутри процесса.
4. **Результат.** Агент фиксирует результат в Redis по токену попытки. API сообщает клиенту о завершении работы. Для групп SDK восстанавливает порядок входов.

По умолчанию API и агент запускаются вместе. При [раздельном запуске](#развёртывание) они используют общий Redis. Для бинарных данных API и агентам нужен доступ к одному [хранилищу файлов](gpu_utilizer/artifacts.py). В очередь попадают ссылки `artifact://`.

[Как устроены очередь и воркеры](gpu_utilizer_architecture.ru.md) · [Сравнение с Sidekiq, Celery, Triton, Ray и Kubernetes](gpu_utilizer_architecture.ru.md#сравнение-с-другими-решениями)

## Диагностика

| Команда | Что проверяет |
| --- | --- |
| `gpu-util --version` | Установленную версию пакета |
| `gpu-util doctor` | Redis и Lua, gRPC, импорт обработчиков, драйвер NVIDIA, NVML и CUDA |
| `gpu-util doctor --require-cuda --json` | Те же проверки с обязательной поддержкой CUDA и выводом JSON |
| `gpu-util benchmark --device cpu` | Сериализацию и разбор заданий без Redis и CUDA |
| `gpu-util benchmark --device cuda --gpu-id 0` | Умножение матриц на GPU через PyTorch с прогревом и синхронизацией |

`benchmark` измеряет отдельные операции. Для оценки пропускной способности всей очереди используйте [нагрузочные сценарии](docs/load.ru.md). При отсутствии CUDA обычный `doctor` выдаёт предупреждение. При ошибке подключения проверьте `REDIS_URL`, права на Lua и доступность Redis из процесса агента.

## gRPC

`GPUUtilizer()`, декораторы и CLI по умолчанию подключаются к `grpc://127.0.0.1:50051`. Команда `gpu-util serve` поднимает gRPC и HTTP с общей очередью и одним планировщиком. Для панели, [метрик](http://127.0.0.1:8000/metrics) и [документации API](#локальный-api) используется HTTP. В Compose оба порта опубликованы на `127.0.0.1`.

| Режим | Команда запуска | Адрес клиента |
| --- | --- | --- |
| gRPC с панелью на порту 8000 | `gpu-util serve --host 127.0.0.1` | `grpc://127.0.0.1:50051` |
| Только gRPC | `gpu-util serve --grpc-only` | `grpc://127.0.0.1:50051` |
| Только HTTP | `gpu-util serve --no-grpc --host 127.0.0.1` | `http://127.0.0.1:8000` |

Адрес клиента можно задать через `GPU_UTIL_URL`, параметр `--url` у команды CLI или `GPUUtilizer("grpc://host:50051", api_key=...)`. Для HTTP укажите адрес с `http://` или `https://`. Автоматического переключения на HTTP при ошибках gRPC нет. На сервере `--grpc-host` и `--grpc-port` управляют gRPC независимо от `--host` и `--port`. Режим `--grpc-only` запускает один процесс без перезагрузки. Добавьте `--api-only`, если агент запускается отдельно.

Для TLS укажите серверу `GRPC_CERT_FILE` и `GRPC_KEY_FILE` в формате PEM, а клиенту адрес вида `grpcs://gpu.example.com:50051`. Клиент проверяет сертификат с помощью доверенных корневых сертификатов gRPC. `GPUUtilizer()` берёт ключ из переменной окружения `API_KEY` и передаёт метаданные `authorization: Bearer <ключ>`. При явном адресе передайте также `api_key`. Метод `Health` открыт.

| Диагностика | HTTP | Асинхронный SDK |
| --- | --- | --- |
| Доступность | [`/health`](http://127.0.0.1:8000/health) | `await client.health_check()` |
| Состояние системы | [`/status`](http://127.0.0.1:8000/status) | `await client.get_status()` |
| Агенты | [`/agents`](http://127.0.0.1:8000/agents) | `await client.get_agents()` |
| Пул воркеров | [`/scaling`](http://127.0.0.1:8000/scaling) | `await client.get_scaling()` |
| Настройки сервера | [`/admin/settings`](http://127.0.0.1:8000/admin/settings) | `await client.get_runtime()` |
| Память | [`/admin/memory`](http://127.0.0.1:8000/admin/memory) | `await client.get_memory()` |

Вызов `await client.get_memory(task_id)` ищет события среди последних 500 заданий. Команды `await client.set_auto_scaling(False)` и `await client.set_workers(3)` применяются только к локальному пулу. При `--api-only` настройки воркеров задаются у агента.

В [контракте gpu_utilizer.v1.Jobs](gpu_utilizer/api/v1/jobs.proto) описаны отправка, ожидание результатов, управление заданиями и очередями, загрузка и скачивание файлов. Поля `*_json` содержат JSON в UTF-8. Для прямого вызова локального сервера с обработчиком `echo` нужны `jobs:submit` и `jobs:read`.

```python
import os
import grpc
from gpu_utilizer.api.v1 import jobs_pb2 as pb, jobs_pb2_grpc

metadata = (("authorization", f"Bearer {os.environ['API_KEY']}"),)
with grpc.insecure_channel("127.0.0.1:50051") as channel:
    jobs = jobs_pb2_grpc.JobsStub(channel)
    request = pb.Submission(task=pb.Task(model="demo", handler="echo"), input_json=b'{"x":1}')
    job = jobs.Submit(request, metadata=metadata, timeout=5)
    ids = pb.JobIds(job_ids=[job.job_id])
    for page in jobs.WatchResults(ids, metadata=metadata, timeout=30):
        print(page.results)
```

`GetResults` возвращает уже готовые результаты. `WatchResults` присылает их по мере завершения, по одному на каждый уникальный ID. Сервер слушает уведомления Redis и периодически перепроверяет состояние при потере события. SDK разбивает большие группы по 256 ID, восстанавливает порядок и повторы, соблюдает общий таймаут. Используйте `group.get(timeout=30)` или `await group.aget(timeout=30)`. Лимит сообщения в SDK и на сервере составляет 16 МиБ. Большие бинарные данные передаются потоком по 256 КиБ. См. [сравнение SDK на HTTP и gRPC](docs/benchmark.ru.md#проверка-sdk-через-http-и-grpc).

В пакет входит готовый Python-код для gRPC. Для генерации кода из `jobs.proto` выполните команду в окружении разработки.

```powershell
uv run --no-sync python -m grpc_tools.protoc -I. --python_out=. --pyi_out=. --grpc_python_out=. gpu_utilizer/api/v1/jobs.proto
```

## Задания и группы

```python
from examples.jobs import square, sum_range

one = square.delay(7, priority="interactive", retries=2)
print(one.get())  # 49

group = square.map(range(16), idempotency_key="run-42")
print(group.get())  # результаты в порядке входов
tail = sum_range.perform_in(2, 1000, depends_on=group)
print(tail.get(), tail.history())

recurring = square.periodic(60, 9)
recurring.cancel_schedule()  # остановить следующие запуски
```

`.delay` возвращает `Job`. У него есть `job_id`, `info()`, `result()` с диагностикой, `get()` с данными, `cancel()`, `history()` и `retry()` для ручного перезапуска из DLQ. Для асинхронного исполнения используйте `job = await square.adelay(7)` и `await job.aget()`. `.using(client)` привязывает функцию к конкретному экземпляру `GPUUtilizer`.

```python
from gpu_utilizer import GPUUtilizer, GPUTask, Priority

with GPUUtilizer() as client:
    task = GPUTask(model="demo", handler="echo", priority=Priority.BATCH)
    result = client.submit_and_wait_sync(task, {"item": 1})
    print(result.job_id, result.queue_time, result.result_data)
```

Клиент отправляет пакеты до 256 задач на запрос. При временном сбое соединения он [повторяет отправку пакета](docs/operations.ru.md) до трёх раз, если у каждой задачи есть явный `idempotency_key`. Если часть уже принята, исключение `SubmissionError` содержит `accepted`. Для повторной отправки используйте тот же ключ идемпотентности с теми же данными. Сообщение с тем же ключом и другим содержимым отклоняется. Укажите агенту `--queues images,urgent` или `QUEUES='["images","urgent"]'`, чтобы он выполнял только выбранные именованные очереди. Без фильтра агент видит все очереди. При выборе воркера учитываются обработчик и ограничения GPU.

### Цепочки, прогресс и отмена

Оператор `>>` передаёт результат одного обработчика следующему. Например, `square` возводит 3 в квадрат, `sum_range` складывает числа от 0 до 8, а последний `square` возвращает 1 296.

<picture>
  <source media="(max-width: 600px)" srcset="docs/figures/pipeline.mobile.svg">
  <img src="docs/figures/pipeline.svg" alt="Цепочка обработчиков. Из 3 получаем 9, затем 36 и 1296.">
</picture>

```python
from examples.jobs import square, sum_range

pipeline = square >> sum_range >> square
job = pipeline.delay(3, idempotency_key="pipeline-42")
print(job.get())  # (0 + ... + 8)² = 1296
pending = square.map(range(100))
print(pending.cancel())  # число отменённых задач
```

В асинхронном приложении используйте `job = await pipeline.adelay(3)` и `async for state in job.events(): ...`. Состояние содержит `progress` при вызовах `ctx.progress(0.5)` в обработчике. Для просмотра в HTTP доступен SSE на `/jobs/{job_id}/events`. [Настройка повторов, вебхуков и конвейеров](docs/operations.ru.md#конвейеры-и-уведомления).

## Свой обработчик

Сохраните функции в импортируемом модуле и добавьте его имя в `HANDLER_MODULES` у агента. Декоратор регистрирует код на стороне воркера. По сети передаются данные и имя обработчика.

```python
from gpu_utilizer import gpu_task

@gpu_task("numbers.double", max_batch_size=16, max_batch_wait_ms=5, memory_mb=0)
def double(ctx, values):
    return [v * 2 for v in values]
```

- При `max_batch_size=1` функция принимает один объект. При значении больше единицы она получает список даже для одиночного запроса и возвращает по одному результату на каждый вход. Контексты доступны в `ctx.batch`. Синхронные и асинхронные обработчики поддерживаются.
- Для объединения запросов должны совпадать обработчик, модель, версия, приоритет, ограничения, команда, проект, по умолчанию пользователь, формат и другие параметры из [ключа совместимости](gpu_utilizer/core/admission.py). Задайте `batch_key` или `tags` с `shape`, `dtype`, `precision` для разных форматов. Для исключения используйте `allow_batching=False`. `batch_size` описывает содержимое одной заявки.
- Опциональные `prepare(ctx, data)` и `finalize(ctx, output)` работают на CPU для каждого элемента. С `microbatch_size` меньше полного батча два потока перекрывают подготовку следующей части и выгрузку предыдущей с вычислениями. Для независимого чтения и декодирования попробуйте `prepare_workers=4`. Глубину предзагрузки микробатчей задаёт `prefetch`. Загружайте модель в основном обработчике.
- Возвращайте JSON-совместимые данные или `bytes`. SDK складывает бинарные входы и выходы в `ARTIFACT_ROOT` и передаёт `artifact://…`. `Job.get()` скачивает готовые байты. Для удалённых агентов нужен общий каталог. Загрузка через gRPC и HTTP ограничена `MAX_ARTIFACT_MB`, по умолчанию 512 МиБ. Для автоматической очистки укажите `ARTIFACT_TTL` в секундах. Сервис пропускает файлы, на которые ещё ссылаются задания и результаты.
- Встроенные `inference`, `training`, `processing`, `preprocessing`, `custom` — синтетические нагрузки CuPy из `uv sync --locked --extra cuda`. Для настоящего инференса указывайте зарегистрированный обработчик, например [vision.classify](examples/image_tasks.py).

[Настройка батчей, CUDA Streams, кеша моделей и MPS](docs/gpu-execution.ru.md) включает [пример спектрального анализа](examples/spectrum.py) без загрузки внешних весов. Для параллельного инференса на независимых частях батча укажите `transfer=True, microbatch_size=4, cuda_streams=2` в `@gpu_task`. По умолчанию вычислительный поток один.

### Реальный PyTorch

При установке через pip сначала выберите сборку PyTorch для своей ОС и драйвера на [сайте PyTorch](https://pytorch.org/get-started/locally/). В wheel GPU Utilizer указаны требования к версиям пакетов. Настройки индекса uv из репозитория действуют только при работе с этим проектом. Для проверенной здесь сборки Windows x64 с CUDA 13.2 в окружении с установленной бетой выполните

```powershell
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu132
gpu-util doctor --require-cuda
```

Для запуска примера из исходников остановите предыдущий сервер и используйте те же два терминала с `ADMIN_API_KEY` на сервере и `API_KEY` на клиенте, что и в [примерах из репозитория](#примеры-из-репозитория). В серверном терминале выполните команды PowerShell.

```powershell
uv sync --locked --extra pytorch
$env:HANDLER_MODULES = '["examples.jobs","examples.image_tasks"]'
$env:MAX_WORKERS = '1'
$env:MIN_WORKERS = '1'
$env:MODEL_WARMUP = '{"resnet18":"latest"}'
uv run --no-sync gpu-util serve --host 127.0.0.1
```

```python
from pathlib import Path
from examples.image_tasks import classify

job = classify.delay(Path("photo.jpg").read_bytes())
print(job.get())
```

Декоратор `@gpu_model("resnet18", memory_mb=64)` задаёт функцию загрузки, `ctx.model("resnet18")` возвращает объект в рамках версии и процесса. С `MODEL_WARMUP` каждый процесс вызывает загрузчики при старте и сообщает планировщику, какие модели уже доступны. Веса ResNet-18 могут скачиваться при первом запуске. Заранее поместите их в кеш Torch, если загрузка займёт больше 120 секунд. Для отложенной загрузки уберите `MODEL_WARMUP`.

Предварительная загрузка вызывает только загрузчик, без пробного инференса. Ему доступны версия, устройство и артефакты, `ctx.job_id` равен `None`. Неизвестное имя или сумма заявленных размеров больше заданного бюджета кеша остановят запуск. Воркеры видят назначенную карту как `cuda:0`. Для Windows x64 uv выбирает PyTorch из индекса CUDA 13.2 для опций `pytorch` и `benchmark`. Перед запуском проверьте `torch.cuda.is_available()`. Опция `cuda` устанавливает отдельный стек CuPy для CUDA 12.

[Неизменяемые веса на CPU](docs/gpu-execution.ru.md#неизменяемые-веса-для-инференса) можно разделять между процессами узла. Каждый процесс сохраняет свою копию на GPU. Модели можно загружать через `ctx.models.warmup`, закреплять через `pin`, выгружать с `evict` и переносить через `offload` и `restore` для объектов с методом `.to()`. Указывайте явную версию при прямом управлении версионной записью. `MODEL_CACHE_MB` ограничивает сумму заявленных размеров в каждом процессе. Ноль отключает этот лимит. При нехватке пространства учитываются размер, давность, частота использования и время загрузки. У каждого процесса свои веса, поэтому увеличение пула расходует дополнительную VRAM.

`memory_estimate` — рабочая память на заявку в МиБ, `model_memory_mb` — дополнительная память весов при холодной загрузке. Планировщик учитывает NVML, локальные резервы, измеренные пики и `VRAM_RESERVE_MB`. Это оценка допуска. Если обработчик запрашивает больше памяти, возможен OOM. После OOM в батче агент временно уменьшает допустимый размер для этого GPU и вида работы. Проверяйте `telemetry_available`, в режиме без NVML действует условный бюджет для разработки.

### Долгие задачи

**Отмена завершает задание.** В воркере очереди Redis проверяйте `ctx.is_cancelled()` между шагами. Метод синхронно читает общую память. Как только Redis принял отмену, статус становится `CANCELLED`. Запоздалый результат или контрольная точка этой попытки его не изменит.

```python
@gpu_task("export")
def export(ctx, rows):
    with open_export(ctx.job_id) as sink:
        for row in rows:
            if ctx.is_cancelled():
                sink.save_partial()
                return None
            sink.write(row)
        return sink.finish()
```

`open_export` обозначает ваш контекстный менеджер для записи данных. Сохраните промежуточное состояние в своём хранилище и освободите ресурсы при выходе. После сигнала об отмене последнего активного задания агент даёт воркеру `CANCELLATION_GRACE_PERIOD` секунд (по умолчанию `1`, при `0` останавливает сразу). Если обработчик не завершился, агент принудительно остановит дочерний процесс. Обычный таймаут выполнения продолжает действовать. При принудительной остановке код очистки может не выполниться.

В батче проверяйте `ctx.batch[i].is_cancelled()` для каждого элемента. Сохраняйте порядок результатов, оставляя `None` на месте пропущенных заданий. Общий `ctx.is_cancelled()` вернёт `True`, если отменены все элементы текущего микробатча. Пока в исходном батче есть активные задания, отмена не убивает их процесс. В локальном режиме внутри Python-процесса отменить можно только ожидающие задания.

При создании планировщика вручную задайте, например, `GPUScheduler(queue, cancellation_grace_period=2.5)`. Сигнал привязан к конкретной попытке. При утрате аренды задания агент не может подтвердить отмену по одному лишь ID. Если в батче больше нет активных заданий и хотя бы одна попытка потеряла аренду, процесс останавливается сразу.

**Вытеснение допускает продолжение работы.**

Обработчик `@gpu_task("train", resumable=True)` периодически проверяет `ctx.should_yield()`. Для уступки места срочной работе сохраните состояние через `ctx.checkpoint(step=i + 1, progress=fraction)` и верните `ctx.yield_task()`. Новая попытка читает `ctx.task.resume_state` или `ctx.resume_from`. Пример приведён в [sum_range](examples/jobs.py). Сохраняйте веса отдельно и передавайте ссылку. Контрольная точка попадает в очередь при возврате из функции. Произвольные CUDA-ядра нельзя поставить на паузу этим механизмом.

## Несколько серверов

Чтобы [распределить задания между серверами](docs/cluster.ru.md), запустите `gpu-util serve --api-only` на машине с API и `gpu-util agent` на каждом сервере с GPU. Подключите их к одному Redis и общему каталогу файлов. В режиме `PLACEMENT_MODE=auto` при появлении совместимых соседей каждый агент сравнивает доступные устройства.

На [кластере со Slurm](docs/slurm.ru.md) одна заявка на GPU позволяет обработать много заданий из Redis. Команда `gpu-util slurm submit --time 01:00:00 --nodes 2 --dry-run` покажет заявку на два узла с одной GPU на каждом на час. Если ресурсы уже выделены, запустите `srun --ntasks-per-node=1 gpu-util slurm agent`.

[Агент в Beam Cloud](docs/beam.ru.md) может взять задания из вашей очереди Redis на одной арендованной GPU. Посмотрите план без доступа к облаку командой `gpu-util beam start --gpu L4 --queues images --duration 300 --dry-run`. Только `--apply` создаёт платный Pod. Проверили SDK с имитацией сетевых вызовов. Реальный Pod в Beam не запускали.

Имя очереди должно содержать от 1 до 128 символов. Запятые, пробельные символы по краям, CR, LF и NUL запрещены. В `--queues` запятая разделяет имена. Например, `--queues images,urgent` выбирает две очереди.

| Вопрос оператора | Где посмотреть |
| --- | --- |
| Какую GPU выбрали и почему? | [Выбор устройства и цели обслуживания](docs/cluster.ru.md) · [Веб-панель](docs/dashboard.ru.md) |
| Как управлять кластером из Python? | [Типизированные команды HTTP и gRPC](docs/cluster-api.ru.md) · [Swagger UI](http://127.0.0.1:8000/docs) |
| Как дать командам общие GPU и закрыть доступ к чужим файлам? | [Привязка учётных записей и доступ к файлам](docs/tenancy.ru.md) |
| Сколько ресурсов потратила каждая команда? | [Учёт и бюджеты](docs/accounting.ru.md) · [Пример лимитов](examples/cluster-budgets.json) |
| Ограничивает ли CPU скорость обработки? | [Подготовка входов и подбор потоков](docs/cpu-tuning.ru.md) |
| Как освободить простаивающие GPU? | [Консолидация и подключение провайдеров](docs/providers.ru.md) |
| Что проверили на оборудовании? | [Проверки и ограничения](docs/ci.ru.md) · [Замеры масштабирования с Redis](docs/scale.ru.md) |

Для просмотра состояния выполните `gpu-util cluster status` с ключом администратора. Команда `gpu-util cluster consolidate --dry-run` покажет план действий. Автоматическое управление инфраструктурой по умолчанию отключено.

## Развёртывание

Готовые образы для Linux x64 доступны в [GitHub Container Registry](https://github.com/AndreyKhoroshilovV/gpu-utilizer/pkgs/container/gpu-utilizer). Выберите `api` для API и панели, `cuda12` для CuPy или `pytorch` для PyTorch.

```shell
docker pull ghcr.io/andreykhoroshilovv/gpu-utilizer:0.5.1-api
```

Перед запуском API настройте `ADMIN_API_KEY` или [вход через провайдера](docs/auth.ru.md). Для доступа по сети используйте HTTPS и gRPC с TLS. Ограничьте доступ к Redis и запускайте только доверенные обработчики.

- `docker compose up --build` запускает Redis и встроенный GPU-агент с API.
- `docker compose -f docker-compose.gpu.yml up --build` разделяет API и GPU-агент, общие файлы хранятся в томе `artifacts`.
- `docker compose -f docker-compose.dev.yml up --build` запускает CPU-вариант. Для примеров установите `HANDLER_MODULES` до запуска. По умолчанию GPU-образ содержит CuPy для CUDA 12. Задайте `GPU_VARIANT=pytorch` для сборки с PyTorch. Добавьте остальные зависимости своих обработчиков в образ.
- Для ручного запуска выполните в разных терминалах `gpu-util serve --api-only --host 127.0.0.1` и `gpu-util agent --agent-id host1 --gpu-ids 0,1`. Укажите доступные индексы GPU. Оба процесса должны использовать одинаковые `REDIS_URL`, `NAMESPACE` и общее хранилище артефактов.
- Один агент может занимать несколько GPU. Каждая попытка выполняется на одном устройстве. [Реестр агентов](gpu_utilizer/core/agent_registry.py) учитывает устройства по UUID или по паре из имени хоста и индекса. Для готового раздела MIG задайте `--mig-uuid`. По умолчанию агент обслуживает все совместимые очереди. Ограничить их можно через `--queues images,urgent` или `QUEUES='["images","urgent"]'`.
- Если модель уже обслуживает локальный движок с [API completions](https://docs.vllm.ai/en/stable/serving/online_serving/openai_compatible_server/), запустите `gpu-util llm-agent --base-url http://127.0.0.1:8001/v1 --model local --slots 8`. Используйте `GPUTask(model="local", handler="llm.generate")` и словарь с `prompt`, `max_tokens`. Независимые слоты пополняются при завершении запроса. Объединение токенов выполняет сам движок. Он владеет своей GPU, агент HTTP её не резервирует. Поддерживаются loopback и `LLM_API_KEY`.

Команды CLI, включая `submit`, `history`, `dead`, `retry`, `cancel --schedule` и `admin`, перечислены в `gpu-util --help`. Проверка [`/health`](http://127.0.0.1:8000/health) открыта. Для доступа к [метрикам](http://127.0.0.1:8000/metrics) нужно право `jobs:read`. Идентификаторы пользователя и команды помогают учитывать нагрузку. Они не изолируют задания разных пользователей.

## Настройки и семантика

Параметры сервера задаются в окружении или `.env`. Списки и словари передаются как JSON. [Все параметры и проверки](gpu_utilizer/config/settings.py). По умолчанию HTTP и gRPC слушают только локальные подключения. Статический `API_KEY` даёт клиентские права. Для администрирования нужен отдельный `ADMIN_API_KEY` или право `gpu:admin` у доверенного провайдера.

| Параметр | По умолчанию | Назначение |
| --- | --- | --- |
| `HOST`, `PORT` | `127.0.0.1`, 8000 | Адрес HTTP и панели |
| `REDIS_URL`, `NAMESPACE` | `redis://localhost:6379`, `gpu_utilizer:v2` | Подключение и префикс очереди |
| `HANDLER_MODULES` | `[]` | Импортируемые модули обработчиков |
| `ARTIFACT_ROOT`, `MAX_ARTIFACT_MB` | `.gpu-artifacts`, 512 | Общий каталог и лимит загрузки в МиБ |
| `GRPC_ENABLED`, `GRPC_HOST`, `GRPC_PORT` | true, 127.0.0.1, 50051 | Включение gRPC и адрес сервера |
| `GRPC_CERT_FILE`, `GRPC_KEY_FILE` | пусто | Цепочка сертификатов и приватный ключ для TLS |
| `GPU_UTIL_URL` | `grpc://127.0.0.1:50051` | Адрес сервера для SDK и CLI в переменных окружения |
| `API_KEY`, `ADMIN_API_KEY` | пусто | Статические ключи клиента и администратора на сервере. Если заданы оба, они должны различаться |
| `ALLOW_UNAUTHENTICATED` | false | Открытый доступ для изолированной локальной разработки |
| `GPU_IDS`, `MAX_WORKERS`, `MIN_WORKERS` | `[0]`, 4, 0 | Индексы и границы общего пула агента |
| `AUTO_SCALING` | true | Изменение пула по очереди и доступным ресурсам |
| `SCALE_DOWN_THRESHOLD` | 5 минут | Простой перед удалением свободного процесса сверх `MIN_WORKERS` |
| `WORKER_CPU_THREADS` | Из окружения | Потоки OpenMP и MKL на процесс воркера. Для нескольких воркеров на одной GPU [сравните значения 1 и по умолчанию](docs/load.ru.md#профилирование-батчей) |
| `MODEL_WARMUP` | `{}` | Соответствие имён загрузчиков и версий для каждого процесса |
| `MODEL_CACHE_MB` | 0 | Лимит заявленного размера моделей на процесс, 0 отключает лимит |
| `MODEL_CPU_CACHE_MB` | 0 | Лимит оперативной памяти для вытесненных моделей на процесс. 0 отключает автоматический перенос |
| `MODEL_SHARED_CACHE_MB` | `0` | Бюджет узла в МиБ для [неизменяемых весов](docs/gpu-execution.ru.md#неизменяемые-веса-для-инференса). Ноль отключает общий кэш |
| `MODEL_SHARED_CACHE_DIR` | `~/.cache/gpu-utilizer/weights` | Приватный каталог доверенных воркеров одного узла |
| `MODEL_STAGING_MB` | `16` | Общий объём двух закреплённых буферов передачи весов в МиБ на процесс. Ноль включает синхронную передачу |
| `MPS_MODE` | inherit | Режим клиента NVIDIA MPS. `auto` проверяет подключение, `required` требует его при запуске |
| `MPS_PIPE_DIRECTORY`, `MPS_ACTIVE_THREAD_PERCENTAGE` | Из окружения CUDA | Для `auto` и `required` можно указать каталог MPS и предел вычислительных ресурсов воркера от 1 до 100 |
| `VRAM_RESERVE_MB` | 256 | Резерв свободной памяти на устройство |
| `SCHEDULING_POLICY` | priority | Строгие приоритеты, `fair_share` с весами 8/4/2/1/1 или `sjf` по времени в пределах класса |
| `ENABLE_PREEMPTION` | true | Запрос уступки места у возобновляемой задачи |
| `CANCELLATION_GRACE_PERIOD` | 1 с | Время на очистку после сигнала об отмене последнего активного задания. При `0` остановка немедленная |
| `MAX_QUEUE_SIZE`, `MAX_SCHEDULED_SIZE` | 10000, 10000 | Раздельные лимиты на активные и отложенные задания каждого приоритета |
| `QUEUES` | все | Список очередей конкретного агента |
| `ADAPTIVE_SCHEDULING`, `PERSIST_PROFILES`, `PREDICTIVE_WARMUP` | true | Измерения и подбор нагрузки, хранение профилей в Redis, упреждающая загрузка |
| `STRICT_TELEMETRY` | false | Остановить допуск без достоверной информации о памяти |
| `MAX_REQUEST_BYTES`, `MAX_RESULT_BYTES` | 16777216, 8388608 | Размер тела запроса и сериализованного результата |
| `SHARED_MEMORY_THRESHOLD_BYTES` | 1048576 | Порог shared memory для входов дочернего процесса, ноль отключает |
| `ARTIFACT_TTL` | 0 | Срок хранения невостребованных файлов в секундах, ноль отключает очистку |
| `USER_LIMIT`, `TEAM_LIMIT`, `PROJECT_LIMIT` | пусто | Одновременные задания по переданному идентификатору |
| `HANDLER_LIMITS` | `{}` | Лимиты активных заданий по обработчикам, например `{"vision.classify":8}` |
| `LEASE_TTL`, `REAP_INTERVAL` | 30, 10 с | Аренда попытки и проверка просроченных аренд |
| `RETRY_BACKOFF` | 1 с | Начальная задержка повторов с ростом до 60 с |
| `SHUTDOWN_GRACE` | 30 с | Ожидание завершения активных задач при остановке |
| `RESULT_TTL` | 86400 с | Хранение результата, истории и завершённой идемпотентной заявки |
| `DEAD_LETTER_QUEUE_SIZE` | 1000 | Ограничение количества записей для ручного повтора |

Получение и завершение защищены атомарными переходами в Redis и токеном попытки. После исчезновения процесса задача возвращается в очередь или в DLQ. Эффекты приложения могут повториться при потере подтверждения. Делайте их идемпотентными, особенно внешние записи. Надёжность данных зависит и от конфигурации Redis. Compose включает AOF. Используйте один Redis primary, Lua-скрипты работают с несколькими ключами.

Период запуска задаётся в секундах. Пропущенные интервалы объединяются в одно срабатывание. Отмена расписания прекращает будущие запуски, а `cancel()` отменяет конкретное задание. При общей GPU-операции отмена одного элемента сохраняет результаты соседей. Ошибка обработчика затрагивает весь вызов. Задачи с отсутствующим обработчиком или превышенными требованиями остаются в очереди до появления подходящего агента, отмены либо проверки дедлайна.

### Модель GPU и ядра CUDA

Статус агента и веб-панель показывают число ядер CUDA. Если драйвер не отдаёт его, агент ищет модель в [справочнике NVIDIA](gpu_utilizer/config/gpu_catalog.py). [Как определяется модель и что значат поля статуса](docs/gpu-catalog.ru.md).

## Производительность

[Задержки очереди и испытания с несколькими агентами](docs/queue-measurements.ru.md) · [Восстановление Redis и проверка резервных копий](docs/recovery.ru.md)

Все замеры ниже сделаны на одной GeForce RTX 3070 с 8 ГиБ VRAM. В разных экспериментах отличаются модели, нагрузка и условия прогрева.

### Четыре модели на одной GPU

Одновременно поступали запросы к Whisper Tiny, BiRefNet Lite, Real-ESRGAN x4plus и Stable Diffusion Tiny. Ночью использовали рабочую копию проекта, затем повторили все пять режимов с [пакетом 0.4.0 из PyPI](https://pypi.org/project/gpu-utilizer/0.4.0/). В таблице — медианы трёх прогонов.

Скорость измеряли при 16 одновременных запросах. Для доли ответов в срок и p95 отдельно подали 1 227 запросов на каждый режим за три прогона при заданной интенсивности 6,699 запроса/с. У каждой модели свой дедлайн.

| Режим | Ночью, зад./с | Повтор, зад./с | В срок при повторе | p95 при повторе |
| --- | ---: | ---: | ---: | ---: |
| GPU Utilizer, один воркер | 17,48 | 15,77 | 91,56% | 387,4 мс |
| GPU Utilizer, автоподбор | 17,78 | 12,23 | 92,07% | 367,2 мс |
| GPU Utilizer, два воркера | 18,17 | 14,35 | 94,88% | 329,0 мс |
| PyTorch, ручные батчи | 16,93 | 15,22 | 90,16% | 384,1 мс |
| Celery + Redis, ручные батчи | 16,28 | 14,15 | 87,47% | 456,7 мс |

При повторе на версии из PyPI один фиксированный воркер показал наибольшую медианную пропускную способность. Два прогретых воркера чаще остальных укладывались в срок, но медиана 94,88% чуть ниже цели 95%. Преимущество автоматики над ручным батчингом из ночной серии не повторилось. [Методика, разброс и данные по каждому прогону](docs/load.ru.md#четыре-модели-и-ручной-батчинг).

### Что даёт батчинг

[ResNet-18 на одних и тех же 64 JPEG](docs/load.ru.md#сравнение-очередей). Медиана в изображениях/с за три прогретых прохода. Каждая очередь работала с одним воркером и Redis на том же компьютере.

| Что отправил клиент | GPU Utilizer | Celery solo | Прямой вызов PyTorch |
| --- | ---: | ---: | ---: |
| 64 отдельных снимка, группировка выключена | 69,1 | 84,7 | 140,7 |
| 8 готовых батчей по 8 снимков | 218,5 | 124,9 | 352,7 |
| 64 отдельных снимка, планировщик собрал батчи по 8 | 183,6 | — | — |

В [тесте с большим JPEG и WAV](docs/load.ru.md#параллельная-подготовка-входов) четыре потока подготовки на CPU вместо одного подняли скорость **с 13,93 до 36,52 задания/с** при том же размере батча.

В [тесте на вытеснение весов](docs/load.ru.md#когда-веса-не-помещаются-в-видеопамять) блоки T5-XXL занимали 17,25 ГиБ при 8 ГиБ видеопамяти. GPU Utilizer загружал веса 29 раз против 38 у ручной группировки. Медианная скорость близка (8,35 и 8,10 задания/с), а медианная задержка у ручной группировки ниже (540 против 643 мс).

[Triton и Ray Serve по HTTP](docs/load.ru.md#triton-и-ray-serve) проверили на тех же JPEG и весах ResNet-18. Клиент отправлял тензоры по одному запросу за раз, поэтому для каждого сервера есть свой контрольный замер PyTorch.

### Сколько воркеров запустить

<a href="docs/benchmark-python311-admission.json">
<picture>
  <source media="(max-width: 600px)" srcset="docs/figures/workers.ru.mobile.svg">
  <img src="docs/figures/workers.ru.svg" alt="Измерения после прогрева. Один воркер без батчинга обработал 133,54 задачи/с. Три воркера с батчингом обработали 789,96 задачи/с, четыре — 720,89.">
</picture>
</a>

В [тесте готовой очереди](docs/benchmark-python311-admission.json) три воркера выполнили **1 536 заданий за 1,94 с** после 33,99 с прогрева. При добавлении четвёртого воркера средний батч уменьшился с 16 до 12,4 задания, а скорость упала на 8,7%. В первом прогоне батчинг был выключен. Для сравнения числа воркеров при одинаковых настройках батчинга смотрите две нижние строки.

Для теста взяли предобученные веса ResNet-18, модели сверхразрешения и энкодера Whisper Tiny. Входные данные синтетические.

### Полчаса непрерывной нагрузки

<a href="docs/load-soak.json">
<picture>
  <source media="(max-width: 600px)" srcset="docs/figures/soak.ru.mobile.svg">
  <img src="docs/figures/soak.ru.svg" alt="Два воркера завершили 19 832 задания. Средняя загрузка GPU составила 74,93%, пик использования видеопамяти — 5 624 МиБ.">
</picture>
</a>

В [длительном прогоне](docs/load-soak.json) два воркера обрабатывали запросы к четырём моделям — Whisper Tiny, Real-ESRGAN x4plus, Stable Diffusion Tiny и BiRefNet Lite. За 1 800,45 с с учётом первой загрузки весов все задания завершились без OOM и аварийных перезапусков. NVML учитывает всю карту, включая другие приложения.

### Задержка одного запроса

В [тесте одиночных запросов](docs/latency.ru.md) на Windows с Python 3.11 точный таймер формирования батча снизил медиану ответа ResNet-18 через gRPC с 26,23 до 20,39 мс, p95 с 33,92 до 24,85 мс. По 300 запросов на вариант, один прогретый воркер. В том же отчёте есть команды для проверки регрессий и сравнение версий Python с CinderX. [Микротесты mypyc](docs/mypyc.ru.md) измеряют отдельные функции.

[Методика измерений](docs/benchmark.ru.md) · [Нагрузочные испытания](docs/load.ru.md) · [Внешние модели](docs/external-models.ru.md)

## Что ещё не тестировали

При проверке версии 0.4.0 в Windows и Linux 30 декабря 2026 года **[покрытие строк Python составило 100%](docs/ci.ru.md#покрытие-кода)**. Вместе прогоны охватили все 18 101 учитываемую строку в `gpu_utilizer`.

| Прогон | Прошли | Пропущено | Исключено |
| --- | ---: | ---: | ---: |
| [Windows, RTX 3070, CUDA 13.2 и нагрузочные тесты](docs/ci.ru.md#полный-прогон-с-cuda) | 1903 | 4 | 0 |
| [Linux, PyTorch на CPU и Redis в Docker](docs/ci.ru.md#проверка-на-cpu-в-linux) | 1877 | 16 | 14 тестов GPU |

Две пропущенные в Windows проверки файловых блокировок POSIX прошли в Linux. После правки чтения оперативной памяти в Windows повторно прошли 404 профильных теста. Проверка адаптера изображений прошла в дополнительном прогоне Linux с Pillow и torchvision. [Как объединяли результаты](docs/ci.ru.md#объединение-результатов-windows-и-linux).

Для [проверки двух GPU](tests/test_multi_gpu.py) и [проверки двух серверов](tests/test_cluster_hosts.py) нужно дополнительное оборудование. Часть тестов использует имитацию устройств или внешних сервисов.

| Сценарий | Что проверили | Что осталось проверить |
| --- | --- | --- |
| Локальная очередь и адаптеры | PyTorch, Transformers и Diffusers с небольшими моделями на CPU и CUDA. ONNX Runtime на CPU. Временный gRPC с Redis из PATH и через Docker | ONNX Runtime на GPU, крупные модели и производительность локальной очереди с несколькими GPU |
| Несколько GPU и серверов | API и отдельный агент на одном компьютере | Распределение заданий между физическими картами и между хостами |
| NVIDIA MIG и MPS | [Выбор раздела и блокировки](tests/test_devices.py) с имитацией драйвера, [поведение клиента MPS](tests/test_mps.py) | Реальное разделение GPU на изолированные части (MIG) и совместную работу процессов через службу MPS на Linux |
| Контейнеры | Три конфигурации Compose и сборка всех четырёх образов. HTTP и gRPC проверили в `api` и `dev`. В тестовом контейнере с `--gpus all` проверены PyTorch на CUDA 13.2 и все пять обработчиков CuPy на CUDA 12.9 через gRPC | Выполнение задач на GPU в релизных образах `pytorch` и `cuda12` |
| Внешние серверы | [ResNet-18 на работающих Triton и Ray Serve](docs/load.ru.md#triton-и-ray-serve), [адаптер LLM](tests/test_api_llm.py) с имитацией ответов | Сервер языковой модели, параллельные клиенты HTTP и динамический батчинг на внешних серверах |
| Авторизация | [Keycloak 26.8.4](docs/auth.ru.md#keycloak) на localhost, вход в Chrome, группы и права, выдача и отзыв ключей, OAuth через HTTP и gRPC. [Тесты JWT](tests/test_identity.py) | Другие провайдеры, внешний HTTPS-прокси и реальный Teleport Application Access |
| Длительная нагрузка и сбои | [Полчаса работы](docs/load-soak.json), перезапуск одного Redis и падение воркера | Непрерывную работу в течение суток и переключение на резервный сервер Redis |

[GitHub Actions](https://github.com/AndreyKhoroshilovV/gpu-utilizer/actions/workflows/ci.yml) запускает тесты на CPU под Ubuntu с Python 3.11–3.14. В [CI](docs/ci.ru.md#покрытие-кода) отдельно измеряется покрытие строк и ветвлений на Python 3.11 и проверяется установленный wheel с Redis 7. [Интеграционный тест Slurm](docs/slurm.ru.md#как-повторить-интеграционные-тесты) поднимает одноразовый кластер и проверяет выделение GPU, штатную остановку и восстановление после сбоя.

## Проверки

Для разработки используйте Python 3.11 или 3.12. `uv sync` устанавливает группу `dev` по умолчанию. При работе с GPU сохраняйте нужный `--extra` в команде синхронизации.

```powershell
uv sync --locked
uv run --no-sync ruff check .
uv run --no-sync ruff format --check .
uv run --no-sync ty check --error-on-warning
uv run --no-sync python -m pytest
$env:GPU_UTILIZER_TEST_REDIS_URL = 'redis://127.0.0.1:6379/15'
uv run --no-sync python -m pytest -m integration
```

Для Redis используйте отдельную тестовую базу. Три статические проверки можно запустить командой `uv run --no-sync pre-commit run --all-files`. Для установки хука выполните `uv run --no-sync pre-commit install`. Автоисправление — `uv run --no-sync ruff check --fix .`, затем `uv run --no-sync ruff format .`.

[Архитектура](gpu_utilizer_architecture.ru.md) · [Эксплуатация и SDK](docs/operations.ru.md) · [CI и две GPU](docs/ci.ru.md) · [Как внести изменения](CONTRIBUTING.md) · [Безопасность](SECURITY.ru.md)

Лицензия [MIT](LICENSE).
