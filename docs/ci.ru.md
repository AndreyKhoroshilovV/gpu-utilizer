# CI и проверка двух физических GPU

[English](ci.md)

Workflow [CI](../.github/workflows/ci.yml) запускается при отправке ветки, создании или обновлении pull request и вручную через GitHub Actions. При отправке тега вида `v*` его вызывает [Release](../.github/workflows/release.yml). У токена есть доступ только на чтение содержимого репозитория.

| Проверка | Что происходит |
|---|---|
| quality | На Python 3.11 Ruff проверяет код, импорты и форматирование, ty проверяет типы. Предупреждения ty тоже прерывают сборку. [Команды для локального запуска](../README.ru.md#проверки). На Linux CI устанавливает Redis и отдельно проверяет [восстановление из AOF и отклонение устаревшей попытки](recovery.ru.md). Если тест пропущен, не найден, упал или не записал наблюдение, проверка завершится ошибкой. |
| test | На Ubuntu с Python 3.11, 3.12, 3.13 и 3.14 устанавливаются зависимости из `uv.lock`. Тесты без метки `gpu` работают с локальным сервисом Redis 8. Сюда входят сценарии HTTP и gRPC. На Python 3.11 сборка требует покрытия не менее 98% строк. |
| slurm | [Проверка Slurm](../.github/workflows/slurm.yml) поднимает одноузловой кластер во внутренней сети Docker. Установленный пакет работает с настоящими Slurm и Redis, телеметрия GPU имитируется. [Локально можно включить CUDA](slurm.ru.md#как-повторить-интеграционные-тесты). |
| wheel | Из архива исходников собирается wheel. В чистом окружении проверяются версия, тег, лицензия, обе команды CLI и файлы панели. Без сервера запускаются пример локальной очереди, проверка пакетов и диагностика устройств. Тест [установленного пакета](../scripts/release_smoke.py) создаёт проект, проверяет отказ без ключа, выпускает временный ключ, отправляет задания через gRPC и HTTP с Redis 7 и проверяет отказ после отзыва. Архив исходников, wheel и `SHA256SUMS` сохраняются в артефакте `distributions`. |
| image | Собираются `api`, `cuda12`, `pytorch` и `dev`. В каждом образе проверяются CLI и права пользователя на каталог артефактов. Для `api` и `dev` дополнительно проверяются доступность HTTP и gRPC и отказ в постановке задания без ключа. |

CI не публикует пакеты и образы. Сборка CUDA-образа на CPU-раннере проверяет упаковку. Работу GPU проверяет отдельный тест.

В задании quality также сверяются заново сгенерированные файлы protobuf, проверяются контракты провайдеров с дополнительными SDK, небольшая симуляция кластера и перезапуск Redis. Для двух физических серверов предусмотрена [проверка развёртывания](dashboard.ru.md).

## Бейджи README

После успешной проверки текущего коммита в `main` [GitHub Actions](../.github/workflows/badges.yml) публикует результаты тестов Linux CPU и покрытие строк и ветвей из прогона Python 3.11. Оба README показывают одни и те же [метрики](https://github.com/AndreyKhoroshilovV/gpu-utilizer/tree/badges). При сбое остаются последние успешные замеры. Текущий статус показывает бейдж CI. Версия пакета поступает с PyPI.

Для бейджа CUDA подготовьте окружение по инструкции ниже и выделите пустую базу Redis с индексом больше нуля. Вместо последней команды pytest запустите `uv run --no-sync python -m scripts.cuda_badge --publish`. Скрипт прогонит весь набор тестов и отправит ОС, версию пакета и счётчики в ветку `badges` на `origin` только после успешного завершения pytest и обеих проверок классификации на GPU. Для локального просмотра замените `--publish` на `--output cuda.json`. Обычный запуск pytest ничего не публикует.

## Полный прогон с CUDA

Нужны свободная GPU с NVML, CUDA-сборка PyTorch, отдельная тестовая база Redis и `redis-server` в PATH для нагрузочных тестов. Для классификации нужен файл `.bench-cache/resnet18.pth`. Если его нет, [подготовьте веса](load.ru.md#подготовка). Тест сверяет SHA-256 до загрузки модели. Для другого каталога задайте `GPU_BENCH_WEIGHTS`.

Запускайте из корня проекта в отдельном сеансе PowerShell. Если драйвер недоступен, проверка перед pytest завершится с ошибкой.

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

В Linux передайте те же переменные через `export`. Для контейнера нужен `docker run --gpus all`. Адрес `127.0.0.1` работает, когда Redis запущен внутри того же контейнера. В отдельной сети Compose укажите адрес тестового сервиса Redis.

Флаг `-rs` показывает причины пропусков. На одной RTX 3070 проверены CUDA Graphs, параллельные потоки, передача данных, кеш моделей и классификация с холодной загрузкой и прогревом. Тест двух физических карт требует второй GPU. В Linux отдельно пропускается [проверка запуска клиента MPS вне Linux](../tests/test_mps.py), которую выполняли в Windows.

## Покрытие кода

[Проверка покрытия](../scripts/check_coverage.py) сравнивает счётчики строк и ветвлений по отдельности. Для всего проекта требуется покрыть не менее 98% исполняемых строк Python. Общее покрытие ветвлений выводится для сравнения. Для пакета `gpu_utilizer/slurm` в тестах на CPU с Python 3.11 обязательно покрытие 100% строк и ветвлений. Отдельная проверка Slurm измеряет покрытие установленного клиента и процессов агентов, в том числе при сбоях. В этот показатель не попадают тесты с имитацией команд Slurm.

Для локальной проверки Slurm выполните команды в Bash из корня проекта в окружении с группами `dev` и `coverage`. Параметр проверки ветвлений действует только внутри блока. Храните результаты замеров с ветвлениями и без них в разных файлах.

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

На одноразовом кластере CI требует покрытия 100% строк и ветвлений модуля Slurm независимо от модульных тестов. В прогон входят имитация сбоев CLI, ОС и обнаружения GPU, а также проверка с имитированными идентификаторами MIG. Данные разных процессов объединяются внутри контейнера. После завершения остаются только счётчики в журнале CI.

### Результаты замера покрытия строк

Бейдж за 30 декабря 2026 года показывает **100% покрытия строк** по Windows и Linux (18 101 из 18 101). В Windows с CPython 3.11.14, Redis 8.12.2, PyTorch 2.16.0 и RTX 3070 прошли 1903 теста. Четыре пропущенные проверки требуют файловых блокировок POSIX, второй физической видеокарты или второго сервера с GPU.

Coverage.py 7.18.1 учитывает дочерние процессы и исключает сгенерированные файлы `jobs_pb2.py` и `jobs_pb2_grpc.py`. В Linux при объединении пропущены три нечитаемых файла дочерних процессов. Обе исходные базы покрытия и объединённая копия прошли проверку целостности SQLite.

Для полного прогона с CUDA задайте переменные из предыдущего раздела и замените последнюю команду pytest блоком ниже. Для проверки на CPU оставьте PyTorch и подключение к тестовой базе Redis. В новом окне PowerShell задайте `$env:CUDA_VISIBLE_DEVICES = "-1"`, оставьте переменные включения нагрузочных тестов и GPU незаданными и добавьте `-m "not gpu"` после `pytest`. На CPU тесты используют настоящие тензоры PyTorch и имитируют события CUDA для проверки порядка передач. Для измерения перекрытия операций на видеокарте нужен отдельный прогон с CUDA.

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

### Объединение результатов Windows и Linux

После переноса вызова Windows API внутрь проверки платформы набор тестов Linux на CPU и профильный прогон Windows с CUDA и нагрузочными тестами (404 прошли, 4 пропущены) покрыли **18 101 из 18 101 строк**. Перед объединением сверили содержимое файлов Python и `pyproject.toml` на обеих платформах. Результат более раннего полного прогона Windows приведён отдельно.

Запустите оба набора из корня проекта с **одинаковыми исходниками и тестами**. Сохраните файл `.coverage` после локального `coverage combine` в каждом окружении. Скопируйте файлы в `.bench-cache/windows.coverage` и `.bench-cache/linux.coverage` в одной рабочей копии с установленной группой зависимостей `coverage`. Coverage.py сопоставляет файлы по относительным путям.

Windows проверяет CUDA на RTX 3070 и блокировку файлов средствами Windows. [Проверка в Linux](#проверка-на-cpu-в-linux) выполняет `fcntl.flock` и регистрацию обработчика `fork` локальной очереди. В объединённом отчёте должно остаться **ноль непокрытых строк**. Для CI на CPU действует отдельный порог 98%. Измерение охватывает исполняемые строки Python в `gpu_utilizer`. Покрытие ветвей, Lua, JavaScript и число аппаратных конфигураций в этот показатель не входят.

```bash
uv run --no-sync python -m coverage combine --keep --data-file=.bench-cache/combined.coverage .bench-cache/windows.coverage .bench-cache/linux.coverage
uv run --no-sync python -m coverage report --data-file=.bench-cache/combined.coverage --show-missing --fail-under=100
```

Для проверки восстановления выполните `python -m scripts.cluster_recovery`. Скрипт запускает отдельный Redis, сохраняет RDB, перезапускает сервер и проверяет, что повторный и устаревший ответы отклонены. Предупреждение о разрыве соединения ожидаемо.

На Windows x64 проверены пять модулей mypyc в сборках для CPython 3.11.14 и 3.14.11, во втором случае с CinderX. На каждой сборке прошёл 391 тест управления кластером, размещения, прогнозов, учёта, консолидации, регистрации агентов и батчинга. Для проверки реального MIG, MPS на Linux, H100/A100, нескольких физических серверов и облачных операций требуется отдельное окружение.

## Проверка на выделенном хосте

Нужны две свободные физические карты NVIDIA с индексами 0 и 1, минимум 2 ГиБ доступной памяти на каждой, драйвер с NVML, CUDA-сборка PyTorch с поддержкой UUID устройств и отдельный тестовый Redis. Тест использует уникальное пространство имён и после работы удаляет только записи этого запуска. Блокировки GPU общие для агентов на том же Redis. Выберите хост, на котором карты не используются другими приложениями.

Пример запуска на Linux с чистым окружением без ограничений видимости GPU и без MIG.

```bash
uv sync --locked --extra pytorch
GPU_UTILIZER_TEST_REDIS_URL=redis://127.0.0.1:6379/14 \
GPU_UTILIZER_TEST_MULTI_GPU=1 \
  .venv/bin/python -m pytest -q -rs tests/test_multi_gpu.py
```

Сначала тест проверяет физические устройства через NVML. Если устройств недостаточно, задана `CUDA_VISIBLE_DEVICES` или включён MIG, pytest показывает причину пропуска. Затем два отдельных процесса выполняют умножение матриц на CUDA. Тест проверяет результаты, реальные UUID и соответствие назначенным устройствам. После завершения работы на первой карте ещё одно задание должно выполниться на второй. Успешная проверка заканчивается сообщением `1 passed`. Статус `skipped` означает, что измерений на двух картах не было.

## Проверка на CPU в Linux

В изолированном контейнере Docker с CPython 3.11.18, PyTorch 2.15.0+cpu и Redis 7.0.15 прошли 1877 тестов, 16 пропущены, 14 с меткой `gpu` исключены. Coverage.py зафиксировал 18 069 из 18 101 строк (**99,82%**). Прошли обе проверки блокировок POSIX, в том числе вытеснение весов между открытием файла и получением блокировки.

Для проверки адаптера изображений понадобились Pillow и torchvision. С ними в дополнительном прогоне прошли 145 тестов, включая проверку адаптера. Пропущен только тест блокировки загрузчика в Windows. В команды ниже включены обе зависимости.

Чтобы повторить набор, подготовьте Linux с `redis-server` в `PATH` и отдельной тестовой базой Redis. Нагрузочные тесты поднимают собственные временные процессы. Оставьте переменные включения CUDA и нескольких GPU незаданными. Команды рассчитаны на отдельное окружение с Python 3.11. В использованном контейнере зависимости загрузили заранее.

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
