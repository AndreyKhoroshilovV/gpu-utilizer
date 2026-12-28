# CI и проверка двух физических GPU

[English](ci.md)

Workflow [CI](../.github/workflows/ci.yml) запускается при отправке ветки, создании или обновлении pull request и вручную через GitHub Actions. При отправке тега вида `v*` его вызывает [Release](../.github/workflows/release.yml). У токена есть доступ только на чтение содержимого репозитория.

| Проверка | Что происходит |
|---|---|
| quality | На Python 3.11 Ruff проверяет код, импорты и форматирование, ty проверяет типы. Предупреждения ty тоже прерывают сборку. [Команды для локального запуска](../README.ru.md#проверки). |
| test | На Ubuntu с Python 3.11, 3.12, 3.13 и 3.14 устанавливаются зависимости из `uv.lock`. Тесты без метки `gpu` работают с локальным сервисом Redis 8. Сюда входят сценарии HTTP и gRPC. На Python 3.11 сборка требует покрытия не менее 90% строк. |
| wheel | Из архива исходников собирается wheel. В чистом окружении проверяются версия, тег, лицензия, обе команды CLI и файлы панели. Без сервера запускаются пример локальной очереди, проверка пакетов и диагностика устройств. Тест [установленного пакета](../scripts/release_smoke.py) создаёт проект, проверяет отказ без ключа, выпускает временный ключ, отправляет задания через gRPC и HTTP с Redis 7 и проверяет отказ после отзыва. Архив исходников, wheel и `SHA256SUMS` сохраняются в артефакте `distributions`. |
| image | Собираются `api`, `cuda12`, `pytorch` и `dev`. В каждом образе проверяются CLI и права пользователя на каталог артефактов. Для `api` и `dev` дополнительно проверяются доступность HTTP и gRPC и отказ в постановке задания без ключа. |

CI не публикует пакеты и образы. Сборка CUDA-образа на CPU-раннере проверяет упаковку. Работу GPU проверяет отдельный тест.

## Полный прогон с CUDA

Нужны свободная GPU с NVML, CUDA-сборка PyTorch, отдельная тестовая база Redis и `redis-server` в PATH для нагрузочных тестов. Для классификации нужен файл `.bench-cache/resnet18.pth`. Если его нет, [подготовьте веса](load.ru.md#подготовка). Тест сверяет SHA-256 до загрузки модели. Для другого каталога задайте `GPU_BENCH_WEIGHTS`.

Запускайте из корня проекта в отдельном сеансе PowerShell. Если драйвер недоступен, проверка перед pytest завершится с ошибкой.

```powershell
uv sync --locked --extra pytorch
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

Бейджи тестов и покрытия в README показывают результат локального прогона от 28 декабря 2026 года на Windows с CPython 3.11.14, Redis 8.12.2 и RTX 3070. Прошли 608 тестов из 609. Для одного теста нужна вторая видеокарта.

По данным Coverage.py 7.18.1, тесты выполнили 9 566 из 10 180 исполняемых строк Python в `gpu_utilizer` (**94,0%**). В подсчёт вошли дочерние процессы. Сгенерированные файлы `jobs_pb2.py` и `jobs_pb2_grpc.py` исключены.

Для полного прогона с CUDA задайте переменные из предыдущего раздела. Замените последнюю команду pytest блоком ниже. Для проверки только на CPU уберите `--extra pytorch`, оставьте подключение к тестовой базе Redis и добавьте `-m "not gpu"` после `pytest`. В тестах встроенных обработчиков NumPy воспроизводит операции с массивами на CPU. Результат этих тестов не подтверждает работу CuPy на видеокарте.

```powershell
uv sync --locked --group coverage --extra pytorch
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
