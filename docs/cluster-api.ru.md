# API управления кластером

[English](cluster-api.md) · [Настройка кластера](cluster.ru.md) · [Права доступа](tenancy.ru.md)

Для всех команд нужно право `gpu:admin`. [Модели команд Python](../gpu_utilizer/api/cluster.py) используют одинаковые поля в HTTP и gRPC. Сервер проверяет запрос до вызова планировщика. В [Swagger UI](http://127.0.0.1:8000/docs) локального сервера видны параметры запросов, типы ответов и допустимые значения.

## Состояние кластера

Задайте `ADMIN_API_KEY` в окружении оператора. Укажите адрес запущенного сервиса. Для удалённого сервера используйте защищённое соединение с TLS и авторизацией.

```python
import os

from gpu_utilizer import GPUUtilizer
from gpu_utilizer.api import cluster as c

with GPUUtilizer("grpc://127.0.0.1:50051", api_key=os.environ["ADMIN_API_KEY"]) as client:
    status = client.manage_sync(c.Status())
    print(status.capacity.servers, status.capacity.queued)
    for gpu in status.devices:
        print(gpu.agent_id, gpu.device_uuid, gpu.state, gpu.memory_free)
    usage = client.manage_sync(c.Usage(period="month", by="team"))
    for row in usage.rows:
        print(row.tenant_id, row.value, row.completed, row.rental_cost_usd)
    plan = client.manage_sync(c.Consolidate())
    print(plan.dry_run, plan.reason, plan.actions)
```

В асинхронной функции используйте `await client.manage(c.Forecast(minutes=15))` внутри `async with GPUUtilizer(...)`. Тип ответа определяется командой. При отсутствии измерений значение может быть `None`. Метод `report.model_dump(exclude_unset=True)` оставляет поля, переданные в ответе.

## Команды

HTTP принимает `POST /cluster/<операция>` с JSON-объектом. Для чтения без параметров тело можно опустить. Метод gRPC `gpu_utilizer.v1.Jobs/Cluster` принимает имя операции и JSON-объект в кодировке UTF-8 в поле `ClusterRequest.payload_json`. Ответ возвращается в `Document.json` в том же формате. Оба транспорта принимают один и тот же Bearer-токен администратора. Вызовы `client.cluster("usage", by="team")` и `client.cluster_sync(...)` по-прежнему возвращают словари.

| Операция | Команда Python | Ответ |
| --- | --- | --- |
| `status`, `overview` | `Status()`, `Overview()` | `StatusReport`, `OverviewReport` |
| `agents`, `devices`, `capacity` | `Agents()`, `Devices()`, `Capacity()` | `AgentReport`, `DeviceReport`, `CapacityReport` |
| `decisions`, `explain` | `Decisions()`, `Explain(job_id=job_id)` | `DecisionReport`, `Explanation` |
| `policies`, `set-policy` | `Policies()`, `SetPolicy(strategy="latency")` | `PolicyReport` |
| `slo`, `forecast` | `SLO()`, `Forecast(minutes=5)` | `SLOReport`, `ForecastReport` |
| `budgets`, `set-budgets` | `Budgets()`, `SetBudgets(retention_days=90)` | `BudgetReport` |
| `usage`, `cost`, `csv` | `Usage()`, `Cost(by="model")`, `CSV(by="team")` | `UsageReport` для расходов и потребления, `CSVReport` для CSV |
| `events`, `reconcile` | `Events(limit=20)`, `Reconcile()` | `EventReport`, `RepairReport` |
| `providers`, `consolidate` | `Providers()`, `Consolidate()` | `Infrastructure` |
| `provider` | `Provider(resource="spare", action="start")` | `ProviderResult` |
| `drain`, `resume` | `Drain(agent_id=agent, device_uuid=uuid)`, `Resume(agent_id=agent, device_uuid=uuid)` | `DeviceResult` |

В сводках кластера устройство получает статус `stale`, если данным больше восьми секунд или метка времени опережает часы сервера больше чем на две секунды. Его свободные места не учитываются. API и Prometheus исключают устройства с устаревшей или неподтверждённой телеметрией из числа активных и свободных GPU. Диагностические вызовы HTTP `/agents` и gRPC `Agents` возвращают исходные показания с меткой времени.

Берите точную пару агента и UUID из ответа `Devices()`. Статус `queued` означает, что агенту ещё предстоит обработать команду. Запросы к провайдеру и на консолидацию по умолчанию используют `dry_run=True`. Сервер может принудительно оставить пробный режим даже при запросе на применение. Если решение не попало в выборку или срок хранения истёк, ответ содержит `decision=None`.

При настройке политик и бюджетов опускайте неизменённые поля. Поле `slo` заменяет **все** правила SLO, поле `budgets` заменяет **все** бюджетные правила. Пустая коллекция очищает соответствующий набор правил. Для типизированных записей используйте `c.Policy(...)` и `c.Budget(...)`. Перед изменениями прочитайте текущие настройки.

Потребление и стоимость можно получить за час, день и месяц UTC через `hour`, `day`, `month`. Параметр `at` задаёт момент времени в секундах Unix. Смещение начинается с нуля, размер страницы от 1 до 1 000 записей. В CLI доступны `gpu-util cluster overview`, `gpu-util cluster events --limit 20`, `gpu-util cost --by model --at 1798761600` и `gpu-util cluster reconcile`. Сверка повторяет отложенные операции восстановления сводных данных учёта.

Ошибки параметров возвращают HTTP 400 или gRPC `INVALID_ARGUMENT`. SDK дополнительно проверяет типизированную команду при создании. В переключателях используйте логические значения JSON. Сервер отклоняет повторяющиеся ключи, неизвестные поля и запросы размером больше `MAX_REQUEST_BYTES`.
