# Доступ к API и панели

[English](auth.md)

По умолчанию сервер требует авторизацию даже на `127.0.0.1`. Без настроенных ключей или провайдера процесс запускается для диагностики, но постановка задач, результаты, панель и документация API закрыты. Публичны проверка [`/health`](http://127.0.0.1:8000/health) и RPC `Health`, статические файлы, страница входа и служебные маршруты начала и завершения сеанса. В [`/auth/config`](http://127.0.0.1:8000/auth/config) видны только доступные способы входа.

## Первый запуск

1. Создайте случайный секрет администратора в менеджере паролей. Для генерации подойдёт `python -c "import secrets; print(secrets.token_urlsafe(32))"`. Сохраните его, не добавляйте в Git и не передавайте клиентам.
2. Задайте на сервере `ADMIN_API_KEY`. Запустите Redis 7+ и сервис. В PowerShell 7.1+ можно ввести секрет без отображения на экране.

```powershell
$env:ADMIN_API_KEY = Read-Host -MaskInput "Admin key"
gpu-util serve --host 127.0.0.1
```

3. Откройте [панель](http://127.0.0.1:8000/) и войдите с этим ключом. В разделе **Ключи API** нажмите **Создать ключ**, задайте имя и срок действия. Скопируйте ключ сразу. В списке сохранится только описание с ID. Выйти можно через **Настройки → Выйти**.
4. Для скрипта, который только ставит задачи, оставьте `jobs:submit`. Если он ждёт результата или использует `group.get()`, добавьте `jobs:read`. Временный ключ передайте в `API_KEY` **в окружении клиента**. Сервер отклоняет выданные ключи в собственных `API_KEY` и `ADMIN_API_KEY`, иначе они могли бы пережить отзыв.

## Управление ключами из CLI и Python

В отдельном терминале оператора укажите тот же `ADMIN_API_KEY`. Каждая команда `issue` создаёт новый ключ и печатает его один раз. Не сохраняйте этот вывод в журналах CI.

```powershell
$env:ADMIN_API_KEY = Read-Host -MaskInput "Admin key"
gpu-util admin keys issue --name sender --ttl-seconds 3600
gpu-util admin keys issue --name backend --scope jobs:submit --scope jobs:read
gpu-util admin keys list
gpu-util admin keys revoke KEY_ID
```

Замените `KEY_ID` значением поля `id` из списка. По умолчанию выдаётся `jobs:submit` на 86 400 секунд. Если передать `--scope`, будут выданы ровно перечисленные права. Допустимый срок от 60 секунд до 365 дней. В одном `NAMESPACE` может быть до 256 активных ключей. Для обращения к другому адресу добавьте `--url` к конкретной команде или задайте `GPU_UTIL_URL`. Для внешнего сервера используйте `grpcs://` или `https://`.

Из клиентского процесса с заданным `API_KEY` можно отправить задание через SDK. Замените имя модели и входные данные на подходящие для вашего обработчика.

```python
from gpu_utilizer import GPUTask, GPUUtilizer

with GPUUtilizer() as client:
    job_id = client.submit_sync(GPUTask(model="demo"), {"value": 42})
    print(job_id)
```

`GPUUtilizer()` читает `API_KEY` из окружения процесса. При явном адресе передайте `GPUUtilizer(url, api_key=token)`. Для управления через SDK доступны асинхронные `issue_key(name, scopes=..., ttl_seconds=...)`, `list_keys()`, `revoke_key(key_id)` и синхронные варианты с суффиксом `_sync`. Передавайте административный ключ явно.

| Действие | HTTP | gRPC |
| --- | --- | --- |
| Выдать | `POST /admin/keys` с JSON `{"name":"sender","ttl_seconds":3600}` | `IssueKey` |
| Посмотреть активные | `GET /admin/keys` | `ListKeys` |
| Отозвать | `DELETE /admin/keys/{id}` | `RevokeKey` |

В Redis хранится SHA-256 от случайного 256-битного секрета и описание ключа. Следующий запрос после отзыва, в том числе через сеанс панели, будет отклонён. Уже принятые задания и расписания продолжают выполняться. Проверка выполняется при открытии запроса или RPC, уже начавшиеся потоки не прерываются. Смена статического ключа администратора не отзывает отдельные выданные ключи. Для отзыва используйте список активных ключей.

## Права

| Разрешение | Что разрешено |
| --- | --- |
| `jobs:submit` | Отправить задание, батч или расписание и получить ID |
| `jobs:read` | Открыть панель и документацию, видеть состояние сервера, задания, историю, метрики, результаты и скачивать артефакты |
| `jobs:cancel` | Отменять задания, группы и расписания |
| `artifacts:write` | Загружать артефакты |
| `gpu:admin` | Все операции, включая управление ключами, устройствами, очередями и воркерами, просмотр DLQ и повтор заданий |

Статический `API_KEY` даёт права на отправку, чтение и отмену заданий, а также на загрузку артефактов. Для администрирования задайте отдельный `ADMIN_API_KEY` или выдайте `gpu:admin` через доверенного провайдера. Выпускаемые клиентские ключи не могут иметь `gpu:admin`. Используйте `GET /auth/me` для просмотра своих прав при наличии `jobs:read`. Отсутствие действительного удостоверения даёт HTTP 401 или gRPC `UNAUTHENTICATED`. Недостаточные права дают HTTP 403 или `PERMISSION_DENIED`.

Права распространяются на всё пространство имён. Например, `jobs:read` даёт доступ к результатам других пользователей, а `jobs:submit` позволяет вызывать доступные обработчики. Поля пользователя и проекта в задании предназначены для учёта. Для клиентов, которые не доверяют друг другу, разделите развёртывания, Redis, хранилища и обработчики. Защитите доступ к Redis и его резервным копиям. Внутренние агенты работают с Redis напрямую.

## OAuth 2.0 для API

Сервис проверяет токены внешнего провайдера. Зарегистрируйте в нём ресурс API и сопоставьте клиентам необходимые разрешения. Для межсервисного доступа получите у провайдера access token, например по `client_credentials`. Передайте его как `Authorization: Bearer <token>` в HTTP или `authorization: Bearer <token>` в метаданных gRPC. SDK принимает такой токен аргументом `api_key`. Получением и обновлением токена занимается клиент.

Пример серверного `.env` для проверки JWT без браузерного входа.

```dotenv
OIDC_ISSUER=https://id.example.org/realms/team
OIDC_AUDIENCE=gpu-api
# OIDC_JWKS_URL=https://id.example.org/realms/team/protocol/openid-connect/certs
```

Если `OIDC_JWKS_URL` не задан, сервис получает адрес ключей из `.well-known/openid-configuration` провайдера. Проверяются подпись RS256 или ES256, `iss`, `aud`, `sub` и `exp`. Список прав берётся из строки `scope` со значениями через пробел. Например, `jobs:submit jobs:read`. Используйте отдельную аудиторию API. Нужен подписанный [JWT access token](https://www.rfc-editor.org/rfc/rfc9068.html). Обмен пароля, интроспекция непрозрачных токенов и выдача собственных OAuth-токенов не реализованы.

## Вход через OpenID Connect

Зарегистрируйте веб-клиент у провайдера с точным адресом возврата. Включите [Authorization Code с PKCE S256](https://www.rfc-editor.org/rfc/rfc9700.html#section-2.1.1). Настройте выдачу групп в ID-токене. Пример для панели с доступом операторов и наблюдателей.

```dotenv
OIDC_ISSUER=https://id.example.org/realms/team
OIDC_CLIENT_ID=gpu-dashboard
OIDC_REDIRECT_URI=https://gpu.example.org/auth/oidc/callback
OIDC_SCOPES="openid profile groups"
OIDC_GROUPS_CLAIM=groups
OIDC_GROUP_SCOPES='{"operators":["gpu:admin"],"observers":["jobs:read"]}'
AUTH_SESSION_TTL=28800
AUTH_COOKIE_SECURE=true
```

Для конфиденциального клиента также задайте `OIDC_CLIENT_SECRET` из хранилища секретов. Если провайдер не поддерживает scope `groups`, укажите нужный ему набор с обязательным `openid`. Значение `OIDC_GROUPS_CLAIM` обозначает поле верхнего уровня со списком групп. Незнакомые группы не дают прав. Для входа нужен `jobs:read` или `gpu:admin`. Можно объединить обе конфигурации с одним `OIDC_ISSUER` и разными `OIDC_AUDIENCE` и `OIDC_CLIENT_ID`.

При входе с `/login` одноразовый `state` связан с браузером на 5 минут. Сервер проверяет [ID-токен](https://openid.net/specs/openid-connect-core-1_0.html#IDTokenValidation), в том числе `nonce` и аудиторию веб-клиента. JWT провайдера не сохраняются в браузере или Redis. При изменении групп у провайдера права существующего сеанса сохраняются до нового входа или истечения срока. Локальный выход завершает сеанс панели, сессия у провайдера может остаться активной.

## Keycloak

Проверено с Keycloak 26.8.4 и отдельным realm `gpu-test` на Windows и в Linux-контейнере с Temurin 25. В контейнере использован официальный ZIP-дистрибутив Keycloak. Для него понадобился `start-dev --http-host=0.0.0.0` внутри контейнера. На хосте ограничьте публикацию порта параметром `-p 127.0.0.1:8080:8080`. Для [готового образа Keycloak](https://www.keycloak.org/getting-started/getting-started-docker) есть отдельная инструкция. Используйте `start-dev` только для разработки.

Для локального запуска Keycloak на порту 8080 и панели на 8000 подходят такие настройки GPU Utilizer.

```dotenv
OIDC_ISSUER=http://127.0.0.1:8080/realms/gpu-test
OIDC_AUDIENCE=gpu-api
OIDC_CLIENT_ID=gpu-dashboard
OIDC_REDIRECT_URI=http://127.0.0.1:8000/auth/oidc/callback
OIDC_SCOPES="openid groups"
OIDC_GROUP_SCOPES='{"operators":["gpu:admin"],"observers":["jobs:read"]}'
```

Для браузера создайте в Keycloak клиент OpenID Connect `gpu-dashboard`. Включите **Client authentication** и **Standard flow**, задайте PKCE `S256` и точный `Valid redirect URI` из настроек выше. Секрет из **Credentials** передайте серверу через `OIDC_CLIENT_SECRET`. При локальном запуске открывайте панель именно по `http://127.0.0.1:8000/`. Адрес `localhost` для браузера представляет другой хост, cookie входа туда не передаётся.

Добавьте клиенту область доступа `groups` с преобразователем **Group Membership**. Задайте **Token Claim Name** равным `groups`, включите **Add to ID token** и выключите **Full group path**. Тогда группа `operators` совпадёт с именем в конфигурации. При полном пути понадобилось бы `/operators`. Запрашивайте только назначенные клиенту области. В минимальном тестовом realm без `profile` запрос `openid profile groups` был отклонён Keycloak, с `openid groups` вход прошёл.

Для межсервисного доступа создайте отдельный клиент `gpu-sender` с **Client authentication** и **Service accounts roles**. Добавьте [преобразователь Audience](https://www.keycloak.org/docs/latest/server_admin/#_audience) с **Included Custom Audience** `gpu-api` для access token. Создайте область `jobs:submit` с **Include in token scope** и назначьте её этому клиенту как **Optional**. Для чтения можно завести отдельный `gpu-reader` с той же аудиторией и областью `jobs:read`. В области доступа сервисных клиентов не включайте `gpu:admin`.

В терминале приложения с секретом отправителя в `GPU_SENDER_SECRET` запросите токен и передайте его SDK. Секрет веб-клиента для этого не нужен.

```python
import os

import httpx

from gpu_utilizer import GPUTask, GPUUtilizer

response = httpx.post(
    "http://127.0.0.1:8080/realms/gpu-test/protocol/openid-connect/token",
    auth=("gpu-sender", os.environ["GPU_SENDER_SECRET"]),
    data={"grant_type": "client_credentials", "scope": "jobs:submit"},
)
response.raise_for_status()
with GPUUtilizer(api_key=response.json()["access_token"]) as client:
    task = GPUTask(model="demo", handler="echo", memory_mb=0)
    print(client.submit_sync(task, "Hello from Keycloak"))
```

## Teleport Application Access

Разместите HTTP-сервис за [Teleport Application Access](https://goteleport.com/docs/enroll-resources/application-access/jwt/introduction/). Задайте точные значения `iss` и `aud` из конфигурации кластера и целевого приложения. В примере Teleport подключается к API по `http://127.0.0.1:8000`. Внешний адрес панели может отличаться.

```dotenv
TELEPORT_ISSUER=teleport.example.org
TELEPORT_AUDIENCE=http://127.0.0.1:8000
TELEPORT_JWKS_URL=https://teleport.example.org/.well-known/jwks.json
TELEPORT_ROLE_SCOPES='{"gpu-ops":["gpu:admin"],"gpu-view":["jobs:read"]}'
AUTH_COOKIE_SECURE=true
```

Teleport передаёт `Teleport-Jwt-Assertion` с каждым HTTP-запросом. Сервис проверяет подпись RS256 по настроенному JWKS, издателя, аудиторию и срок действия. Роли из `roles` сопоставляются с правами. Произвольные HTTP-заголовки с именем пользователя или ролью не принимаются. Выходом из Teleport управляет его прокси. Для gRPC используйте ключ или OAuth access token.

Ограничьте прямой доступ к серверу на уровне сети. Не передавайте от клиента заголовок утверждения в обход прокси. Если настроено несколько способов входа, сначала проверяется явный `Authorization`, затем `Teleport-Jwt-Assertion`, затем cookie. Ошибка в переданных данных не переключает запрос на другой способ входа.

## Сеансы и расширение API

После входа в панель можно открыть [ReDoc](http://127.0.0.1:8000/redoc) или скачать схему [OpenAPI JSON](http://127.0.0.1:8000/openapi.json).

Панель обменивает ключ через `POST /auth/session` на случайный идентификатор сеанса. Он передаётся только в `HttpOnly` cookie с `SameSite=Lax`. Срок по умолчанию 8 часов, максимум 24 часа, для временных ключей и OIDC ограничен сроком действия удостоверения. Флаг `Secure` по умолчанию включён вне локального HTTP. Для внешнего доступа настройте HTTPS, `AUTH_COOKIE_SECURE=true`, TLS для gRPC и исключите из логов заголовки авторизации, cookie, ответ с ключом и параметры URL возврата OIDC. У всех реплик должны совпадать настройки доступа и пространство имён Redis.

Панель добавляет `X-GPU-CSRF: 1` к запросам на изменение данных, включая вход и выход. Он обязателен для таких запросов с cookie или через Teleport. В [Swagger UI](http://127.0.0.1:8000/docs) для записи нажмите **Authorize** и введите клиентский ключ или access token. В HTTP-клиенте с явным заголовком Bearer операции API не требуют cookie.

Новые обработчики регистрируйте на приложении из `create_app()`. Указывайте декоратор права непосредственно над функцией. Маршрут без отметки на этом приложении по умолчанию требует администратора.

```python
from gpu_utilizer.api.permissions import READ, requires
from gpu_utilizer.api.server import create_app

app = create_app()

@app.get("/reports")
@requires(READ)
async def reports():
    return {"reports": []}
```

Проверку выполняет `ProtectedRoute` до разбора тела. Сам по себе `@requires` только указывает право. В отдельном FastAPI-приложении или подключаемом роутере задайте тот же класс маршрута и контекст сервиса. В новых RPC используйте `async with self.request(context, READ)`. Ограничения интерфейса дополняют серверную проверку.

## Работа без авторизации

Для изолированной локальной среды без ключей и SSO можно явно открыть доступ в отдельном терминале.

```powershell
$env:ALLOW_UNAUTHENTICATED = "true"
gpu-util serve --host 127.0.0.1
```

Для Bash подходит `ALLOW_UNAUTHENTICATED=true gpu-util serve --host 127.0.0.1`. Оставьте `GRPC_HOST=127.0.0.1` и ограничьте доступ к портам. Любой, кто подключится, сможет отправлять задания, читать результаты и управлять GPU. Управление ключами в этом режиме выключено. Флаг несовместим с настроенными ключами и провайдерами. Перед защищённым запуском удалите его из окружения и `.env`. В шаблоне `gpu-util init` он включён явно только в `.env.example`.

## Что проверено

Тесты покрывают HTTP, gRPC, управление ключами, права панели, CSRF, выход, отзыв и повторное использование ссылки входа. В отдельном прогоне с локальным Keycloak оператор в Chrome вошёл в панель, выпустил и отозвал ключ. Наблюдателю запрещена запись, пользователь без назначенной группы не получил сеанс. Сервисные клиенты с разными правами отправили и прочитали два задания `echo` по HTTP и gRPC. Токен для другого API был отклонён. Внешний HTTPS-прокси и реальный кластер Teleport не проверялись. Тесты Teleport используют локальные подписи и имитацию ответов.
