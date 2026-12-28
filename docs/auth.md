# API and dashboard access

[Русский](auth.ru.md)

The server requires authentication by default, even on `127.0.0.1`. Without keys or an identity provider, it starts for diagnostics but blocks job submission, results, the dashboard and API documentation. The [`/health`](http://127.0.0.1:8000/health) endpoint, `Health` RPC, static files, sign-in page and routes that start and end sessions are public. [`/auth/config`](http://127.0.0.1:8000/auth/config) exposes only the available sign-in methods.

## First run

1. Create a random administrator secret in a password manager. You can generate one with `python -c "import secrets; print(secrets.token_urlsafe(32))"`. Store it securely, keep it out of Git and never share it with clients.
2. Set `ADMIN_API_KEY` on the server. Start Redis 7+ and the service. PowerShell 7.1+ lets you enter the secret without echoing it to the screen.

```powershell
$env:ADMIN_API_KEY = Read-Host -MaskInput "Admin key"
gpu-util serve --host 127.0.0.1
```

3. Open the [dashboard](http://127.0.0.1:8000/) and sign in with this key. Under **API keys**, click **Create key**, enter a name and set the lifetime. Copy the key immediately. The list retains only its metadata and ID. Sign out under **Settings**.
4. Keep just `jobs:submit` for a script that only submits jobs. Add `jobs:read` if it waits for results or uses `group.get()`. Set the temporary key as `API_KEY` **in the client environment**. The server rejects issued keys in its own `API_KEY` and `ADMIN_API_KEY` settings to ensure that revocation takes effect.

## Managing keys from the CLI and Python

Set the same `ADMIN_API_KEY` in a separate operator terminal. Each `issue` command creates a new key and displays it once. Keep this output out of CI logs.

```powershell
$env:ADMIN_API_KEY = Read-Host -MaskInput "Admin key"
gpu-util admin keys issue --name sender --ttl-seconds 3600
gpu-util admin keys issue --name backend --scope jobs:submit --scope jobs:read
gpu-util admin keys list
gpu-util admin keys revoke KEY_ID
```

Replace `KEY_ID` with the `id` field from the list. The default grant is `jobs:submit` for 86,400 seconds. If you supply `--scope`, the key gets exactly the permissions listed. Valid lifetimes range from 60 seconds to 365 days. Each `NAMESPACE` supports up to 256 active keys. To use another endpoint, pass `--url` to the individual command or set `GPU_UTIL_URL`. Use `grpcs://` or `https://` for remote servers.

With `API_KEY` set in the client process, submit a job through the SDK. Adjust the model name and input for your handler.

```python
from gpu_utilizer import GPUTask, GPUUtilizer

with GPUUtilizer() as client:
    job_id = client.submit_sync(GPUTask(model="demo"), {"value": 42})
    print(job_id)
```

`GPUUtilizer()` reads `API_KEY` from the process environment. For an explicit address use `GPUUtilizer(url, api_key=token)`. The SDK provides asynchronous `issue_key(name, scopes=..., ttl_seconds=...)`, `list_keys()` and `revoke_key(key_id)` methods and synchronous equivalents with the `_sync` suffix. Pass the administrator key explicitly.

| Action | HTTP | gRPC |
| --- | --- | --- |
| Issue | `POST /admin/keys` with JSON `{"name":"sender","ttl_seconds":3600}` | `IssueKey` |
| List active keys | `GET /admin/keys` | `ListKeys` |
| Revoke | `DELETE /admin/keys/{id}` | `RevokeKey` |

Redis stores the SHA-256 digest of a random 256-bit secret and the key metadata. After revocation, the next request fails, including requests from a dashboard session. Previously accepted jobs and schedules continue to run. The server checks credentials when a request or RPC starts, so existing streams continue. Rotating the static administrator key leaves issued keys active. Revoke them from the active key list.

## Permissions

| Scope | Allowed actions |
| --- | --- |
| `jobs:submit` | Submit a job, batch or schedule and receive its ID |
| `jobs:read` | Open the dashboard and documentation, view server state, jobs, history, metrics and results, and download artifacts |
| `jobs:cancel` | Cancel jobs, groups and schedules |
| `artifacts:write` | Upload artifacts |
| `gpu:admin` | All actions, including managing keys, devices, queues and workers, viewing the DLQ and retrying jobs |

The static `API_KEY` allows job submission, reading, cancellation and artifact uploads. For administration, set a separate `ADMIN_API_KEY` or grant `gpu:admin` through a trusted provider. Issued client keys cannot have `gpu:admin`. With `jobs:read`, use `GET /auth/me` to inspect your permissions. Missing or invalid credentials produce HTTP 401 or gRPC `UNAUTHENTICATED`. Insufficient permissions produce HTTP 403 or `PERMISSION_DENIED`.

Permissions apply across the entire namespace. For example, `jobs:read` allows access to other users' results and `jobs:submit` allows calls to available handlers. The user and project fields on a job are for accounting. Use separate deployments, Redis instances, storage and handlers for mutually untrusted clients. Protect Redis and its backups. Internal agents access Redis directly.

## OAuth 2.0 for the API

The service validates tokens from an external provider. Register the API resource there and assign clients the required scopes. For service-to-service access, obtain an access token from the provider, for example through `client_credentials`. Send it as `Authorization: Bearer <token>` over HTTP or `authorization: Bearer <token>` in gRPC metadata. The SDK accepts the token as `api_key`. The client obtains and refreshes the token.

The following server `.env` enables JWT validation without browser sign-in.

```dotenv
OIDC_ISSUER=https://id.example.org/realms/team
OIDC_AUDIENCE=gpu-api
# OIDC_JWKS_URL=https://id.example.org/realms/team/protocol/openid-connect/certs
```

If `OIDC_JWKS_URL` is unset, the service discovers the key endpoint through the provider's `.well-known/openid-configuration`. It checks the RS256 or ES256 signature, `iss`, `aud`, `sub` and `exp`. It reads permissions from the space-separated `scope` string, for example `jobs:submit jobs:read`. Use a dedicated API audience and a signed [JWT access token](https://www.rfc-editor.org/rfc/rfc9068.html). The service does not exchange passwords, introspect opaque tokens or issue its own OAuth tokens.

## Signing in with OpenID Connect

Register a web client with the provider using the exact redirect URI. Enable [Authorization Code with PKCE S256](https://www.rfc-editor.org/rfc/rfc9700.html#section-2.1.1). Configure group claims in the ID token. The following example grants dashboard access to operators and observers.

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

For a confidential client, also set `OIDC_CLIENT_SECRET` from a secret store. If the provider lacks a `groups` scope, use its required scopes and always include `openid`. `OIDC_GROUPS_CLAIM` names the top-level field containing the group list. Unknown groups grant no permissions. Sign-in requires `jobs:read` or `gpu:admin`. You can combine both configurations with one `OIDC_ISSUER` and distinct `OIDC_AUDIENCE` and `OIDC_CLIENT_ID` values.

When you sign in from `/login`, the server binds a single-use `state` to your browser for five minutes. It validates the [ID token](https://openid.net/specs/openid-connect-core-1_0.html#IDTokenValidation), including the `nonce` and web client audience. The browser and Redis do not store provider JWTs. Changes to group membership take effect at the next sign-in or session expiration. Local sign-out ends the dashboard session. The provider session may remain active.

## Keycloak

Testing used Keycloak 26.8.4 with a dedicated `gpu-test` realm on Windows and in a Linux container with Temurin 25. The container used the official Keycloak ZIP distribution and required `start-dev --http-host=0.0.0.0` inside the container. Restrict host port publishing to `-p 127.0.0.1:8080:8080`. See the separate instructions for the [prebuilt Keycloak image](https://www.keycloak.org/getting-started/getting-started-docker). Use `start-dev` only for development.

Use these GPU Utilizer settings to run Keycloak locally on port 8080 and the dashboard on port 8000.

```dotenv
OIDC_ISSUER=http://127.0.0.1:8080/realms/gpu-test
OIDC_AUDIENCE=gpu-api
OIDC_CLIENT_ID=gpu-dashboard
OIDC_REDIRECT_URI=http://127.0.0.1:8000/auth/oidc/callback
OIDC_SCOPES="openid groups"
OIDC_GROUP_SCOPES='{"operators":["gpu:admin"],"observers":["jobs:read"]}'
```

For browser access, create an OpenID Connect client named `gpu-dashboard` in Keycloak. Enable **Client authentication** and **Standard flow**, set PKCE to `S256` and enter the exact `Valid redirect URI` shown above. Pass the secret from **Credentials** to the server through `OIDC_CLIENT_SECRET`. Open the local dashboard at `http://127.0.0.1:8000/`. Browsers treat `localhost` as a different host and will omit the sign-in cookie there.

Add the `groups` client scope with a **Group Membership** mapper. Set **Token Claim Name** to `groups`, enable **Add to ID token** and disable **Full group path**. The `operators` group will then match the configured name. With full paths enabled, use `/operators`. Request only scopes assigned to the client. In a minimal test realm without `profile`, Keycloak rejected `openid profile groups` and accepted `openid groups`.

For service-to-service access, create a separate `gpu-sender` client with **Client authentication** and **Service accounts roles** enabled. Add an [Audience mapper](https://www.keycloak.org/docs/latest/server_admin/#_audience) with **Included Custom Audience** set to `gpu-api` for the access token. Create a `jobs:submit` scope with **Include in token scope** enabled and assign it to the client as **Optional**. For read access, you can create a separate `gpu-reader` client with the same audience and `jobs:read`. Keep `gpu:admin` out of service client scopes.

With the sender secret in `GPU_SENDER_SECRET`, request a token from the application terminal and pass it to the SDK. This flow requires no web client secret.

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

Place the HTTP service behind [Teleport Application Access](https://goteleport.com/docs/enroll-resources/application-access/jwt/introduction/). Set the exact `iss` and `aud` values from your cluster and application configuration. In this example, Teleport connects to the API at `http://127.0.0.1:8000`. The public dashboard URL may differ.

```dotenv
TELEPORT_ISSUER=teleport.example.org
TELEPORT_AUDIENCE=http://127.0.0.1:8000
TELEPORT_JWKS_URL=https://teleport.example.org/.well-known/jwks.json
TELEPORT_ROLE_SCOPES='{"gpu-ops":["gpu:admin"],"gpu-view":["jobs:read"]}'
AUTH_COOKIE_SECURE=true
```

Teleport sends `Teleport-Jwt-Assertion` with every HTTP request. The service checks the RS256 signature against the configured JWKS, and verifies the issuer, audience and expiration. It maps entries in `roles` to permissions and rejects arbitrary identity or role headers. The Teleport proxy handles sign-out. Use a key or OAuth access token for gRPC.

Restrict direct network access to the server. Prevent clients from bypassing the proxy to send the assertion header. When several sign-in methods are enabled, the server checks explicit `Authorization` first, then `Teleport-Jwt-Assertion` and finally the cookie. Invalid credentials stop the request without trying another method.

## Sessions and API extensions

After signing in to the dashboard, open [ReDoc](http://127.0.0.1:8000/redoc) or download the schema as [OpenAPI JSON](http://127.0.0.1:8000/openapi.json).

The dashboard exchanges a key at `POST /auth/session` for a random session ID, sent only in an `HttpOnly` cookie with `SameSite=Lax`. Sessions default to eight hours with a 24-hour maximum. Temporary keys and OIDC also cap the session at credential expiration. `Secure` defaults to enabled outside local HTTP. For remote access, configure HTTPS, `AUTH_COOKIE_SECURE=true` and TLS for gRPC. Exclude authorization headers, cookies, key issuance responses and OIDC callback query parameters from logs. All replicas must share the same access settings and Redis namespace.

The dashboard adds `X-GPU-CSRF: 1` to requests that change data, including sign-in and sign-out. It is required for these requests when using cookies or Teleport. To write from [Swagger UI](http://127.0.0.1:8000/docs), click **Authorize** and enter a client key or access token. HTTP clients with an explicit Bearer header can use the API without cookies.

Register new handlers on the app returned by `create_app()`. Place the permission decorator directly above the function. Unmarked routes on this app require administrator access by default.

```python
from gpu_utilizer.api.permissions import READ, requires
from gpu_utilizer.api.server import create_app

app = create_app()

@app.get("/reports")
@requires(READ)
async def reports():
    return {"reports": []}
```

`ProtectedRoute` checks permissions before parsing the body. `@requires` only declares the permission. For a separate FastAPI app or a mounted router, configure the same route class and service context. Use `async with self.request(context, READ)` in new RPCs. The server enforces permissions even when the interface hides an action.

## Running without authentication

For isolated local development without keys or SSO, you can explicitly allow anonymous access in a separate terminal.

```powershell
$env:ALLOW_UNAUTHENTICATED = "true"
gpu-util serve --host 127.0.0.1
```

In Bash, run `ALLOW_UNAUTHENTICATED=true gpu-util serve --host 127.0.0.1`. Keep `GRPC_HOST=127.0.0.1` and restrict port access. Anyone who can connect can submit jobs, read results and manage GPUs. Key management is disabled in this mode. The flag is incompatible with configured keys and providers. Remove it from the environment and `.env` before starting a protected server. The `gpu-util init` template explicitly enables this flag only in `.env.example`.

## Test coverage

Tests cover HTTP, gRPC, key management, dashboard permissions, CSRF, sign-out, revocation and sign-in link reuse. In a separate local Keycloak run, an operator signed in through Chrome and issued and revoked a key. An observer could not write, and a user without a mapped group received no session. Service clients with different permissions submitted and read two `echo` jobs over HTTP and gRPC. The service rejected a token issued for another API. An external HTTPS proxy and a live Teleport cluster remain untested. Teleport tests use local signatures and simulated responses.
