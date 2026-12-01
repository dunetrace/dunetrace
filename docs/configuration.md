# Configuration reference

Every environment variable Dunetrace reads, grouped by the process that reads it.

Three things to know before using this page:

- **A default here is what the code falls back to when the variable is unset**,
  read from the `config.py` / `os.getenv` call that consumes it — not copied from
  `.env.example`. Where the two disagreed, this page follows the code and the
  difference is called out.
- **Docker Compose does not pass `.env` into containers.** Both compose files
  read `.env` only to interpolate `${VAR}` references, so a variable reaches a
  running service only if that service's `environment:` block names it. Running a
  service outside Docker is different: each `config.py` reads `./.env` at import
  time, and for those services every variable in their own section below applies.
  The Python SDK is not one of them — `Dunetrace()` reads only `os.environ` and
  never loads `.env`, so a variable set only in `./.env` reaches no app that runs
  outside Docker unless something else exports it. See
  [.env.example](../.env.example) for the compose wiring and
  [Operations](operations.md) for deployment.
- **`AUTH_MODE` fails closed.** The code default is `prod` (every request needs a
  key); `dev` disables authentication and is always an explicit opt-in. The
  quickstart compose files set `AUTH_MODE=dev` because every published port is
  bound to loopback. `ENV=prod` with `AUTH_MODE=dev` refuses to start — see
  [Operations › Deploying](operations.md#deploying).

`Required` below means the variable must be set for the feature to work at all;
everything else is optional. `Dev-only` marks settings that only make sense with
authentication disabled.

## Shared by every service

| Variable | Default | Meaning |
|---|---|---|
| `ENV` | `dev` | Deployment identity, `dev` or `prod`. Read only by the startup guard that refuses `ENV=prod` with `AUTH_MODE=dev`. |
| `AUTH_MODE` | `prod` | `prod` requires an API key on every request; `dev`, `local` and `test` disable authentication. Fails closed. |
| `LOG_LEVEL` | `INFO` | Standard level name for each service's logger. |
| `DATABASE_URL` | `postgresql://dunetrace:dunetrace@localhost:5432/dunetrace` | Postgres connection string. Compose overrides it per service. |
| `APP_VERSION` | falls back to `GIT_COMMIT`, then `dev` | Build identity reported by `dunetrace_build_info` and `/ready`. Set at image build time; published images carry the release tag. |
| `GIT_COMMIT` | unset | Second choice for the value above. |
| `INTERNAL_TOKEN` | empty | Shared secret for service-to-service calls. When set, a matching `x-internal-token` header skips the API-key lookup and takes the customer from `x-customer-id`. Empty leaves self-hosted and dev installs unaffected. |

## Ingest (`services/ingest`)

Receives events at `POST /v1/ingest`, translates OTLP at `/v1/otlp/traces`,
serves the SDK's detector config, and runs retention.

| Variable | Default | Meaning |
|---|---|---|
| `ADMIN_API_KEY` | empty | Operator secret for `POST /v1/keys` (minting the first key on a fresh install) and the `/admin/*` routes. **Empty disables all of them** — the endpoint that mints admin credentials is closed by default, not open. |
| `MAX_BATCH_SIZE` | `500` | Events accepted in one ingest request. Overflow is rejected, not truncated. |
| `INGEST_MAX_BODY_BYTES` | `10485760` (10 MiB) | Cap on the request body for `/v1/ingest` and `/v1/deploy`, enforced before the body is buffered. Above it the service returns `413`. |
| `RATE_LIMIT_REQUESTS` | `60` | Declared in `Settings` as "per IP per minute", but nothing in the service reads it today. Per-client-IP traffic goes through the same per-key limiter as everything else, sized by `RATE_LIMIT_RPM`. Treat it as inert until some code consumes it. |
| `RATE_LIMIT_RPM` | `600` | Fallback requests per minute per API key, used when the key has no stored value. Keys minted through either API are stamped from `DEFAULT_KEY_RATE_LIMIT_RPM`. Each `agent_id` gets 20% of its key's budget by default. This is also the default the limiter is built with, so keyless and `dt_dev_` requests are bounded by it too. |
| `EVENT_RETENTION_DAYS` | `90` | Partitions older than this are dropped, at startup and then daily. See [Operations › Event retention](operations.md#event-retention). |
| `DETECTOR_CONFIG` | `/app/detectors.yml` | Threshold overrides served to SDKs at `GET /v1/detector-config`, so the client-side pass fires at the same thresholds as the worker. A missing file is not an error. |
| `OTLP_MAX_BODY_BYTES` | `10485760` (10 MiB) | Compressed-body cap for `/v1/otlp/traces`. |
| `OTLP_MAX_DECOMPRESSED_BYTES` | `52428800` (50 MiB) | Cap on how far a gzip body may expand, against gzip bombs. |
| `OTLP_MAX_ATTR_CHARS` | `8192` | Longest attribute string kept per field; longer values are truncated. |
| `OTLP_MAX_SPANS_PER_SEC` | `1000` | Per-org span rate, so one org's burst cannot starve another's. |
| `OTLP_MAX_INFLIGHT` | `100` | OTLP batches translated and persisted concurrently. |
| `OTLP_RETRY_BUFFER_BATCHES` | `500` | Depth of the failed-persist retry buffer. Drop-oldest when full. |

## Detector (`services/detector`)

Polls runs, applies the structural detectors, prunes `processed_runs`.

| Variable | Default | Meaning |
|---|---|---|
| `POLL_INTERVAL` | `5` | Seconds between poll cycles. |
| `BATCH_SIZE` | `100` | Runs processed per cycle. |
| `STALL_TIMEOUT_SECS` | `90` | A run with no new events for this long counts as stalled, which is also how a run whose process died converges. |
| `DETECTOR_CONCURRENCY` | `8` | Runs evaluated in parallel. |
| `SHARD_COUNT` | `1` | Number of detector replicas. `1` disables sharding. With `N`, each replica polls runs whose `agent_id` hashes into its bucket. |
| `SHARD_INDEX` | `0` | This replica's bucket, `0 … SHARD_COUNT-1`. Out of range is a startup error. |
| `WATERMARK_GRACE_SECS` | `3600` | Re-scan overlap behind the poll watermark. Effective lookback is up to twice this. **Must be ≥ `STALL_TIMEOUT_SECS`**, or the worker refuses to start. |
| `PRUNE_BATCH_SIZE` | `10000` | Rows per delete batch when pruning `processed_runs`. |
| `METRICS_PORT` | `9101` | `/metrics`, `/ready`, `/health`. `0` disables. |
| `DUNETRACE_CUSTOM_DETECTORS_PATH` | `~/.dunetrace/detectors/` | Directory scanned at startup for Python-class custom detectors. See [Detectors](detectors.md#custom-detectors). |
| `DUNETRACE_OTEL_*` | see [OTel export](#otel-export) | This process emits signal and policy spans through the Python SDK's `otel` module, so it reads the same `DUNETRACE_OTEL_*` block the agent does. Ingest receives OTLP but does not read these — they are not an ingest setting. |

## Alerts (`services/alerts`)

Claims signals, applies alert policies and deduplication, delivers to
Slack/webhook/Linear, sends the weekly digest.

| Variable | Default | Meaning |
|---|---|---|
| `POLL_INTERVAL` | `10` | Seconds between claim cycles. The compose file pins this value literally for the alerts worker (10) and for the semantic worker (15), so `POLL_INTERVAL` in `.env` moves the detector only (`${POLL_INTERVAL:-5}` there); changing the alerts cadence needs a Compose override, not an `.env` line. |
| `BATCH_SIZE` | `50` | Signals claimed per cycle. |
| `SHARD_COUNT` | `1` | Shared with the detector worker. When the two are scaled differently, use `ALERTS_SHARD_COUNT`. |
| `ALERTS_SHARD_COUNT` | falls back to `SHARD_COUNT` | Shard count for the alerts worker only. Set this when the detector runs N replicas but alerts runs one — otherwise that worker alerts only on bucket 0. |
| `ALERTS_SHARD_INDEX` | falls back to `SHARD_INDEX` | This alerts replica's bucket. |
| `CLAIM_TIMEOUT_SECS` | `300` | How long a claim on a signal stays valid. Must exceed the worst-case delivery time for one batch, or a slow-but-alive worker's rows get stolen and delivered twice. |
| `ALERT_DEDUP_WINDOW` | `3600` | Same `(agent_id, failure_type)` silenced for this many seconds after the first alert. `0` disables. |
| `MAX_RETRIES` | `3` | Retries after the initial POST, so up to four requests per destination within one poll (delays of 2 s, 4 s, 8 s). It is per poll, not a total — when every destination fails the claim is released and the signal is retried on the next poll. |
| `RETRY_BACKOFF` | `2.0` | Seconds before the first retry; doubled each retry. |
| `SLACK_WEBHOOK_URL` | empty | Set to enable Slack. Empty means no Slack delivery. |
| `SLACK_CHANNEL` | `#agent-alerts` | Channel used when the webhook does not pin one. |
| `SLACK_MIN_SEVERITY` | `LOW` | Lowest severity that alerts: `LOW`, `MEDIUM`, `HIGH`, `CRITICAL`. |
| `LINEAR_API_URL` | `https://api.linear.app/graphql` | Base URL only; auth, team and project are per-org, stored in `org_alert_integrations`. |
| `WEBHOOK_URL` | empty | JSON POST target for every alert (PagerDuty, custom endpoints, …). |
| `WEBHOOK_SECRET` | empty | HMAC-SHA256 key signing those POSTs. |
| `DETECTORS_YML` | `/app/detectors.yml` | Same file the detector reads through `DETECTOR_CONFIG`, read here for each detector's `alert_policy` block. |
| `SEMANTIC_EVALUATORS_YML` | `/app/docs/config/semantic-evaluators.yml` | Per-evaluator `alert_confidence_floor`. Below the floor a semantic signal is stored but never alerted. Default floor when absent: `0.6`. |
| `DIGEST_ENABLED` | `true` | Weekly digest. It only sends when `SLACK_WEBHOOK_URL` is also set. |
| `DIGEST_DAY` | `0` | `0` = Monday … `6` = Sunday. |
| `DIGEST_HOUR` | `9` | UTC hour. |
| `DASHBOARD_URL` | `https://app.dunetrace.io` | Base for the "View Run" links in Slack. |
| `DUNETRACE_MASTER_KEY` | empty | Must match the Customer API's value exactly — that service encrypts per-org credentials, this one only decrypts. |
| `METRICS_PORT` | `9102` | `/metrics`, `/ready`, `/health`. `0` disables. |

## Semantic evaluation (`services/semantic`)

The LLM-judged Tier 2 evaluators. Off unless enabled.

| Variable | Default | Meaning |
|---|---|---|
| `SEMANTIC_WORKER_ENABLED` | `false` | Master switch. A disabled worker exits 0 and never opens a DB pool, let alone calls an LLM. |
| `POLL_INTERVAL` | `15` | Seconds between evaluation cycles. |
| `BATCH_SIZE` | `100` | Runs claimed per cycle. |
| `SEMANTIC_LLM_PROVIDER` | `openai` | `openai`, `anthropic` or `mistral`; selects the model class the evaluators build. An unrecognised value is a startup error, not a silent fallback. See [Mistral](integrations/mistral.md). |
| `OPENAI_API_KEY` | empty | Key for the `openai` provider. Also read by the Customer API's own LLM features. |
| `ANTHROPIC_API_KEY` | empty | Key for the `anthropic` provider. |
| `MISTRAL_API_KEY` | empty | Key for the `mistral` provider. The SDK's Mistral instrumentation reads your app's own client credentials, not this. |
| `SEMANTIC_ALLOW_CROSS_PROVIDER_SECOND_OPINION` | `false` | Second opinions normally re-run an evaluator on a different vendor's model. With `mistral` that would send run text to a US API on the most important findings, so it stays on Mistral unless this is `true`. |
| `HALLUCINATION_MODEL` | empty | Per-evaluator model override. Empty uses the provider's cost-conscious default. |
| `TASK_COMPLETION_MODEL` | empty | Same. |
| `TASK_UNDERSTANDING_FAILURE_MODEL` | empty | Same. |
| `CONFUSION_LOOP_MODEL` | empty | Same. |
| `SYCOPHANCY_SIGNAL_MODEL` | empty | Same. |
| `OFF_TOPIC_DRIFT_MODEL` | empty | Same. |
| `USER_FRUSTRATION_MODEL` | empty | Same. |
| `METRICS_PORT` | `9103` | `/metrics`, `/ready`, `/health`. `0` disables. |

## External integrations and ElevenLabs (`services/integrations`)

Polls Langfuse / LangSmith / Braintrust and ElevenLabs. Both workers are off
unless enabled.

| Variable | Default | Meaning |
|---|---|---|
| `INTEGRATIONS_WORKER_ENABLED` | `false` | Master switch for the external-evaluation poller. |
| `ELEVENLABS_WORKER_ENABLED` | `false` | Master switch for the ElevenLabs voice-call poller. Independent of the one above. |
| `WAKE_INTERVAL` | `15` | How often the worker checks which orgs are due. Not the same as an org's own `poll_interval_secs` (per integration, default 60). |
| `INTEGRATIONS_METRICS_PORT` | `9104` | `/metrics`, `/ready`, `/health` for the evaluation poller. |
| `ELEVENLABS_METRICS_PORT` | `9105` | Same, for the ElevenLabs poller. Two names because both processes run from one image and a shared name would collide on the bind. |
| `CORRELATION_WINDOW_SECS` | `60` | Half-width of the timestamp window in which a `tts.generated` event may sit from a generation's create time. |
| `CORRELATION_CHAR_TOLERANCE` | `0.10` | Relative character-count tolerance for the fallback match when neither generation id nor exact text is available. |
| `CORRELATION_GIVEUP_SECS` | `3600` | A generation still unmatched after this long is recorded as drift instead of retried forever. |
| `DUNETRACE_MASTER_KEY` | empty | Same key as the Customer API and alerts worker. |

## Customer API (`services/api`)

Key management, explain, fix PRs, policies, integrations, approvals, and the
dashboard's data.

| Variable | Default | Meaning |
|---|---|---|
| `DEFAULT_KEY_RATE_LIMIT_RPM` | `600` | Rate limit stamped on keys created through `POST /v1/keys`. Operator-set, never caller-set — key creation is self-service, so a caller-chosen quota would grant itself. |
| `PAGE_SIZE_DEFAULT` | `50` | Default page size on list endpoints. |
| `PAGE_SIZE_MAX` | `500` | Hard cap on `page_size`. |
| `API_LLM_PROVIDER` | empty | `anthropic`, `openai` or `mistral` for this service's own LLM features (explain, fix diffs, custom-detector translation, issue summarisation). Empty means the first configured key wins, Anthropic first. Distinct from `SEMANTIC_LLM_PROVIDER`. |
| `ANTHROPIC_API_KEY` / `OPENAI_API_KEY` / `MISTRAL_API_KEY` | empty | Keys for the above. |
| `GITHUB_TOKEN` | empty | Legacy single-repo PAT path for opening fix PRs. Used as the fallback when an org has no GitHub App installation. |
| `GITHUB_REPO` | empty | `owner/repo` for that path. |
| `GITHUB_BASE_BRANCH` | `main` | Base branch for fix PRs. |
| `GITHUB_APP_ID` | empty | Per-org GitHub App (recommended path). See [GitHub App](integrations/github-app.md). |
| `GITHUB_APP_PRIVATE_KEY` | empty | The App's PEM, pasted whole with `\n` for newlines. |
| `GITHUB_APP_SLUG` | empty | App slug, used to build the install URL. |
| `SLACK_SIGNING_SECRET` | empty | Verifies Slack interactive callbacks. `POST /v1/slack/callback` carries no API-key dependency — the signature is its only credential, so outside `AUTH_MODE=dev` an unset secret means that route answers `403`. |
| `POLICY_SIGNING_SECRET` | empty | HMAC-SHA256 key for signed remote policies; must equal the agent's `DUNETRACE_POLICY_SECRET`. Until set, a remote policy asking for `stop`, `require_approval`, `ask_human`, `switch_model` or `inject` is downgraded to log-only. See [Policies](policies.md). |
| `DUNETRACE_MASTER_KEY` | empty — **required** to store integration credentials | Fernet key encrypting per-org integration credentials at rest. With it unset `api_svc` refuses to encrypt (`ValueError`, answered as `503` on the routes that write credentials) instead of storing them in plaintext, and the alerts worker cannot decrypt them either. Generate with `python -c "from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())"`. Must match the integrations and alerts workers. |
| `VOICE_PRICING_CONFIG` | `/app/voice-pricing.yml` | Price table used to cost voice runs. |

## Python SDK (`packages/sdk-py`)

Read from the environment by `Dunetrace()` unless a constructor argument supplies
a value; passing `None` never counts as supplying one. For `api_key` and
`policy_secret` an empty string also falls back: `Dunetrace(api_key="")` reads
`DUNETRACE_API_KEY` and then the key inside `DUNETRACE_DSN`, and
`policy_secret=""` reads `DUNETRACE_POLICY_SECRET`. The other options do not
behave that way — `endpoint`, `api_url`, `dsn` and `policy_cache_path` keep an
empty string as given, so `Dunetrace(endpoint="")` sends to `/v1/ingest` with no
host instead of falling back to `DUNETRACE_ENDPOINT`.

| Variable | Default | Meaning |
|---|---|---|
| `DUNETRACE_ENDPOINT` | `http://localhost:8001` | Ingest base URL. Wins over the endpoint inside `DUNETRACE_DSN`; a constructor argument wins over both. |
| `DUNETRACE_DSN` | empty | Endpoint plus key in one string, e.g. `https://key@host:8001`. Fills only the parts that neither a constructor argument nor the environment supplied — it is the fallback, not the authority. |
| `DUNETRACE_API_KEY` | empty | Key sent to ingest. Wins over the key inside `DUNETRACE_DSN`. |
| `DUNETRACE_API_URL` | `http://localhost:8002` | Customer API base URL — a different service from ingest. Used for pack listing and explain calls. Policy bundles and the detector config come from `DUNETRACE_ENDPOINT` (`GET /v1/policies`, `GET /v1/detector-config`), not from here. |
| `DUNETRACE_AGENT_ID` | empty | Default `agent_id` when the run does not set one. Implicit runs fall back to the script name. |
| `DUNETRACE_IMPLICIT_RUNS` | on | `false` turns implicit runs off, so only code inside `dt.run()` is recorded. |
| `DUNETRACE_IMPLICIT_RUN_IDLE_S` | `30` | Seconds of inactivity after which an implicit run closes. Values at or below zero, and anything not a positive number, fall back to the default; the manager clamps to a 1-second minimum (`max(1.0, …)`), which is stricter than the TypeScript SDK's `0.01`. A constructor argument takes precedence over the variable. |
| `DUNETRACE_ATEXIT_TIMEOUT` | `2.0` | Seconds the `atexit` flush may spend shipping buffered events at interpreter exit. |
| `DUNETRACE_MAX_FIELD_CHARS` | `8192` | Longest string kept per field; longer values are truncated before shipping. |
| `DUNETRACE_OMIT_LLM_OUTPUT_TEXT` | off | `1` / `true` / `yes` drops LLM output text from events. Output length still ships, so length-based detectors keep working. |
| `DUNETRACE_QUEUE_PATH` | `~/.dunetrace/queue.db` | SQLite queue used by `DurableRetryEmitter`. Matters on servers with no `HOME`. |
| `DUNETRACE_POLICY_CACHE_PATH` | empty (cache off) | Directory where an agent caches downloaded policies so a process that starts while the policy server is unreachable can still enforce. Nothing is written unless this is set. |
| `DUNETRACE_POLICY_SECRET` | empty | HMAC key verifying signed policy payloads. Must equal the Customer API's `POLICY_SIGNING_SECRET`. |
| `DUNETRACE_POLICY_EVAL_REPORTING` | off | `1` ships one rate-limited `policy.evaluated` event per evaluation, for the dashboard's policy view. Off by default to protect the event budget. |
| `DUNETRACE_SHIP_MAX_RETRIES` | `5` | Retries after the first attempt, so up to six sends per batch before it is dropped with a warning. `0` disables retry entirely. Only retryable failures (`429`, `408`, `5xx`) are ever queued. |
| `DUNETRACE_SHIP_BACKOFF_BASE_S` | `1.0` | First backoff delay in seconds; doubles per attempt and is jittered. |
| `DUNETRACE_SHIP_BACKOFF_CAP_S` | `30.0` | Ceiling on any single backoff, `Retry-After` included — a header asking for longer than this is not honoured. |
| `DUNETRACE_SHIP_MAX_QUEUED_EVENTS` | `10000` | Events the in-memory retry queue may hold; beyond it the oldest queued batches are dropped with a rate-limited warning. |
| `DUNETRACE_CUSTOM_DETECTORS_PATH` | `~/.dunetrace/detectors/` | Read by the detector service, not the SDK; listed here so the two names stay together. |

## OTel export

Read by both SDKs and by the detector process, which emits signal and policy
spans through the Python SDK's own `otel` module. Opt-in; nothing is exported
unless `DUNETRACE_OTEL_ENABLED` is truthy. Ingest receives OTLP trace bodies but
does not read these settings.

| Variable | Default | Meaning |
|---|---|---|
| `DUNETRACE_OTEL_ENABLED` | off | `1` / `true` / `yes` turns export on. |
| `DUNETRACE_OTEL_ENDPOINT` | empty | OTLP endpoint. Required when enabled; export stays off with a warning if it is missing. |
| `DUNETRACE_OTEL_PROTOCOL` | `grpc` | `grpc` or `http/protobuf`. Anything else falls back to `grpc` with a warning. |
| `DUNETRACE_OTEL_HEADERS` | empty | `k1=v1,k2=v2`, e.g. `DD-API-KEY=xxx`. |
| `DUNETRACE_OTEL_SERVICE_NAME` | `dunetrace` | `service.name` resource attribute. |
| `DUNETRACE_OTEL_SAMPLING_RATIO` | `1.0` | Share of runs exported, `0.0`–`1.0`, decided once per run. |
| `DUNETRACE_OTEL_CAPTURE_CONTENT` | on | `false` drops content attributes: tool arguments, request URLs, retrieval queries. |
| `DUNETRACE_ORG_ID` | empty | Optional `dunetrace.org_id` resource label. The server's org is authoritative. |

## TypeScript SDK (`packages/sdk-ts`)

| Variable | Default | Meaning |
|---|---|---|
| `DUNETRACE_ENDPOINT` | `http://localhost:8001` | Ingest base URL. Wins over the endpoint inside `DUNETRACE_DSN`; a constructor option wins over both. |
| `DUNETRACE_DSN` | empty | Endpoint plus key in one string. Fills only the parts no constructor option and no environment variable supplied. |
| `DUNETRACE_API_KEY` | empty | Key sent to ingest. Wins over the key inside `DUNETRACE_DSN`. |
| `DUNETRACE_AGENT_ID` | empty | Default `agent_id`. |
| `DUNETRACE_IMPLICIT_RUNS` | on | `false` turns implicit runs off. |
| `DUNETRACE_IMPLICIT_RUN_IDLE_S` | `30` | Seconds of inactivity after which an implicit run closes. Values at or below zero are ignored; the minimum accepted is `0.01`. |
| `DUNETRACE_OMIT_LLM_OUTPUT_TEXT` | off | Same semantics as the Python variable. |
| `DUNETRACE_QUEUE_PATH` | `~/.dunetrace/queue-ts.db` | SQLite queue for `DurableRetryEmitter`. Deliberately a different filename from Python's, so a mixed deployment sharing `~/.dunetrace/` cannot corrupt the other's queue. |

The `DUNETRACE_OTEL_*` block above applies to this SDK too. There is no
`DUNETRACE_API_URL` here — the TypeScript SDK reads policies from the ingest
endpoint's config route.

## MCP server (`packages/mcp-server`)

| Variable | Default | Meaning |
|---|---|---|
| `DUNETRACE_API_URL` | `http://localhost:8002` | Customer API base URL. |
| `DUNETRACE_API_KEY` | `dt_dev_test` | Key used for those calls. The dev default matches what the quickstart accepts. |
| `DUNETRACE_ENDPOINT` | `http://localhost:8001` | Ingest base URL, used by the server's example client. |
| `DUNETRACE_MCP_READONLY` | `true` | Write tools are withheld unless the value is exactly `0`, `false`, or `no` — note that `off` is **not** accepted and leaves the server read-only. |

## Compose-only

Set by the compose files for their own wiring; no service reads them directly
except through the resulting `DATABASE_URL`.

| Variable | Default | Meaning |
|---|---|---|
| `POSTGRES_USER` | `dunetrace` | Postgres superuser the compose database is initialised with. |
| `POSTGRES_PASSWORD` | none — **required** by `docker-compose.prod.yml` | Threaded into every service's `DATABASE_URL`. The quickstart uses `dunetrace`. |
| `POSTGRES_DB` | `dunetrace` | Database name. |
| `PYTHONPATH` | set per service | Makes the shared `dunetrace_schemas` package importable inside the images. |
| `DASHBOARD_BIND` | `127.0.0.1:` | Host-interface prefix of the dashboard's published port (`"${DASHBOARD_BIND-127.0.0.1:}3000:80"` in the base file): the quickstart keeps it on loopback, an empty value publishes it on every interface. The production override does **not** set it — its usage line asks you to pass `DASHBOARD_BIND=` on the command or put it in `.env` — so a prod stack started without it still has a dashboard only the host can reach. It is the only port the production stack can publish; Postgres, ingest and the customer API keep the base file's `127.0.0.1` bindings. |

## Named but not read

Three `DUNETRACE_`-prefixed strings look like settings but are not. Listed so a
grep of the source does not send you looking for them:

| Name | What it actually is |
|---|---|
| `DUNETRACE_ALLOW_MISSING_TEST_DEPS` | Escape hatch for the SDK's own test suite: it relaxes the import check when the optional test dependencies are absent. No runtime code reads it. |
| `DUNETRACE_INGEST_URL` | Appears only inside a warning message in `buffer.py`. The variable the SDK reads is `DUNETRACE_ENDPOINT`. |
| `DUNETRACE_OTEL_*` | A prefix used in comments; the concrete names are the rows in [OTel export](#otel-export). |

## Where the docs and the code disagreed

Two entries in `.env.example` described a default the code does not use. Both
were corrected in the same change that added this page:

- `SLACK_MIN_SEVERITY` — the comment said `default: HIGH`; `alerts_svc/config.py`
  defaults to `LOW`.
- `DIGEST_ENABLED` — the comment implied the digest is off until enabled; the
  code defaults to `true` (delivery still needs `SLACK_WEBHOOK_URL`).

If you find another mismatch, the code is the source of truth and this page
should be corrected to match it.
