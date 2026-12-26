# Architecture

Dunetrace is a pipeline of independent services communicating through a shared Postgres database — no message broker anywhere. The core pipeline (ingest, detector, alerts, customer API, dashboard) runs structural detection, always on. Two additional workers are optional and disabled by default: `semantic_worker` (LLM-based Tier 2 evaluation, see [Semantic Evaluation Layer](#semantic-evaluation-layer)) and `integrations_worker` (pulls evaluation results from Langfuse/LangSmith/Braintrust, see [External Integration Mode](#external-integration-mode)). Both write into the same `failure_signals` table the core pipeline already uses, so nothing downstream (dashboard, alerts, policies) needs to know which produced a given signal — except policies, which structurally cannot see anything either optional worker writes; see [Detection: Two Independent Paths](#detection-two-independent-paths) and [docs/policies.md](policies.md#structural-signals-only).

---

## System Overview

```
┌───────────────────────────────────────────────────────────────────────────┐
│                              Your Agent                                   │
│                                                                           │
│   Python SDK                        TypeScript / Node.js SDK              │
│   ──────────────────────────────    ─────────────────────────────────     │
│   with dt.run(input) as run:        await dt.run(id, opts, async run => { │
│       run.tool_called(name, {})         run.toolCalled(name, {})          │
│       run.tool_responded(name, …)       run.toolResponded(name, …)        │
│       run.llm_called(model, n)          run.llmCalled(model, n)           │
│       run.llm_responded(…)              run.llmResponded(…)               │
│       run.final_answer()                run.finalAnswer()                 │
│                                     })                                    │
│                                                                           │
│   Framework integrations: LangChain · CrewAI · AutoGen · OTel             │
└──────┬──────────────────────────────┬──────────────────────────┬──────────┘
       │  HTTP POST /v1/ingest        │  stdout NDJSON           │  OTel spans
       │  (202 = committed)           │  (emit_as_json=True)     │  (otel_exporter=…)
       │  (Python + TypeScript)       │  (Python + TypeScript)   │  (Python only)
       ▼                              ▼                          ▼
┌─────────────────────┐  ┌────────────────────────┐  ┌──────────────────────┐
│  Ingest API  :8001  │  │  Loki / Grafana Alloy  │  │  OTel Collector      │
│                     │  │                        │  │  (Tempo / Honeycomb  │
│  POST /v1/ingest    │  │  Promtail pipeline     │  │   / Datadog / Jaeger)│
│  POST /v1/otlp/     │  │  → Grafana dashboards  │  │                      │
│    traces  ◄────────┼──┼──────────────────────── ──┼── Langdock · Dify   │
│  (OTLP/HTTP)        │  └────────────────────────┘  │  OpenLLMetry · any  │
│                     │                               │  OTLP exporter      │
│  validates ·        │                               └──────────────────────┘
│  writes to Postgres │
│  then 202 (or 503   │
│   + Retry-After)    │
└──────────┬──────────┘
           │  writes: events table
           ▼
┌──────────────────────────────────────────────────────────────┐
│                      Postgres                                │
│                                                             │
│   events           failure_signals   processed_runs         │
│   api_keys         issues            digest_log             │
│   conversations     signal_groups     agent_semantic_config  │
└──┬──────────────────┬─────────────────────────┬───────────┬──┘
   │ polls 5s          │ polls 10s                │ polls 15s  │ polls (interval)
   ▼                   ▼                          ▼            ▼
┌───────────┐  ┌───────────────┐  ┌────────────────────┐  ┌─────────────────────┐
│ Detector  │  │ Alerts Worker │  │  Semantic Worker    │  │ Integrations Worker │
│ Worker    │  │               │  │  (optional, off     │  │  (optional, off     │
│           │  │ Fetches       │  │  by default)        │  │  by default)        │
│ Reconstr. │  │ unalerted     │  │                      │  │                     │
│ RunState  │  │ shadow=FALSE  │  │  Adaptive sampling   │  │  Pulls Langfuse /   │
│ Runs 36   │  │ signals       │  │  → DeepEval          │  │  LangSmith /        │
│ detectors │  │ → explain()   │  │  evaluators →        │  │  Braintrust results │
│ Writes    │  │ → Slack /     │  │  failure_signals     │  │  → failure_signals  │
│ signals   │  │ webhook       │  │  (source=semantic)   │  │  (source=provider)  │
└───────────┘  └───────────────┘  └────────────────────┘  └─────────────────────┘

   A fifth worker, ElevenLabs, runs from the SAME image as Integrations with a
   different `command`: it pulls voice-call data and correlates it with runs.
   Optional and off by default, like the two above it. That is why compose
   carries eight app services from seven service directories — `explainer` is a
   library nothing runs, and `integrations` builds two containers.

┌──────────────────────────────────────────────────────────────┐
│                  Customer API  :8002                         │
│                                                             │
│   99 routes across 25 routers — 56 reads, 43 writes          │
│                                                              │
│   GET  /v1/agents            GET  /v1/runs/{id}              │
│   GET  /v1/agents/{id}/runs  GET  /v1/agents/{id}/insights   │
│   POST /v1/signals/{id}/explain   POST /v1/policies          │
│                                                              │
│   Bearer token auth · writes are scope-gated                 │
│   (admin for org config, approve for decisions)              │
└──────────────────────────────────────────────────────────────┘

┌──────────────────────────────────────────────────────────────┐
│                  Dashboard  :3000                            │
│                                                             │
│   Static HTML served by nginx (Docker)                      │
│   Fetches live data from Customer API · auto-refreshes 15s  │
│   Pages: Overview · Runs · Alerts · Analytics · Heatmap     │
│          Agents · Compare runs · Detectors                  │
└──────────────────────────────────────────────────────────────┘
```

---

## Detection: Two Independent Paths

Tier 1 (structural) detectors run in two places, and they are not the same
evaluation seen twice. They serve different purposes, run at different times,
and — since 2.2 — read the **same server-authoritative thresholds**.

```
              ┌──────────────────────────────────────────────────────┐
              │                  Your Agent Process                   │
              │                                                        │
              │  SDK builds RunState in memory as events occur         │
              │                                                        │
PATH 1        │  In-path (policy) pass                                 │
client-side,  │    only when a trigger="signal" policy is active       │
per step      │    run_detectors(state, detectors=<per-agent list>,    │
              │                  context="policy")  after each         │
              │                  tool.called / llm.responded /         │
              │                  tool.responded                        │
              │    → policy action: stop / switch_model / inject /     │
              │      require_approval / log                            │
              │                                                        │
              │  Background thread at run start (one per agent, TTL):  │
              │    GET /v1/policies        → PolicyEngine               │
              │    GET /v1/detector-config → DetectorConfigStore        │
              └───────────────────────────┬────────────────────────────┘
                                          │ events (SDK → ingest)
                                          ▼
              ┌──────────────────────────────────────────────────────┐
              │   Ingest API — writes raw events; serves detectors.yml │
              │   overrides + packs + P75 baselines at                 │
              │   GET /v1/detector-config                              │
              └───────────────────────────┬────────────────────────────┘
                                          │ detector worker polls every 5s
                                          ▼
              ┌──────────────────────────────────────────────────────┐
PATH 2        │  Server-side pass                                      │
server-side,  │  all 38 built-ins + packs + custom detectors           │
after         │  detectors.yml thresholds + P75 baselines              │
ingestion     │  → failure_signals → alerts, dashboard, issues,        │
              │    OTel signal spans (emit_signal_span)                │
              └──────────────────────────────────────────────────────┘
```

| | Path 1 — in-path (policy) | Path 2 — server-side |
|---|---|---|
| Where it runs | Inside the agent process, `run_context.py` | Detector worker, after ingestion |
| When | After each step, **only while a `trigger="signal"` policy is active** for the agent; otherwise never | On the next 5s poll after the run completes or stalls |
| Detectors | The per-agent list from `GET /v1/detector-config` (`dunetrace/detector_config.py::build_detectors`), narrowed to the failure types the active signal policies name; `TIER1_DETECTORS` (34) before the first fetch. Never `PROMPT_INJECTION_SIGNAL`, `HANDOFF_CONTEXT_LOSS`, `DELEGATION_LOOP`, `MEMORY_GROWTH_PATTERN` | All 38 (`_DETECTOR_CLASSES`, an alias of the SDK's `DETECTOR_KEYS`) + registered plugins + enabled packs + JSON custom detectors |
| Thresholds | `detectors.yml` `default` + agent-category overrides, as served by ingest; in-path scan caps can only be lowered | `detectors.yml`, loaded at worker startup |
| Baselines | `baselines` from the same response, copied onto `RunState.baseline_*` before the pass | Computed from `run_baseline_metrics` per run |
| Output | A policy decision — nothing is written to `failure_signals` | `failure_signals` rows |
| Feeds alerts / dashboard? | No | Yes — this is the only path that does |
| Source of truth | No | Yes |

**What the OTel exporter does — and does not — do.** `DunetraceOTelExporter`
turns events into spans. It does **not** run detectors: the
`dunetrace.signal.*` spans a backend shows under a run are emitted by the
server-side path (`emit_signal_span`, parented onto the run's deterministic
root span context) after the detector worker has written the signal. An
SDK-only deployment with no backend gets spans, and no signals.

**Thresholds are server-authoritative.** Every 60s per agent (the same TTL as
the policy bundle), the SDK's background thread pulls
`GET /v1/detector-config?agent_id=…&agent_version=…` from the ingest service:
the `default` + agent-category overrides from `detectors.yml` already mapped
to constructor kwargs, the packs the org has enabled, and the agent's P75
baselines. The parser is shared (`dunetrace_schemas.detector_config`), so
what ingest serves is what the worker instantiates. The SDK builds a fresh
per-agent instance of each in-path detector from its class with those kwargs
overlaid on the in-path instance's own settings, and appends the listed packs'
detectors with class defaults. Two rules keep the client side honest:

- **In-path budget caps may only be lowered by the server, never raised.**
  `UngroundedDestinationDetector` and `UnresolvedAmbiguityDetector` are
  constructed in `TIER1_DETECTORS` with `MAX_SCAN_NS` / `MAX_SURFACE_CHARS` /
  `MAX_ARGS_CHARS` / `MAX_OUTPUT_CHARS` far below their class defaults, and
  every detector has a `MAX_COST_NS`. The in-path pass runs once per step
  *inside the customer's request path* — their latency pays for every byte
  scanned — whereas `detectors.yml` tunes the worker's own instance, which
  has nothing waiting on it. A value that is right server-side can be 50x too
  expensive in-path, so `build_detectors` applies a `BUDGET_CAPS` key only
  when it is lower than what the in-path instance already has.
- **Unknown is skipped, not fatal.** A kwarg this SDK build does not know is
  dropped with one WARNING per (detector, key); an unknown detector or pack
  is ignored at DEBUG; a detector whose constructor rejects the merged kwargs
  falls back to its in-path instance.

**When the fetch fails**, the store keeps whatever it last loaded, or — before
any load — the in-path pass runs the `TIER1_DETECTORS` class defaults exactly
as it always did. The failure is retried on the shared backoff (2s, 4s, 8s,
capped at 15s — `dunetrace/remote_fetch.py::RemoteFetchState`, the same
bookkeeping `PolicyEngine` uses), the first failure in a streak logs WARNING
and recovery logs INFO, and every `policy.evaluated` event carries
`detector_config_stale` / `detector_config_age_s` next to the 1.4
`policy_bundle_stale` / `policy_bundle_age_s` fields, so the dashboard can see
that a policy decision was taken on default thresholds.

**Why both paths exist.** Path 1 is *prevention*: a runtime policy has to see
a tool loop while the run is still going, inside the process that can stop
it, and nothing outside that process can be on that critical path. Path 2 is
*the record*: it is the only place with custom detectors, cross-run
delegation graphs, issue tracking, alerting and digests, and the only writer
of `failure_signals`. Path 1 exists to act; Path 2 exists to be believed.
They still can differ in the small — Path 1 evaluates a run in progress
(`RunState` mid-run, not the final one), narrows the list to the failure
types the active policies name, and keeps its scan caps — but no longer in
the large: a threshold tuned in `detectors.yml` reaches both.
`services/detector/tests/test_client_server_threshold_parity.py` pins that
with golden runs through both lists.

---

## Semantic Evaluation Layer

A third detection path, architecturally distinct from both paths above:
LLM-based judgment for failure modes no regex/arithmetic check can catch
(hallucination, task completion, cross-turn user frustration). Full detail
in [docs/semantic-evaluation.md](semantic-evaluation.md) — this section
covers only how it fits into the system.

```
┌──────────────────────────────────────────────────────────────┐
│                      Postgres                                │
│   events   failure_signals (source='semantic')  ...          │
└────────┬───────────────────────────────────────────────────────┘
         │  polls every 5s (SEMANTIC_WORKER_ENABLED, default off)
         ▼
┌─────────────────────────────────────────────────────────────┐
│   Semantic Worker                                            │
│                                                               │
│   Adaptive sampling (structural-signal runs 100%,            │
│   semantic_critical agents 100%, retrieval runs 20%,         │
│   baseline 5%) → DeepEval evaluators (Hallucination,         │
│   Task Completion) → grouping/dedup → feedback-adjusted      │
│   confidence → optional second opinion (different model)     │
│   → org/agent quota check → failure_signals                  │
└─────────────────────────────────────────────────────────────┘
```

Runs entirely after a run completes — never in the SDK's request path, never
adding latency to your agent. This is *why* [policies](policies.md) (runtime
prevention) can only ever trigger on structural signals: by the time
semantic evaluation sees a run, there's nothing left to prevent.

---

## External Integration Mode

If you already run Langfuse, LangSmith, or Braintrust, `integrations_worker`
pulls their evaluation results in and correlates them to Dunetrace runs via
`trace_id`, writing them into the same `failure_signals` table tagged with
the provider's name as `source`. A synchronous generic push endpoint
(`POST /v1/semantic-signals`) covers evaluation tools without a
dedicated poller. Full detail, including per-provider auth and failure
handling, in [docs/integrations/external-evaluation.md](integrations/external-evaluation.md).

---

## Conversations

`runs` and `conversations` tables (Phase 3.1) group multiple runs under one
multi-turn conversation via an optional `dt.run(conversation_id=...)`
parameter — fully backward compatible, omitting it behaves exactly as
before. This unlocks conversation-level semantic evaluation
(`USER_FRUSTRATION`, which reads the last N runs in a conversation rather
than a single run) and the dashboard's conversation-detail view
([docs/dashboard.md](dashboard.md)). See
[docs/semantic-evaluation.md#conversation-level-evaluation](semantic-evaluation.md#conversation-level-evaluation)
for the sampling/quota details.

---

## SDKs

Two first-class SDKs send events to the same ingest API — runs from either appear together in the dashboard under the same `agent_id`.

| SDK | Install | Entry point |
|---|---|---|
| Python (`dunetrace`) | `pip install dunetrace` | `from dunetrace import Dunetrace` |
| TypeScript / Node.js (`dunetrace`) | `npm install dunetrace` | `import { Dunetrace } from "dunetrace"` |

The Python SDK supports all three output modes (HTTP ingest, Loki NDJSON, OTel spans) and ships framework integrations for LangChain, CrewAI, and AutoGen. The TypeScript SDK supports HTTP ingest and Loki NDJSON (`emitAsJson`); OTel spans are Python-only.

**Framework integrations (Python SDK):**

| Framework | Class | Install |
|---|---|---|
| LangChain / LangGraph | `DunetraceCallbackHandler` | `pip install 'dunetrace[langchain]'` |
| CrewAI 1.x | `DunetraceCrewCallback` | `pip install dunetrace crewai` |
| AutoGen (autogen-agentchat ≥ 0.4) | `DunetraceAutoGenObserver` | `pip install dunetrace autogen-agentchat autogen-ext` |
| OpenLLMetry / OTel receiver | `DunetraceOTelReceiver` | `pip install 'dunetrace[otel]'` |

See the [docs/](.) directory for per-framework integration guides (LangChain, CrewAI, AutoGen, TypeScript, Langdock).

---

## SDK Output Modes

The Python SDK supports three independent output modes that can be combined:

| Mode | How to enable | Destination | Use case |
|---|---|---|---|
| HTTP ingest (default) | `endpoint="http://…"` (default: `http://localhost:8001`) | Ingest API → Postgres → Detector | Full pipeline: detection, alerts, dashboard |
| Loki NDJSON | `emit_as_json=True` | stdout → Promtail/Alloy → Loki | Existing Grafana stack integration |
| OTel spans | `otel_exporter=DunetraceOTelExporter(provider)` | OTel collector → Tempo / Honeycomb / Datadog | Infra metric correlation |

All three modes can be active simultaneously. OTel and NDJSON are zero-cost when disabled.

HTTP ingest is shipped through a pluggable `BatchingEmitter` (see
[dunetrace/emitters.py](../packages/sdk-py/dunetrace/emitters.py)) — the drain
thread hands each batch to whichever emitter is configured. The default is
`HttpBatchingEmitter`, which is what "HTTP ingest" above refers to. To use OTel
or NDJSON without any HTTP ingest (local testing, pure-OTel deployments), pass
`emitter=NoopBatchingEmitter()` explicitly:

```python
from dunetrace import Dunetrace, NoopBatchingEmitter

dt = Dunetrace(emitter=NoopBatchingEmitter(), otel_exporter=my_exporter)
```

This is the one supported way to disable HTTP shipping — there is no
`endpoint=None` special case; an explicit `endpoint` value (including `""`) is
always taken literally rather than silently replaced by a default. Other
built-in emitters:

- `ConsoleBatchingEmitter` — prints each batch as JSON to stdout, once per
  drain cycle. Distinct from `emit_as_json`'s per-event NDJSON stream.
- `FileBatchingEmitter(path)` — appends each batch to a local file. For
  offline/audit trails.
- `DurableRetryEmitter(inner, ...)` — wraps any of the above (most commonly
  `HttpBatchingEmitter`) to survive a backend outage across process restarts.
  See [Failure Modes](#failure-modes) below for the full behavior.

Implement `BatchingEmitter.ship(batch) -> bool` directly for anything else.

The TypeScript SDK supports HTTP ingest and `emitAsJson` (Loki NDJSON). `otel_exporter` is Python-only.

### emit_as_json=True

Writes one Loki-compatible NDJSON line to stdout per event. Fields match Promtail pipeline stages:

```
{"ts":"2026-03-01T12:00:00.123456Z","level":"info","logger":"dunetrace",
 "event_type":"tool.called","agent_id":"my-agent","run_id":"…","step_index":3,
 "payload":{…}}
```

Each line is written atomically under a lock i.e. no interleaving even when the agent is multi-threaded.

### OTel span exporter

`DunetraceOTelExporter` translates `AgentEvent` objects into OpenTelemetry spans in real time:

```
Trace (trace_id = run_id as 128-bit int)
└── Span: "agent_run"         [dunetrace.agent_id, dunetrace.model, …]
    ├── Span: "llm_call"      [gen_ai.request.model, gen_ai.usage.*, …]
    ├── Span: "tool_call"     [dunetrace.tool_name, dunetrace.success, …]
    │   └── SpanEvent: "rate_limit"   (from run.external_signal())
    └── Span: "retrieval"     [dunetrace.index_name, dunetrace.result_count]
```

The exporter does **not** run detectors. Signals appear in the trace as `dunetrace.signal.{failure_type}` child spans emitted by the detector worker (`emit_signal_span`) once the server-side pass has written them, parented onto the run's deterministic root span context; a HIGH/CRITICAL signal marks its span as an error. See [Detection: Two Independent Paths](#detection-two-independent-paths) above.

Orphaned child spans (a `tool_called` with no matching `tool_responded`, e.g. when an exception fires mid-tool) are force-closed with `status = ERROR` so backends visually flag the broken step.

**Resource attributes** are not set by the exporter — they are the caller's responsibility. Pass a `Resource` to the `TracerProvider` before constructing `DunetraceOTelExporter`:

```python
from opentelemetry.sdk.resources import Resource

resource = Resource.create({
    "service.name":           "my-agent-service",
    "service.version":        "0.3.1",
    "deployment.environment": "production",
})
provider = TracerProvider(resource=resource)
```

Without resource attributes, spans appear as an anonymous service in Datadog, Honeycomb, and similar backends. This makes it impossible to filter by agent service in a multi-service environment.

**Known gaps:**

| Gap | Detail |
|---|---|
| Streaming LLM | `llm_called` / `llm_responded` fire once each. Streaming runs produce a single `llm_call` span covering the full stream duration with no per-chunk events — the integration hooks only fire once per completed response, not per chunk. No fix planned. |
| Parallel tool calls | The exporter tracks one open child span per run (`rs.child_span`). If two tools fire concurrently, the first span is orphan-closed (marked ERROR) when the second `tool_called` arrives. Both spans end up in the trace but the first loses response-time precision. Parallel agents (LangGraph `Send`) will see this. |
| Multi-agent W3C trace linking | `parent_run_id` is stored as a span attribute (`dunetrace.parent_run_id`) but child agent runs start a fresh trace with their own `trace_id`. Traces from parent and child agents appear as disconnected in Tempo/Honeycomb. Full W3C `traceparent` propagation is not implemented — callers who need linked traces must propagate the parent span context manually via the standard OTel API. |

### external_signal event type

`run.external_signal("rate_limit", source="openai")` emits an `external.signal` event that does **not** advance the step counter. It records infrastructure context alongside the agent step it coincided with. `SlowStepDetector` checks for coincident external signals within the step's time window and includes them in evidence (`coincident_signals`).

---

## Runtime Policy Evaluation

Policies are evaluated **in the SDK process**, synchronously, during a run — the
only detection/prevention path that runs before a failure completes (see
[docs/policies.md](policies.md)). The engine (`dunetrace.policies`) is split into
three parts:

- **`PolicyEngine` / `Policy`** (`policies/__init__.py`) — loading, HMAC signature
  verification, priority ordering, and the flat `{trigger, operator, value}`
  match (metric/signal/tool-name conditions).
- **Expression conditions** (`policies/expressions.py`, `policies/evaluator.py`) —
  an optional `condition.match` block adds structured comparisons on tool
  arguments (`args.*`), run metadata (`run.*`), and event fields (`event.*`), with
  a 14-operator whitelist, `AND`/`OR` composition (max depth 3), and deterministic
  type coercion. The parser builds an immutable expression tree at load time
  (rejecting unknown operators/paths up front); the evaluator is `eval`-free —
  explicit dict lookups and a whitelist operator table — and runs in well under
  100µs per policy. `matches` patterns that can backtrack catastrophically are
  refused at load (`policies/regex_safety.py`), since the core SDK matches with
  stdlib `re`; with the optional `regex` package installed (`dunetrace[regex]`)
  each match also gets a per-call timeout. `match` and the flat trigger **AND** together. Full reference:
  [docs/policies/condition-expressions.md](policies/condition-expressions.md).
- **Observability** (`policies/observability.py`) — each evaluation can produce a
  structured record (the policy, whether the trigger matched, each condition's
  compared-vs-expected value, the result). Surfaced as DEBUG logs on the
  `dunetrace.policies.evaluation` logger, and — when
  `policy_evaluation_reporting` is enabled — shipped (rate-limited to 100/policy/
  min, sampled beyond) as `policy.evaluated` events through the normal transport.
  Ingest routes these into the `policy_evaluations` table (not `events`), which
  `GET /v1/policies/{id}/evaluations` reads for the "why did/didn't my policy
  fire?" dashboard view.

Raw tool `args` are only available at the `before_tool_call` approval gate
(evaluated before the tool runs); the after-event metric path sees `run.*` /
`event.*` but not `args.*`. Signatures cover the whole `condition` including
`match`; policies using `match` sign under canonical-form version 2 while legacy
policies stay byte-identical at version 1.

---

## Service Responsibilities

### Ingest API (port 8001)

The entry point for all SDK traffic. Its only job is to accept events as fast as possible and not lose them.

- Validates the event schema (Pydantic)
- Authenticates via `api_keys` table and resolves the caller's `org_id`; every event is tagged with it before being written — see [Database Schema](#database-schema)
- Writes the batch to Postgres, then returns `202 Accepted` — the 202 is a promise that the events are committed
- A store failure or a row shortfall returns `503` with a `Retry-After` header (5s) and a generic detail. Nothing is acknowledged that was not written, so the batch is safe to re-send whole; whether the SDK does so depends on its emitter — see [Failure Modes](#failure-modes)
- An API key that could not be checked (no pool, connection refused or lost, lookup timeout) is also a `503` with `Retry-After`, on every authenticated ingest route and on the Customer API. `401` means the lookup ran and found no active key, or no key was sent. The difference matters because SDKs drop a batch on `401`
- Never does any detection logic
- `POST /v1/deploy` — accepts deploy markers from `dt.mark_deploy()` and writes to the `deploy_events` table synchronously (no background task; deploy markers are rare and low-volume)

**Why write before the 202?** It used to be the other way round — 202 first, persistence in a `BackgroundTask`, every failure swallowed into a log line — so a DB outage looked like success to the SDK, which then discarded its only copy of the events. The extra DB round-trip sits in the SDK's background drain thread, never in the agent's own path, so agent latency is unchanged. A re-sent batch is safe: `insert_events` drops events whose `event_id` is already stored, and the route treats a short row count that is fully explained by already-stored `event_id`s as accepted rather than lost (so a batch whose 202 was lost in transit does not become a permanent 503). `POST /v1/otlp/traces` is different by design: OTel exporters expect a fast 200 and retry on their own, so it keeps its buffer-and-retry contract (`PersistRetry`).

**EventStore abstraction** (`services/ingest/ingest_svc/db/event_store.py`) — the write path (`insert_events`) and retention (`prune_old_events`) sit behind an `EventStore` interface, swapped via `get_event_store()`/`set_event_store()`. `PostgresEventStore` (the default) delegates to the same partition-aware functions in `db/postgres.py` described below; `InMemoryEventStore` is a fully in-process fake for tests that want to assert on what actually got "written" rather than mocking a free function. This covers only ingest_svc's own write path — the four read-side services (detector, alerts, api, explainer) each query Postgres directly and are intentionally left alone; introducing a shared cross-service storage interface would cross a boundary this codebase keeps deliberately separate (see System Overview: "communicate only through a shared Postgres database", no shared business logic beyond the SDK/schemas packages).

Partition creation (`_ensure_event_partitions`) is *not* part of the abstract `EventStore` contract — it's a Postgres-specific detail of how `PostgresEventStore` stays ready to receive writes, not a concept every backend would even have.

Retention enforcement runs on a daily background loop (`main.py::_prune_loop`, `EVENT_RETENTION_DAYS` env var, default 90) that calls `get_event_store().prune_old_events(...)` — this loop is what actually invokes the partition-dropping logic described under [Partitioning & Retention](#partitioning--retention); before it existed, `prune_old_events()` was implemented and tested but never called from anywhere, so partitions accumulated indefinitely.

**OTLP/HTTP receiver** (`POST /v1/otlp/traces`, `routers/otlp.py` + `otel.py`) — lets any OTel-instrumented agent (an OTel Collector, or any `OTLPSpanExporter`) send traces directly, no Dunetrace SDK required. Accepts both `application/x-protobuf` (the default for most real-world OTLP senders) and `application/json`, either gzip-compressed or not:

- `protobuf_to_resource_spans()` parses an `ExportTraceServiceRequest` via `google.protobuf.json_format.MessageToDict()`, which already produces the exact proto3 JSON mapping — the same `resourceSpans`/`scopeSpans`/`spans` shape a JSON request body has — so `otlp_to_events()` needs no protobuf-specific code path. The one correction needed: `MessageToDict` base64-encodes `bytes` fields (`traceId`/`spanId`/`parentSpanId`), but the OTLP spec's own JSON convention (and the rest of this module) uses plain hex — `_fix_ids_to_hex()` corrects that in place after parsing.
- Gzip (`Content-Encoding: gzip`) is decompressed before format detection, for both protobuf and JSON bodies.
- Rate-limited the same as `/v1/ingest`/`/v1/deploy` (see [Rate Limiting](#rate-limiting)) — bucketed by the `Authorization: Bearer` header directly, since OTLP auth isn't a JSON body field the way ingest's is.
- Writes through the same `EventStore` abstraction as `/v1/ingest`.
- `otlp_to_events()` processes each resourceSpan and each trace inside its own `try/except` — a single malformed one is logged and skipped, so it can't cost every other valid trace in the same batch (an OTel Collector commonly batches spans from many concurrent runs into one export).

---

### Detector Worker

A background polling loop that runs every 5 seconds. It is the only process that runs detection logic.

1. Fetches runs completed since last poll (terminal events `run.completed` or `run.errored`) plus any runs that have stalled (no new events for `STALL_TIMEOUT_SECS`, default 90s)
2. Checks `processed_runs` to skip already-processed runs
3. Reconstructs `RunState` by fetching and replaying all events for each run
4. Runs all 38 structural detectors against the `RunState` (`_DETECTOR_CLASSES` in `detector_svc/detectors.py`), then any active custom detectors and any detectors belonging to a pack this org has enabled. Three of the 38 don't evaluate off `RunState` alone: `PROMPT_INJECTION_SIGNAL` is detected by the SDK on raw input at run-start and embedded in the `run.started` payload, so the worker extracts it from there; `HANDOFF_CONTEXT_LOSS` and `DELEGATION_LOOP` need a second run's data and are evaluated against the cross-run delegation graph (`_handoff_signal_from_parent` / `_delegation_signal_from_chain` in `worker.py`)
5. Writes any `FailureSignal` rows to Postgres
6. Updates the `issues` table: UPSERTs an issue row for each live signal fired (`upsert_fired_issues`) and increments the clean-run counter for any open issues that did not fire this run (`advance_clean_runs`). An issue auto-resolves after 5 consecutive clean runs. Issue tracking failures are caught and logged — they do not affect run processing.
7. Marks the run as processed

Signals are written with `shadow=TRUE` unless the detector is in `LIVE_DETECTORS`.

**Why polling instead of streaming?** Simplicity and reliability. A polling worker requires no message broker, survives restarts gracefully, and is trivial to reason about. At current scale (sub-100 runs/sec), 5-second polling latency is acceptable. ClickHouse and Kafka are future considerations.

**Horizontal scaling:** Set `SHARD_COUNT=N` and run N replicas each with a distinct `SHARD_INDEX`. Each replica polls only its `agent_id` hash bucket. See [Worker Sharding](#worker-sharding) below.

**Poll watermark.** Run discovery is bounded by a persisted per-shard watermark
(`detector_watermarks`). Without it the queries have no lower time bound, so each
5-second poll rescans every terminal event in the whole retention window and
anti-joins it against `processed_runs` — work proportional to *total history*
rather than to new runs. It also defeats the `events` partitioning: the partition
key is `received_at`, and a predicate that never mentions `received_at` can't
prune, so the hottest queries in the system touch every partition.

Two details make the bound safe:

- The window is expressed as *"runs touched by a recent event"*, not *"terminal
  events that are recent"*. Those differ for late-arriving events: a straggler on
  an old run has a new `received_at` but its run's terminal event is old, so
  filtering on the terminal event's timestamp would silently stop re-detecting
  those runs. Selecting the `run_id` set first keeps that path intact while still
  pruning.
- The watermark advances **only after a poll that drained its backlog** (neither
  query hit its `LIMIT`). A full batch means more work sits behind it, and moving
  the window forward would step over runs that were never processed. This is also
  what makes downtime safe: the watermark is persisted and stays put while the
  worker is down, so a restart sees the whole backlog rather than skipping it.

A `NULL` watermark means "never drained" and reproduces the original unbounded
scan — correct for a first poll, which may have arbitrarily old pending work, and
self-correcting after one drained cycle.

| Env var | Default | Description |
|---|---|---|
| `WATERMARK_GRACE_SECS` | `3600` | Re-scan overlap. Effective lookback is up to 2× this. Must be `>= STALL_TIMEOUT_SECS` or the worker refuses to start — a smaller grace could advance the watermark past a run before it qualifies as stalled |

---

### Semantic Worker (optional, disabled by default)

A background polling loop, same shape as Detector Worker (poll `events` every
5s, track handled runs in its own table) but for LLM-based Tier 2 evaluation.
See [Semantic Evaluation Layer](#semantic-evaluation-layer) above and
[docs/semantic-evaluation.md](semantic-evaluation.md) for full detail.

1. Fetches completed/errored runs not yet seen (`semantic_processed_runs`)
2. Adaptive sampling decides whether to evaluate this run at all — recorded
   even when skipped, so a skipped run isn't re-considered every poll
3. For sampled runs: runs configured evaluators, groups findings into
   recurring patterns, applies accumulated false-positive feedback, gets a
   second opinion for HIGH-severity findings where configured, enforces
   per-agent and org-wide monthly quotas
4. Writes findings to `failure_signals` tagged `source='semantic'`

Enable with `SEMANTIC_WORKER_ENABLED=true`. Off by default — every other
service behaves identically without it.

---

### Integrations Worker (optional, disabled by default)

A background polling loop that pulls evaluation results from connected
Langfuse/LangSmith/Braintrust integrations and correlates them to Dunetrace
runs via `trace_id`. See [External Integration Mode](#external-integration-mode)
above and [docs/integrations/external-evaluation.md](integrations/external-evaluation.md)
for full detail, including the generic push endpoint
(`POST /v1/semantic-signals`), which is served by the Customer API
directly rather than this worker, since it's a synchronous customer-facing
call, not a background poll.

1. For each connected, due-for-poll integration: fetches new evaluation
   results since the last successful poll
2. Correlates each result to a run via `trace_id`
3. Writes matched results to `failure_signals` tagged `source={provider}`
4. Tracks `consecutive_failures` per integration; a provider down past 30
   minutes writes an internal `EXTERNAL_INTEGRATION_DOWN` operational signal
   (shadow-only) rather than failing silently or affecting any other
   integration

---

### Explain Layer (library, not a service)

Not a separate process i.e. imported as a library by both the alerts worker and the customer API.

Takes a `FailureSignal` and returns an `Explanation` in under 1ms. Uses deterministic string templates, not LLM calls. The template for each failure type interpolates actual evidence values (tool names, counts, patterns) into pre-written text.

Why no LLM? Three reasons: latency (templates are instant), cost (zero per-signal API cost), and consistency (same signal → same explanation, makes testing and debugging predictable).

---

### Alerts Worker

A background polling loop that runs every 10 seconds. It is the only process that sends external notifications.

1. Fetches unalerted signals (`shadow=FALSE AND alerted=FALSE`)
2. Fetches rate context for each signal via `fetch_signal_rate_context(agent_id, failure_type)` — concurrent `asyncio.gather` call, one per signal
3. Calls `explain(signal, rate_context=...)` on each signal — rate context is attached to the `Explanation` and rendered as a one-line summary in the Slack alert
4. Formats for Slack (Block Kit) or webhook (signed JSON)
5. Posts via HTTP with exponential backoff retry (up to 3 attempts)
6. Marks signals as `alerted=TRUE` only after at least one destination succeeds
7. After each poll cycle, calls `send_weekly_digest()` — checks whether it's the configured day/hour, whether a digest was already sent within the last 6 days (via `digest_log`), and if so, fetches 7-day aggregate data and sends a Slack Block Kit summary. Digest errors are caught and logged — they do not affect signal delivery.

**At-least-once delivery:** If the worker crashes between sending and marking, the signal will be re-sent on restart. Receivers should treat `(run_id, failure_type, detected_at)` as the idempotency key.

---

### Customer API (port 8002)

A FastAPI service — 99 routes across 25 routers, not counting the `/health`,
`/ready` and `/metrics` probes. Powers the dashboard and any
customer integrations. It is **not read-only**: 43 of those routes are
`POST`/`PUT`/`PATCH`/`DELETE`, and some of them change what a live agent does.
`POST /v1/policies` is the sharpest — a `stop` policy terminates real runs as
soon as the SDK next pulls policies — alongside `POST /v1/keys` (mints
credentials) and `POST /v1/approvals/{id}/decision` (releases a blocked agent).

- Nearly every endpoint requires `Authorization: Bearer <api_key>`. Four routers
  are mounted without the router-level dependency, each for a stated reason:
  `packs` (`GET /v1/packs` is a static catalog with no org context; its other
  three endpoints declare `Depends(require_org)` individually), `slack` and
  `linear_webhook` (inbound webhooks, authenticated by the provider's own request
  signature rather than a Dunetrace key), and `github_integration` (`/callback`
  is GitHub's own browser redirect and carries no key; its other four endpoints
  declare `Depends(require_org)` individually). The three probes — `/health`,
  `/ready`, `/metrics` — are unauthenticated by design and are for the internal
  network only
- **Writes are scope-gated** on top of authentication (`api_svc/auth.py`'s
  `require_scope`). `admin` gates every org-wide config write — API keys, policy
  writes and toggles, custom detectors, packs, org settings and every integration
  config route; `approve` gates `POST /v1/approvals/{id}/decision`, because the
  agent being gated holds an ingest key and would otherwise be able to open its
  own gate. A key can mint at most the scopes it already holds, and an absent
  scope list fails closed to ingest-only. Reads stay ingest-accessible.
  `services/api/tests/test_scope_enforcement.py` walks the live route table and
  fails the build if a write under a managed prefix lacks its scope
- In `AUTH_MODE=dev`, no token is required: the Customer API resolves every request to the default org with `admin`, and ingest accepts an empty or `dt_dev_…` key as the default org (any other key is still verified, so a real key from another deployment gets a 401). **`AUTH_MODE` defaults to `prod`** in both the ingest and customer API — dev mode disables authentication outright, so it has to be opted into explicitly. The quickstart compose file sets `AUTH_MODE: ${AUTH_MODE:-dev}` with every port bound to loopback; `docker-compose.prod.yml` pins `ENV=prod` and `AUTH_MODE=prod` on every service, and each service refuses to start with `ENV=prod` and `AUTH_MODE=dev` (`dunetrace_schemas.deploy_guard`). Both services key dev mode on `AUTH_MODE` alone — see docs/operations.md, "Deploying".
- All signal responses include the full explanation (title, what, why, fixes)
- Pagination via `offset` / `limit` query params

**Endpoint reference:**

| Endpoint | Description |
|---|---|
| `GET /v1/agents` | List all agents with run counts, signal counts, critical/high counts, and failure type breakdown |
| `GET /v1/agents/{id}/runs` | Paginated run list for an agent — summary fields only (no events) |
| `GET /v1/agents/{id}/signals` | Paginated signal list with full explanations. Accepts `severity`, `failure_type`, `include_shadow` filters |
| `GET /v1/agents/{id}/insights` | Aggregated analytics: input hash patterns, signal trends by day, version stats, time-to-first-tool percentiles, hourly signal distribution. Also returns `failure_rates` (daily affected/total per failure type), `systemic_patterns` (7-day rate + `is_systemic` flag), and `deploy_events` (last 90 days of deploy markers) — the data powering the Health Record and Deploy Timeline panels |
| `GET /v1/agents/{id}/issues` | Open/resolved issue list for an agent. Accepts optional `status` filter (`open`, `resolved`, `reopened`). Returns id, failure_type, status, first_seen, last_seen, resolved_at, affected_runs, clean_runs_since |
| `GET /v1/runs/{id}` | Full run detail — metadata, all events, all signals with explanations |
| `POST /v1/signals/{id}/explain` | Root-cause analysis, fully native — built from Dunetrace's own events, no external tracing system involved. Returns `fix_category` (`dunetrace_native`, with a deterministic `suggested_policy`; or `customer_code`, with LLM-generated `fix_content`/`fix_patch`), plus `root_cause` and `apply_blocked`. Requires one of `ANTHROPIC_API_KEY`, `OPENAI_API_KEY` or `MISTRAL_API_KEY` in env; `API_LLM_PROVIDER` pins which, and a pinned provider whose key is missing is an error rather than a fall-through to another vendor |
| `POST /v1/signals/{id}/open-pr` | For `customer_code` / `code_change` fixes only: opens a draft GitHub PR. Auth resolves per-org GitHub App installation first, else the legacy global `GITHUB_TOKEN`/`GITHUB_REPO` — see [docs/integrations/github-app.md](integrations/github-app.md). When two-tier source mapping resolves a real file, the PR edits it directly (diff computed via `difflib` from real before/after content, not LLM-authored); otherwise falls back to a `dunetrace-fixes/signal-{id}.md` summary file. Records the fix in the `fixes` table. Blocked for `PROMPT_INJECTION_SIGNAL` (returns 403) and when GitHub isn't configured (503). `dunetrace_native` fixes (a `suggested_policy`) are applied via the existing `POST /v1/policies` instead, after user confirmation — no separate endpoint. `prompt_addition` fixes have no automated apply path — always a manual copy |
| `GET /v1/orgs/integrations/github/install-url`, `.../callback`, `POST`/`GET`/`DELETE /v1/orgs/integrations/github` | Per-org GitHub App install flow and repos/reviewers config — see [docs/integrations/github-app.md](integrations/github-app.md) |
| `POST`/`GET`/`DELETE /v1/agents/{agent_id}/source-config` | Tier-1 explicit source mapping (`repo`, optional `file_path`) for an agent — see [docs/integrations/github-app.md](integrations/github-app.md#source-mapping-which-repofile-does-a-signal-correspond-to) |
| `POST /v1/signals/{id}/record-copy` | Record a clipboard-path fix in the `fixes` table |
| `GET /v1/signals/{id}/fix-status` | Return fix history and recurrence verdict (`verified / likely_fixed / still_occurring / insufficient_data`) |
| `GET /health` | Liveness only — `{"status":"ok","version":…}` with **no** database round-trip, so it never fails while the process serves HTTP. Unauthenticated, hidden from `/docs` |
| `GET /ready` | Readiness — 200 when the database answers `SELECT 1` and the applied `schema_version` is at least this build's `CURRENT_SCHEMA_VERSION`; 503 with the same body (`db`, `schema_version`, `required`, `pool`) otherwise. This is what the compose healthcheck targets. Unauthenticated, hidden from `/docs` |
| `GET /metrics` | Prometheus exposition — request counts and latency by templated route, LLM call counts and latency by provider, build and schema version. Unauthenticated, internal network only. Catalogue in [docs/operations.md](operations.md#observability-probes-and-metrics) |

**Signal endpoints** accept an optional `include_shadow` query parameter:

```
GET /v1/agents/{id}/signals?include_shadow=true
```

When `include_shadow=false` (default), only live signals (`shadow = FALSE`) are returned — the same set that triggers alerts. When `true`, shadow signals are included and each signal object contains a `shadow: bool` field. The dashboard fetches with `include_shadow=true` and renders shadow signals separately with a dashed border + SHADOW badge in the Alerts page.

---

### Dashboard (port 3000)

A single-page HTML app served by nginx (Docker). No build step — plain HTML/CSS/JS fetching from the Customer API with `Authorization: Bearer <api_key>`.

Auto-refreshes every 15 seconds. All data is computed client-side from the API responses (no server-side rendering).

**Pages:**

| Page | Data sources | Key behaviour |
|---|---|---|
| Overview | `/v1/agents` + per-agent runs + signals | Stat cards with configurable trend deltas (1h / 24h / 7d). Risk Trend bar chart (24 hourly buckets). **Step Drift panel** — 24-bar sparkline of avg step count per hour vs 7-day baseline; dashed green baseline line; WARNING ZONE badge when 24h avg exceeds baseline by >20%; current / baseline / trigger stats. **Failure Posture gauge** — half-circle SVG gauge with gradient fill and needle at avg confidence; rows for daily signals, avg confidence, false positive rate. **Top Failure Drivers** — ranked by signal count, grouped by agent + failure type; shows wasted steps estimate, avg confidence, severity. **Agent Signal Drift** — horizontal bar per agent showing 24h signal rate vs 7-day baseline, red/amber/green by direction. Top failure patterns with ↑↓ vs prior period. Live run feed. |
| All Runs | Per-agent `/runs` | Sortable table; click any row to open run detail |
| Alerts | Per-agent `/signals?include_shadow=true` | Live signals grouped by failure type. Shadow signals in a separate section with dashed border + SHADOW badge |
| Analytics | `/v1/agents` | Cross-agent totals, top failure patterns, per-agent breakdown |
| Risk Heatmap | `/v1/agents` (failure_types field) | Failure type × agent intensity grid |
| Agents | `/v1/agents` + per-agent runs | Health cards: failure rate %, dominant pattern, run/signal counts, shadow signal count |
| Compare Runs | Per-agent runs + signals | Side-by-side panel for any two runs — metrics diff, signal diff, new/resolved failure types |
| Detectors | Static | Threshold sliders (UI only; edit `detectors.yml` to apply) |

**Run detail panel** (opened from any run row) fetches `/v1/runs/{id}` and per-agent signals, then renders three tabs:

- **Analysis** — step timeline, signal score cards, plain-English explanation + suggested fix from the explain layer
- **Run graph** — SVG node graph built from raw events: green = LLM, orange = tool (ok), red = looping tool call, blue = start/end. Loop clusters highlighted with dashed outline.
- **Event log** — all events in order, expandable to full payload, including raw content fields (args, input, output).

**Shadow signal rendering** — the dashboard fetches all signals with `?include_shadow=true` and splits them client-side: `shadow=false` signals feed the normal alert groups; `shadow=true` signals feed the shadow section in Alerts and the shadow count badge on agent health cards.

---

## Database Schema

Every table below carries `org_id` —
the primary tenancy dimension. `agent_id` is secondary and org-scoped: one org can
have many agents, discovered dynamically as they send their first events. Every
query filters `org_id` first, `agent_id` second.

```sql
-- Tenant root. One org per self-hosted install by default ('default'),
-- or many orgs for a multi-tenant deployment built on this backend.
CREATE TABLE organizations (
    id          TEXT PRIMARY KEY,
    name        TEXT        NOT NULL,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- API key → org mapping. A key is NOT bound to a single agent_id — see the
-- "Security posture change" section of the multi-tenancy migration guide.
CREATE TABLE api_keys (
    key            TEXT PRIMARY KEY,
    org_id         TEXT        NOT NULL REFERENCES organizations(id),
    active         BOOLEAN     NOT NULL DEFAULT TRUE,
    rate_limit_rpm INTEGER     NOT NULL DEFAULT 600,
    created_at     TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- Deploy markers: one row per dt.mark_deploy() call
CREATE TABLE deploy_events (
    id           BIGSERIAL PRIMARY KEY,
    org_id       TEXT        NOT NULL,
    agent_id     TEXT        NOT NULL,
    version      TEXT        NOT NULL,
    deployed_at  TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    meta         JSONB       NOT NULL DEFAULT '{}'   -- arbitrary key/value (commit, env, …)
);

-- All agent events, raw.
-- Partitioned by received_at (monthly range partitions).
-- PRIMARY KEY is composite (id, received_at) as Postgres requires the partition
-- key in the PK.  No other table uses events.id as a FK — cross-table joins
-- use run_id (TEXT) — so the composite PK is safe.
CREATE TABLE events (
    id             BIGSERIAL        NOT NULL,
    batch_id       TEXT             NOT NULL,
    event_type     TEXT             NOT NULL,
    run_id         TEXT             NOT NULL,
    org_id         TEXT             NOT NULL,
    agent_id       TEXT             NOT NULL,
    agent_version  TEXT             NOT NULL,
    step_index     INTEGER          NOT NULL,
    timestamp      DOUBLE PRECISION NOT NULL,   -- unix epoch, from SDK
    payload        JSONB            NOT NULL,
    parent_run_id  TEXT,
    received_at    TIMESTAMPTZ      NOT NULL DEFAULT NOW(),
    PRIMARY KEY (id, received_at)
) PARTITION BY RANGE (received_at);

-- Detected failures
CREATE TABLE failure_signals (
    id             BIGSERIAL PRIMARY KEY,
    failure_type   TEXT        NOT NULL,
    severity       TEXT        NOT NULL,
    run_id         TEXT        NOT NULL,
    org_id         TEXT        NOT NULL,
    agent_id       TEXT        NOT NULL,
    agent_version  TEXT        NOT NULL,
    step_index     INTEGER     NOT NULL,
    confidence     REAL        NOT NULL,
    evidence       JSONB       NOT NULL,
    detected_at    TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    shadow         BOOLEAN     NOT NULL DEFAULT TRUE,   -- TRUE = stored-only (not alerted); FALSE = live
    alerted        BOOLEAN     NOT NULL DEFAULT FALSE   -- set to TRUE after alerts worker delivers
);

-- Prevents detector from reprocessing completed runs
CREATE TABLE processed_runs (
    run_id         TEXT PRIMARY KEY,
    org_id         TEXT        NOT NULL,
    agent_id       TEXT        NOT NULL,
    agent_version  TEXT        NOT NULL,
    processed_at   TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    signal_count   INTEGER     NOT NULL DEFAULT 0,
    trigger        TEXT        NOT NULL   -- "completed" | "errored" | "stalled"
);

-- Cross-run issue tracker: one row per (org_id, agent_id, failure_type)
CREATE TABLE issues (
    id               BIGSERIAL    PRIMARY KEY,
    org_id           TEXT         NOT NULL,
    agent_id         TEXT         NOT NULL,
    failure_type     TEXT         NOT NULL,
    status           TEXT         NOT NULL DEFAULT 'open',   -- open | resolved | reopened
    first_seen       TIMESTAMPTZ  NOT NULL DEFAULT NOW(),
    last_seen        TIMESTAMPTZ  NOT NULL DEFAULT NOW(),
    resolved_at      TIMESTAMPTZ,
    affected_runs    INTEGER      NOT NULL DEFAULT 1,
    clean_runs_since INTEGER      NOT NULL DEFAULT 0,
    UNIQUE (org_id, agent_id, failure_type)
);

-- Prevents weekly digest from re-sending within a 6-day window, per org
CREATE TABLE digest_log (
    id          BIGSERIAL    PRIMARY KEY,
    org_id      TEXT         NOT NULL,
    digest_type TEXT         NOT NULL DEFAULT 'weekly',
    sent_at     TIMESTAMPTZ  NOT NULL DEFAULT NOW()
);

-- Records every autofix action (clipboard copy or GitHub PR)
CREATE TABLE fixes (
    id                    BIGSERIAL    PRIMARY KEY,
    run_id                TEXT         NOT NULL,
    signal_id             BIGINT       NOT NULL,
    org_id                TEXT         NOT NULL,
    fix_content           TEXT         NOT NULL,
    fix_type              TEXT         NOT NULL DEFAULT 'prompt_addition',
    applied_via           TEXT         NOT NULL,   -- 'github_pr' or 'clipboard'
    langfuse_prompt_name  TEXT,                    -- historical column name — unused since the Langfuse
                                                    -- apply-fix integration was removed; always null now
    langfuse_version      INTEGER,                 -- historical column name — reused to store the GitHub
                                                    -- PR number when applied_via='github_pr'
    applied_at            TIMESTAMPTZ  NOT NULL DEFAULT NOW()
);

-- User-defined detectors (plain-English description → structured config via LLM)
CREATE TABLE custom_detectors (
    id                BIGSERIAL    PRIMARY KEY,
    org_id            TEXT         NOT NULL,
    agent_id          TEXT         NOT NULL DEFAULT '*',
    name              TEXT         NOT NULL,
    description       TEXT         NOT NULL,
    config_json       JSONB        NOT NULL,
    status            TEXT         NOT NULL DEFAULT 'shadow',   -- shadow | active | paused
    created_at        TIMESTAMPTZ  NOT NULL DEFAULT NOW(),
    total_runs        INTEGER      NOT NULL DEFAULT 0,
    shadow_fire_count INTEGER      NOT NULL DEFAULT 0
);

-- Per-run evaluation outcomes for custom detectors
CREATE TABLE custom_detector_results (
    id           BIGSERIAL    PRIMARY KEY,
    detector_id  BIGINT       NOT NULL REFERENCES custom_detectors(id) ON DELETE CASCADE,
    org_id       TEXT         NOT NULL,
    run_id       TEXT         NOT NULL,
    agent_id     TEXT         NOT NULL,
    fired        BOOLEAN      NOT NULL,
    evaluated_at TIMESTAMPTZ  NOT NULL DEFAULT NOW()
);

-- False-positive suppression state per (org_id, agent_id, failure_type)
CREATE TABLE agent_detector_overrides (
    org_id           TEXT        NOT NULL,
    agent_id         TEXT        NOT NULL,
    failure_type     TEXT        NOT NULL,
    fp_count         INTEGER     NOT NULL DEFAULT 0,
    confidence_floor FLOAT       NOT NULL DEFAULT 0.0,
    silenced         BOOLEAN     NOT NULL DEFAULT FALSE,
    updated_at       TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (org_id, agent_id, failure_type)
);

-- Alert dedup window state per (org_id, agent_id, failure_type)
CREATE TABLE alert_dedup (
    org_id           TEXT        NOT NULL,
    agent_id         TEXT        NOT NULL,
    failure_type     TEXT        NOT NULL,
    last_alerted_at  TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    suppressed_count INTEGER     NOT NULL DEFAULT 0,
    PRIMARY KEY (org_id, agent_id, failure_type)
);
```

### Schema ownership

**Every table touched by more than one service is declared in
`packages/schemas-py/dunetrace_schemas/migrations.py`, and nowhere else.** A
single-owner table stays inline in that service's own schema-init as
`CREATE TABLE IF NOT EXISTS`. Two declarations of one table — two services, or
migrations plus a service that never deleted its copy — is the
"whichever service starts first wins" contract the migration runner exists to
replace, and an `ALTER TABLE … ADD COLUMN` in a service on a table that service
does not declare (a *stray column*) is the same problem one column at a time:
that column belongs in a new migration. An index lives with its table's
declaration for the same reason: `idx_events_tts_correlation` serves the
ElevenLabs worker's query but is ingest's DDL, because `events` is ingest's —
created from the worker, guarded on the table existing, a worker-first boot
ran without it until that worker's next restart.

Where each table lives (migrations 1–12):

- **Migrations (shared)** — `organizations`, `api_keys`, `runs`,
  `processed_runs`, `failure_signals`, `fixes`, `policies`,
  `policy_evaluations`, `custom_detectors`, `custom_detector_results`, `packs`,
  `org_enabled_packs`, `run_state_metrics`, `org_alert_integrations`,
  `linear_issue_signals`, `signal_groups`, `signal_group_members`,
  `signal_group_overrides`, `org_semantic_evaluation_usage`,
  `semantic_evaluation_log`, `external_evaluation_integrations`,
  `external_evaluation_processed`, `elevenlabs_integrations`,
  `elevenlabs_generations`, `issues`, and `schema_version` itself.
- **Ingest** (`services/ingest/ingest_svc/db/postgres.py`) — `events` (and its
  monthly partitions), `deploy_events`, `rate_limit_workers`,
  `agent_rate_quotas`, `otel_receiver_stats`.
- **Detector** (`services/detector/detector_svc/db.py`) — `conversations`,
  `run_processing_failures`, `run_baseline_metrics`,
  `agent_destination_baseline`, `detector_watermarks`.
- **Customer API** (`services/api/api_svc/db/queries.py`) — `policy_audit_log`,
  `agent_detector_overrides`, `signal_feedback`, `github_install_states`,
  `org_github_integrations`, `agent_source_config`, `approvals`.
- **Alerts** (`services/alerts/alerts_svc/db.py`) — `digest_log`, `alert_dedup`.
- **Semantic** (`services/semantic/semantic_svc/db.py`) —
  `semantic_processed_runs`, `agent_semantic_config`,
  `semantic_evaluation_usage`, `org_conversation_evaluation_usage`.
- **Integrations** (`services/integrations/integrations_svc/db.py`) — nothing;
  both containers' tables are migration 11's.

Every schema-init applies the migrations and then calls
`require_schema_version(conn, CURRENT_SCHEMA_VERSION, "<service>")` before
any DDL of its own, so a service that could not bring the database current
refuses to start instead of running against a schema that cannot answer its
queries (see `docs/operations.md`, "Schema migrations").

`scripts/check_schema_owners.py` enforces the one-declaration rule. It scans
the six service schema files plus `migrations.py` as text, lists every
`CREATE TABLE` and `ADD COLUMN` per service and every owner per table, and
exits 1 on any multi-owner table or stray column; it runs in CI with a
baseline of zero (`--check` against `scripts/schema_owners_baseline.json`).
Its sibling `tests/test_schema_parity.py` asserts column-for-column agreement
for any duplicate that reappears. `make check-schema-owners` runs both.
`scripts/verify_schema_boot_order.py` is the runtime counterpart: against a
real Postgres it boots every service first on a fresh database, runs
concurrent appliers, checks idempotence, and upgrades a database built by
HEAD's DDL — see `docs/operations.md`.

---

## Partitioning & Retention

### events table

The `events` table uses PostgreSQL range partitioning on `received_at` with monthly child partitions (`events_202606`, `events_202607`, …). A `events_default` partition catches any rows that fall outside the defined monthly range (e.g. rows written during startup before the first monthly partition is created).

Partition creation runs automatically on every ingest service startup via `ensure_schema()`; retention runs on its own daily background loop:

- `_ensure_event_partitions()` creates child partitions for the current month through 3 months ahead. All `CREATE TABLE IF NOT EXISTS` — idempotent and safe to call on every restart. Runs at startup, not on a timer — a long-running process still gets its next month's partition the next time it restarts or redeploys, well before it's needed.
- `prune_old_events(retention_days=90)` drops monthly partitions whose entire window is older than the retention cutoff. Dropping a partition is an instant DDL operation — no row-by-row DELETE, no vacuum debt. Invoked once a day by `main.py::_prune_loop` (via the [EventStore abstraction](#ingest-api-port-8001), `EVENT_RETENTION_DAYS` env var, default 90) — not tied to startup, since retention needs to fire on a process that's been running for a while, not just on restart.

**Why partitioning matters at scale:** Without it, `events` grows unboundedly and the `fetch_run_events` and baseline queries (which scan by `run_id` and `agent_id`) degrade as the table crosses hundreds of millions of rows. Monthly partitions let Postgres prune non-matching partitions from baseline queries that filter by `received_at` range, and make retention instant.

**Naming convention:** `events_YYYYMM` (e.g. `events_202606` for June 2026). `prune_old_events` identifies droppable partitions by name — it only touches tables matching `^events_[0-9]{6}$` and never touches `events_default`.

**Existing deployments:** The `CREATE TABLE IF NOT EXISTS events … PARTITION BY RANGE …` is a no-op when a non-partitioned `events` table already exists. Existing stacks continue to work unchanged. To adopt partitioning on an existing deployment, an offline migration is required:

```sql
-- Offline migration sketch (run with the ingest service stopped)
ALTER TABLE events RENAME TO events_old;
CREATE TABLE events ( … PRIMARY KEY (id, received_at) ) PARTITION BY RANGE (received_at);
CREATE TABLE events_default PARTITION OF events DEFAULT;
INSERT INTO events SELECT * FROM events_old;
DROP TABLE events_old;
```

### Other tables

`failure_signals` and `processed_runs` grow proportionally to run volume and are not partitioned. At moderate scale (< 50M rows), the existing indexes on `(agent_id, detected_at DESC)` and the `run_id TEXT PRIMARY KEY` are sufficient. Partitioning follows the same pattern as `events` when needed.

**`processed_runs` is pruned**, unlike `failure_signals`. It's one row per run and
it's the anti-join target in the detector's run-discovery query, so unbounded growth
directly slows the hottest query in the service. `prune_processed_runs()` runs daily
from the detector worker (shard 0 only — the table isn't shard-partitioned, so extra
replicas would only contend).

The ordering constraint is the subtle part, and it runs opposite to what you'd
expect: a `processed_runs` row may only be deleted **once its run's events are
already gone**. Delete it while the events remain and the run reads as unprocessed
— every detector runs against it again and writes a duplicate set of signals. So
the delete carries a `NOT EXISTS` against `events` rather than trusting a retention
constant, which makes the invariant hold whatever `EVENT_RETENTION_DAYS` is actually
set to, including a value this service never sees.

There is **no age knob** on this prune, and deliberately so. There used to be a
`PROCESSED_RUNS_RETENTION_DAYS` bound over `processed_at`, but `processed_at`
records when a run was last *analysed*, not when it happened, and it is refreshed
every time late events trigger a re-detection — so the bound never expired rows
for runs that were re-processed recently but whose events had aged out long ago.
It was removed rather than left as a no-op knob. Candidates are now selected by
the absence-of-events test directly, which also guarantees every pass makes
progress; an age-bounded pass could return a full batch of rows that all still
have events and delete nothing.

What governs the window is therefore ingest's `EVENT_RETENTION_DAYS` (90 by
default): a `processed_runs` row becomes eligible when the partition holding its
events is dropped. Only one knob remains here:

| Env var | Default | Description |
|---|---|---|
| `PRUNE_BATCH_SIZE` | `10000` | Rows per delete batch. A pass keeps going while batches come back full, so a neglected table catches up over one pass rather than one batch per day |

Only shard 0 prunes — the table is not shard-partitioned, so every replica running
this would contend on the same rows for no extra throughput.

---

## Worker Sharding

Both the detector and the alerts worker are horizontally scalable by `agent_id`, using the same scheme and the same env var names. Set `SHARD_COUNT=N` and run N replicas, each with a different `SHARD_INDEX` (0 through N-1):

```
docker compose up --scale detector=4 -d   # not enough — each replica needs its own SHARD_INDEX

# Use separate compose service entries or K8s deployments with env-var overrides:
# detector-0: SHARD_COUNT=4, SHARD_INDEX=0
# detector-1: SHARD_COUNT=4, SHARD_INDEX=1
# detector-2: SHARD_COUNT=4, SHARD_INDEX=2
# detector-3: SHARD_COUNT=4, SHARD_INDEX=3
```

Each worker polls only runs whose `agent_id` hashes to its bucket:

```sql
AND ($n::int = 1 OR abs(hashtext(e.agent_id)) % $n = $m)
```

`abs()` is required because `hashtext()` returns signed int4 and Postgres modulo of a negative dividend is negative.

**`SHARD_COUNT=1` (default)** — the condition short-circuits to `TRUE` and all runs are processed. No configuration change needed for single-instance deployments.

**Invariants:**
- A run belongs to exactly one agent, so there is no cross-shard coordination. Sharding is by `agent_id` hash bucket only, not `org_id` — an org's agents can land on different shards.
- `processed_runs` deduplication still works — a run can only be claimed by the shard whose bucket matches its `agent_id`.
- Baseline queries (`fetch_step_count_baseline`, `fetch_token_growth_baseline`, etc.) are scoped by `(org_id, agent_id, agent_version)` — `org_id` is required, since `agent_id`/`agent_version` are not guaranteed unique across orgs. **Every join into `events` inside those queries carries `org_id` too.** `run_id` is caller-supplied, so joining on it alone read across tenants: another org's `run.completed` satisfied the completed-run filter for this org's errored run, and their events contributed steps, tokens and durations to this org's baseline. They read `run_baseline_metrics` — durable per-run scalars written at detection time from `RunState` — so a baseline outlives the `events` rows it was derived from and cannot drift from the detector it feeds. The legacy events-derived queries (`_legacy_*_baseline`) remain as a transitional fallback for deployments whose metrics table hasn't filled yet; they share one run-selection CTE (`_RECENT_CLEAN_RUNS_CTE`), which admits only completed runs that fired no live signal — a constant rather than six copies because the copies had already drifted.
- The customer API needs no sharding — each request is independent, so replicas don't coordinate.

**Validation:** Both workers raise `ValueError` at startup if `SHARD_COUNT < 1` or `SHARD_INDEX` is outside `[0, SHARD_COUNT)`, so misconfigured replicas crash immediately rather than silently claiming no work.

| Env var | Default | Description |
|---|---|---|
| `SHARD_COUNT` | `1` | Total number of replicas of this worker |
| `SHARD_INDEX` | `0` | This replica's bucket index (0-based) |

### Alerts worker: sharding plus claiming

The alerts worker is **not** a stateless reader, and replicating it needs more than
a shard filter. It writes (`alerted`, `alert_dedup`, `digest_log`) and it has an
external side effect — the Slack/webhook/Linear call. `alerted` is only set *after*
a successful send, so it can't double as a claim: two workers scanning the same
window both see `alerted = FALSE`, both deliver, and the customer gets duplicate
alerts. `alert_dedup` doesn't save it either — the window is read before either
worker writes it, so both pass the check.

Two mechanisms cover that, and both matter:

1. **Shard filter** on `agent_id`, as above. This is what makes the *content*
   correct: the worker groups signals by `(org_id, agent_id, failure_type)` and
   emits one alert per group, so a group must never be split across replicas.
   Hashing on `agent_id` keeps every group whole on one worker.

2. **Claiming.** `claim_unalerted_signals` sets `failure_signals.alert_claimed_at`
   and `alert_claimed_by` in the *same statement* that selects the rows, using
   `FOR UPDATE SKIP LOCKED`. This is the backstop for what sharding can't cover:
   two replicas accidentally given the same `SHARD_INDEX`, an overlapping rolling
   deploy, or a plain `--scale alerts=2` with the default `SHARD_COUNT=1`.

Claims expire after `CLAIM_TIMEOUT_SECS` so a worker that dies mid-delivery doesn't
strand its rows, and a poll that ends without delivering hands its claims back
immediately (`release_claims`) rather than waiting out the timeout. Delivery stays
**at-least-once** — receiver-side idempotency is still the receiver's job.

| Env var | Default | Description |
|---|---|---|
| `CLAIM_TIMEOUT_SECS` | `300` | How long a claim stays valid. Must exceed the worst-case delivery time for one batch, or a slow-but-alive worker's rows get stolen and double-delivered |
| `ALERTS_SHARD_COUNT` | falls back to `SHARD_COUNT` | Shard the alerts worker independently of the detector |
| `ALERTS_SHARD_INDEX` | falls back to `SHARD_INDEX` | As above |

**Scale the two workers independently with the `ALERTS_`-prefixed vars.** The
alerts worker reads the shared `SHARD_COUNT`/`SHARD_INDEX` when no prefixed value is
set, which is convenient when both are scaled together and a trap when they aren't:
the service also loads the repo-root `.env`, so a `SHARD_COUNT=4` intended for four
detector replicas would leave a lone alerts worker claiming only bucket 0 — three
quarters of signals would never alert, and nothing would look broken. The worker logs
a `WARNING` at startup whenever `SHARD_COUNT > 1` naming the indices that must be
running.

---

## Rate Limiting

The ingest API (`services/ingest/ingest_svc/rate_limiter.py`) enforces a per-key sliding-window request limit on `POST /v1/ingest` and `POST /v1/deploy`, applied by the `rate_limit_and_log` middleware in `main.py`.

**Bucketing:** a real (non-`dt_dev_`) API key is rate-limited independently by key — `rate_limit_rpm` (from `api_keys`, default `600`) governs it. A `dt_dev_*` key, or a request with no parseable `api_key` at all, is bucketed by client IP instead — dev keys are for local-only usage and aren't expected to carry a meaningful per-tenant identity. Requests from `is_trusted()` callers (the internal gateway path — see the Ingest API Endpoints section) skip rate limiting entirely; the gateway is expected to enforce its own limits before proxying here.

A denied request gets `429` with a `Retry-After` header (seconds until the oldest request in the window expires).

**Cross-process coordination:** the limiter is a per-process in-memory singleton, so a single instance enforces `rate_limit_rpm` exactly. Running multiple ingest workers or replicas would otherwise let each one enforce the *full* limit independently — N processes silently allowing N× the configured rate. `RateLimiter._heartbeat()` closes this gap approximately rather than exactly: every 10s, each process upserts a liveness row into `rate_limit_workers`, reaps rows older than 30s, and sets `self._active_workers` to the resulting count; `is_allowed()` then checks each request against `rate_limit_rpm // active_workers` instead of the raw configured value. With the default single-instance deployment, `active_workers` is always `1` and enforcement is exact, identical to before this mechanism existed.

This is a deliberate approximation, not a shortcut: an exact answer would mean a second synchronous Postgres round-trip on every ingest request, on top of the write itself, which conflicts with the API's throughput target. The tradeoff is a lag of up to one heartbeat interval (~10s) when a worker joins or leaves — during that window the aggregate limit across all workers can be briefly over- or under-enforced. A transient heartbeat failure (DB blip) leaves `active_workers` at its last known value rather than resetting to `1`, since resetting would itself cause every worker to briefly re-enforce the full limit — exactly the overshoot this mechanism exists to prevent.

---

## Performance Characteristics

| Component | Latency | Throughput |
|---|---|---|
| SDK `_emit()` | <1μs (deque append, default config) | Millions/sec |
| SDK drain thread | 200ms idle poll; continuous under load | 100 events/batch |
| Ingest API (202) | ~5ms + the DB write | ~1,000 req/sec (single instance) |
| Ingest DB write | ~20ms | In the request path — the 202 is sent after the commit |
| Detector poll cycle | 5s | ~100 runs/cycle |
| Explain layer | <1ms | Synchronous |
| Alerts poll cycle | 10s | 50 signals/cycle |
| Customer API | ~10ms | ~500 req/sec |

**Agent overhead:** On the default HTTP ingest path (`emit_as_json=False`, no OTel exporter, no signal-trigger policy) the SDK adds roughly **10–25μs per event** — well under 500μs for a typical run. Two things change this:

- **Per-run, not per-event:** overhead scales with event count. A run emitting ~20 events stays under ~500μs total; a run with hundreds of events accumulates proportionally (still tens of µs each). The "sub-500μs" figure is a per-event/small-run guideline, not a per-run guarantee for arbitrarily large runs.
- **Signal-trigger policies run detectors in-path.** If you configure a policy with `trigger: "signal"`, the SDK evaluates the detector suite on every step — measured ~130μs/event (~2.9ms for a 20-event run), roughly 10× the baseline. Latency-sensitive agents should prefer non-signal triggers (`tool_call_count`, `llm_latency_ms`, etc.) or accept the added in-path cost.

With `emit_as_json=True` or an OTel exporter, `_emit()` also serialises to JSON or creates spans synchronously — overhead increases accordingly. The drain thread is entirely background.

**Buffer overload sheds whole runs, visibly.** Under backpressure (ingest API down, or an agent emitting faster than the drain thread ships) the ring buffer (`dunetrace/buffer.py`) never blocks the agent — but it no longer drops single events either. Dropping one event at a time produced partial runs the detector could not tell from complete ones: a tool loop with its early calls missing looked clean, and a run missing `run.started` had no tools list. When the buffer is full it now sheds the **oldest whole run**: every buffered event of the run at the head of the queue is tombstoned (skipped on drain; compacted in one sweep only when the deque exceeds twice its capacity, so `push` stays O(1) amortised and sub-millisecond under sustained overload) and every later non-terminal event of that run is counted and discarded on arrival. `run.completed` / `run.errored` are never shed: the client reserves the terminal's slot first, reads the run's drop count, and stamps it on the payload as `dropped_events: <n>` — omitted when 0, so a healthy run's wire format is unchanged; a terminal that was already buffered when its run was shed is stamped on drain instead. Each shed run gets one WARNING naming the run and count, rate-limited to one line a minute with a tally of the others. The detector reads the count into `RunState.dropped_events` and treats the run as *incomplete* — every signal shadow, capped, marked, and excluded from issue tracking and baselines (see the shadow-mode section of `docs/detectors.md`). The per-run drop map is capped (4,096 runs, oldest evicted first) so a shed run whose terminal never arrives cannot pin memory.

---

## Failure Modes

**Client lifecycle:** The drain thread holds only a *weak* reference to its client, so a client the caller drops is garbage-collected and its thread exits on the next poll — code that builds a client per tenant, per request, or per test doesn't accumulate one OS thread each. Anything still buffered when a client is dropped that way is lost; call `shutdown()` (or rely on the at-exit flush, which covers process exit) to ship it.

**Ingest API down:** The drain thread drains events from the buffer before shipping. What happens to a batch that fails with a retryable error (a connection error, a timeout, `5xx`, `408` or `429`) depends on the SDK's default emitter: **Python** keeps it in memory and retries up to 5 times with backoff, then drops it (the retry queue holds 10,000 events by default and drops the oldest batches beyond that); **TypeScript** makes one attempt and drops it. New events continue to buffer (up to 10,000) and will be shipped once the API recovers. The agent is never blocked. To survive a longer outage or a process restart mid-outage — and, in TypeScript, to keep a failed batch at all — wrap the emitter with a durable retry queue — same design in both SDKs, backed by a local SQLite queue, retried roughly every 30s (±5s jitter) once the backend is reachable again, bounded (100k events / 100MB by default, oldest evicted first) with a rate-limited eviction warning so a long outage doesn't silently lose data without a trace in the logs:

- **Python**: `Dunetrace(emitter=DurableRetryEmitter(HttpBatchingEmitter(endpoint, api_key)))` — queue at `~/.dunetrace/queue.db` by default, or `DUNETRACE_QUEUE_PATH`. `sqlite3` is stdlib, no extra install.
- **TypeScript**: `new Dunetrace({ emitter: new DurableRetryEmitter(new HttpBatchEmitter(endpoint, apiKey)) })` — queue at `~/.dunetrace/queue-ts.db` by default (a different filename from Python's, so a mixed-language deployment sharing `~/.dunetrace/` can't have one SDK corrupt the other's queue), or `DUNETRACE_QUEUE_PATH`. Requires the optional peer dependency `better-sqlite3` (Node has no SQLite in its standard library) — see the [TypeScript SDK README](https://github.com/dunetrace/dunetrace/blob/main/packages/sdk-ts/README.md#durable-retry). Node.js only; there is no browser build of the TypeScript SDK.

**Detector worker down:** Runs queue up in the `events` table. When the worker restarts, it processes all unprocessed runs. Signals are delayed but not lost.

**Postgres down:** Ingest returns 503. The SDKs treat that like an unreachable ingest API, so what survives depends on the emitter, as above: with the defaults, TypeScript loses each batch it sends during the outage and Python loses those that run out of retries or are pushed out of its full retry queue. Where losing events during a database failover is not acceptable, use `DurableRetryEmitter` with its queue on a writable disk that outlives the process, and size the queue for the longest outage you plan for: it too drops the oldest batches when full, and cannot keep a batch it is unable to write.

**Alerts worker down:** Signals accumulate as `alerted=FALSE`. When the worker restarts, it picks up where it left off. Alerts are delayed but not lost (at-least-once delivery).
