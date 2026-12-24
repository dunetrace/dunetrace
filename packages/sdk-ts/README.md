# Dunetrace SDK for Node.js / TypeScript

Runtime observability for AI agents. Detects tool loops, cost spikes, context bloat, and 14 more failure patterns — automatically, on every run.

Zero runtime dependencies by default. Works with any Node.js AI framework. Node 22+. (Durable retry is opt-in and adds one optional peer dependency — see [Durable retry](#durable-retry).)

## Install

```bash
npm install dunetrace
```

## Quickstart

**1. Start a backend.** The SDK is the client; events go to a Dunetrace
backend you run. The compose file lives in the repo, not in this package, so
start from a clone (needs Docker; the first start pulls the images):

```bash
git clone https://github.com/dunetrace/dunetrace && cd dunetrace
docker compose -f docker-compose.ghcr.yml up -d
curl -s localhost:8001/ready    # ready once this prints "status":"ok"
```

Dashboard → `http://localhost:3000` · Ingest → `http://localhost:8001`

**2. Point the SDK at it**, with `{ endpoint: "http://localhost:8001" }` as below or
`export DUNETRACE_ENDPOINT=http://localhost:8001`. There is no default
endpoint: `new Dunetrace()` with neither throws `MissingEndpointError`, naming the
fix, instead of quietly sending events nowhere.

**3. Instrument your agent.**

```typescript
import { Dunetrace } from "dunetrace";

const dt = new Dunetrace({ endpoint: "http://localhost:8001" });

await dt.run("my-agent", { model: "gpt-4o", tools: ["web_search"] }, async (run) => {

  // Before + after each LLM call
  run.llmCalled("gpt-4o", promptTokens);
  const t0  = Date.now();
  const res = await openai.chat.completions.create({ /* ... */ });
  run.llmResponded({
    completionTokens: res.usage?.completion_tokens,
    latencyMs:        Date.now() - t0,
    finishReason:     res.choices[0].finish_reason ?? "stop",
    outputText:       res.choices[0].message.content ?? "",  // sent as-is
  });

  // Before + after each tool call
  const toolStart = Date.now();
  run.toolCalled("web_search", { query });          // args are sent as-is
  const results = await webSearch(query);
  run.toolResponded("web_search", true, results.length, Date.now() - toolStart);

  run.finalAnswer();
});

await dt.shutdown();
```

## Auto-wrap tools with `dt.tool()`

```typescript
// Wraps the function — emits tool.called + tool.responded automatically
const search = dt.tool(webSearch, "web_search");
// or infer the name from function.name:
const search = dt.tool(webSearch);

// Inside dt.run() it's tracked; outside a run it passes through unchanged
const results = await search(query);
```

## Auto-wrap agents with `dt.trace()`

```typescript
// Wraps the agent function — starts and ends a Dunetrace run for each call
const monitoredAgent = dt.trace(myAgent, "my-agent", { model: "gpt-4o" });

const answer = await monitoredAgent(userQuery);
```

## RAG / retrieval

```typescript
await dt.run("rag-agent", { model: "gpt-4o" }, async (run) => {
  run.retrievalCalled("product-docs", query);
  const t0   = Date.now();
  const docs = await vectorStore.search(query);
  run.retrievalResponded("product-docs", docs.length, docs[0]?.score, Date.now() - t0);

  run.llmCalled("gpt-4o", 600);
  run.llmResponded({ finishReason: "stop", completionTokens: 120 });
  run.finalAnswer();
});
```

## Rate limits and errors

```typescript
await dt.run("my-agent", { model: "gpt-4o" }, async (run) => {
  try {
    run.toolCalled("external_api");
    const result = await callExternalApi();
    run.toolResponded("external_api", true, result.length);
  } catch (err) {
    if (isRateLimitError(err)) {
      run.externalSignal("rate_limit", "external_api", { http_status: 429 });
    }
    run.toolResponded("external_api", false, 0, 0, String(err));
  }
  run.finalAnswer();
});
```

## Access the current run from nested code

```typescript
import { getCurrentRun } from "dunetrace";

function myHelper() {
  const run = getCurrentRun();  // works anywhere inside an active dt.run()
  if (run) run.externalSignal("cache_miss");
}
```

## Auto-instrument the OpenAI / Anthropic SDKs

Patch once at startup and every client instance is tracked inside a `dt.run()` — including clients constructed by code you don't control:

```typescript
import OpenAI from "openai";
import { Dunetrace, autoInstrument } from "dunetrace";

const dt = new Dunetrace({ endpoint: "http://localhost:8001" });
autoInstrument({ openai: OpenAI });   // → ["openai"]

const openai = new OpenAI();          // constructed after the patch — still tracked
await dt.run("my-agent", {}, async () => {
  await openai.chat.completions.create({ model: "gpt-4o", messages });
});
```

`autoInstrument()` with no arguments auto-detects via `require`, which only resolves under CommonJS — **pass the imported class if you use ESM or a bundler**. It patches the resource prototype shared by every client, which works under ESM, CommonJS, and bundlers alike. Idempotent, and safe to combine with `dt.wrapOpenAI()`.

It covers four targets — `openai`, `anthropic`, `mistral`, and `http` — narrowable via `targets`.

**Streaming is tracked.** `llm.called` fires at call time; the stream comes back through a pass-through proxy that observes chunks as you pull them and emits `llm.responded` when it ends. Nothing is consumed on your behalf, and `.tee()` / `.controller` still work. Pass `stream_options: { include_usage: true }` for OpenAI or the API never sends token counts.

**HTTP is tracked** via the global `fetch` — `tool.called` / `tool.responded` named by hostname, the Node counterpart to the Python SDK's `httpx`/`requests` patches. Requests made *by* an instrumented LLM SDK are excluded, so one LLM call doesn't also count as a tool call; so is Dunetrace's own ingest traffic.

Emission failures never propagate into your call.

To instrument a single client rather than the whole SDK:

```typescript
const openai = dt.wrapOpenAI(new OpenAI());
const claude = dt.wrapAnthropic(new Anthropic());
```

See [docs/integrate-typescript-agent.md](../../docs/integrate-typescript-agent.md#auto-instrumentation) for the full picture, including what isn't covered.

## Deploy markers

```typescript
// Call from CI/CD or app startup — correlates signal spikes with releases
dt.markDeploy("my-agent", "v1.4.2", { env: "production", commit: "abc1234" });
```

## Vercel AI SDK integration

Wrap `generateText` / `streamText` from the `ai` package — LLM steps and tool calls are tracked automatically inside `dt.run()`:

```typescript
import { Dunetrace, wrapGenerateText } from "dunetrace";
import { generateText } from "ai";

const dt = new Dunetrace({ endpoint: "http://localhost:8001" });
const instrumentedGenerateText = wrapGenerateText(generateText);

await dt.run("my-agent", { userInput: prompt, model: "gpt-4o" }, async (run) => {
  await instrumentedGenerateText({ model, prompt, tools });
  run.finalAnswer();
});
```

See [integrate-vercel-ai.md](../../docs/integrate-vercel-ai.md) for streaming, Next.js, and `traceGenerateText`. Requires the `ai` package (`npm install ai`).

## Policies and approvals

Stop a run that goes too far, or hold a tool call until a human approves it:

```typescript
dt.addPolicy({
  name: "cap tool calls",
  condition: { trigger: "tool_call_count", operator: "gt", value: 20 },
  action: { type: "stop" },   // throws PolicyViolation
});
```

Dashboard policies are fetched when a run starts; set `DUNETRACE_POLICY_SECRET`
to enforce them. See
[Policies and approvals](https://github.com/dunetrace/dunetrace/blob/main/docs/integrate-typescript-agent.md#policies-and-approvals).

## Runs that open themselves

A wrapped OpenAI, Anthropic or Mistral call with no run active opens an
implicit run; the calls that follow attach to it, and it closes after 30s
without events, at `dt.shutdown()`, or at process exit. The run is marked
(`implicit: true`, `opened_by`), its signals are held in shadow, and policies
never act on it. A call still in flight keeps the run open, and a run is closed
after 10 minutes or 1,000 events at the latest. For the
Vercel AI SDK, `wrapGenerateText` / `wrapStreamText` open an exact run around
each call instead. Uncaught exceptions become `run.errored`. Turn the guessing
off with `implicitRuns: false`. `DUNETRACE_DSN=https://<api_key>@host` sets
endpoint and key in one value. The rules, in order, are in
[docs/integrations/auto-instrumentation.md](../../docs/integrations/auto-instrumentation.md#runs-that-open-themselves).

## OpenTelemetry export

Opt-in, env-driven, and additive to the normal ingest path:

```bash
npm install @opentelemetry/api @opentelemetry/sdk-trace-base @opentelemetry/resources \
  @opentelemetry/exporter-trace-otlp-grpc

export DUNETRACE_OTEL_ENABLED=1
export DUNETRACE_OTEL_ENDPOINT=http://localhost:4317
```

For OTLP over HTTP use `@opentelemetry/exporter-trace-otlp-proto`,
`DUNETRACE_OTEL_PROTOCOL=http/protobuf` and an endpoint such as
`http://localhost:4318` (a bare base URL gets `/v1/traces` appended). Both the
1.x and 2.x OpenTelemetry SDK lines work.

`new Dunetrace()` builds the export pipeline when these are set and stamps each
run with `run.otelTraceId`, the trace to look the run up by in your backend,
and `run.otelParentSpanId`, the id of the synthetic parent the `dunetrace.run`
span is started under (the run span's own id is assigned by OpenTelemetry).
Export runs on a batch processor with a bounded queue, a bounded export
timeout and a circuit breaker, so a dead or silent collector never touches the
agent. To use a tracer you already have, pass
`new DunetraceOtelExporter({ tracer })` from `dunetrace/integrations/otel` as
the `exporter` option. `dt.shutdown()` flushes pending spans;
`shutdown()` from `dunetrace/otel` tears the pipeline down. All variables
are listed in [docs/integrations/opentelemetry.md](../../docs/integrations/opentelemetry.md).

## Output modes

| Mode | How to enable | Destination |
|---|---|---|
| HTTP ingest (default) | `new Dunetrace({ endpoint: "http://…" })` | Dunetrace backend → detection + alerts |
| Loki NDJSON | `new Dunetrace({ emitAsJson: true })` | stdout → Promtail / Grafana Alloy |

## Configuration

| Option | Default | Description |
|---|---|---|
| `endpoint` | env `DUNETRACE_ENDPOINT`, then the DSN's | Ingest service URL, e.g. `http://localhost:8001`. No default: with none set (and no `emitter`) the constructor throws `MissingEndpointError` |
| `apiKey` | `""` | API key (required for production) |
| `flushIntervalMs` | `200` | Background buffer drain interval (ms) |
| `emitAsJson` | `false` | Loki NDJSON mode |
| `emitter` | `HttpBatchEmitter` | Custom batch-shipping strategy — see [Durable retry](#durable-retry) |
| `bufferSize` | `10000` | Outbound event buffer capacity — see [Buffer overflow](#buffer-overflow) |
| `maxFieldChars` | `8192` | Per-field character cap on free text — see [Redaction and content caps](#redaction-and-content-caps). `0` disables |
| `redact` | — | `(args) => args` hook applied to structured tool args before the built-in denylist |
| `redactKeys` | — | Extra key names for the built-in denylist |

## Redaction and content caps

The SDK is the only place secrets are stripped — the server never redacts, and
caps only the OTLP path. Every value under a secret-looking key in structured
tool args is replaced with `[REDACTED]` before serialisation, and every free-text
field (tool args and output, LLM output, retrieval query/content, memory values,
`input_text`, `system_prompt`) is cut at `maxFieldChars`.

Key matching is on **words**, so `accessToken`, `access_token`, `X-Api-Key` and
`APIKey` all hit the same denylist entry; an entry matches a key that equals it
or ends with `_<entry>`. The built-in list covers `authorization`, `api_key`,
`apikey`, `token`, `secret`, `password`, `cookie` and `set_cookie`.

A capped field carries `<field>_truncated: true` and
`<field>_original_length: N` alongside it; an uncapped one carries neither, so
ordinary payloads are unchanged.

```ts
const dt = new Dunetrace({
  maxFieldChars: 4096,
  redactKeys: ["patientId", "X-Session-Id"],
  redact: (args) => ({ ...args, internalNotes: undefined }),
});
```

## Buffer overflow

The outbound buffer holds `bufferSize` events. When it is full it sheds the
**oldest whole run** — not the event that happened to arrive next. Dropping
single events produced partial runs the detector could not tell apart from
complete ones (a tool loop with its early calls missing looks clean).

`run.completed` / `run.errored` are **never** shed. A run that was cut reaches
the server with `dropped_events: <n>` on its terminal, so its signals are held
in shadow rather than reported as if drawn from the whole run. Shedding logs one
warning a minute, not one per dropped event.

## Durable retry

By default, a batch that fails to ship (backend down, network error) is dropped — same behavior as before this was made pluggable. `DurableRetryEmitter` wraps the default emitter to persist failed batches to a local SQLite queue instead, surviving a backend outage across process restarts:

```ts
import { Dunetrace, DurableRetryEmitter, HttpBatchEmitter } from "dunetrace";

const dt = new Dunetrace({
  endpoint: "https://ingest.example.com",
  apiKey:   "dt_live_...",
  emitter:  new DurableRetryEmitter(
    new HttpBatchEmitter("https://ingest.example.com", "dt_live_...")
  ),
});
```

Requires the optional peer dependency `better-sqlite3` (`npm install better-sqlite3`) — its synchronous API matches this emitter's own single-threaded access pattern. If it isn't installed, or the queue file can't be created, `DurableRetryEmitter` degrades to "failed batches are dropped" (a warning is logged once) rather than crashing the host application.

**What gets queued.** Only failures another attempt could fix: network errors, timeouts, HTTP 5xx, 408 and 429. Any other non-2xx (400, 401, 403, 413, 422 ...) means ingest refused the batch itself and would refuse a retry the same way, so the batch is dropped and `HttpBatchEmitter` logs its status and event count, at most once a minute (never the API key or event contents). A queued batch that comes back refused is deleted and the queue moves on, so one bad batch can't hold up the ones behind it. A stale API key shows up as that warning, not as a queue filling your disk. A custom inner emitter can say which of its failures are permanent by implementing `shipWithOutcome()`, which resolves to a `ShipOutcome` (`"delivered" | "retryable" | "rejected"`); one that implements only `ship()` has every `false` treated as retryable.

**When it retries.** Oldest first, every `retryIntervalMs` ± jitter: before each new batch, and from the client's drain tick when there is nothing new to send, so an agent that goes idle after an outage still empties its queue once ingest is back. A pass stops at the first retryable failure, to keep order. Only one pass runs at a time, and every event keeps its `event_id` across retries, which ingest uses to drop duplicates.

**Crashes.** On an uncaught exception the client records `run.errored` and hands everything still buffered to the emitter synchronously, since Node exits without running async work. `DurableRetryEmitter` tries to POST it; if that fails (backend down, a 2s timeout), it writes the batch to the queue before the process dies, and the next process on that queue delivers it. The crash hook is installed when implicit runs are on (the default). A batch whose async POST was already in flight when the process died is not covered, and `process.exit()` or a fatal signal still loses the buffer.

**Containers.** The default path is inside the container's writable layer, which is lost whenever the container is recreated (a redeploy, a Kubernetes container restart). To keep the queue across those, mount a volume that outlives the container and point `queuePath` or `DUNETRACE_QUEUE_PATH` at it. On a read-only root filesystem with no writable path, the emitter falls back to dropping failed batches, with a warning.

**One queue file per process.** Two live processes on the same file would both drain it and send the same batches twice. With several workers (Node cluster, PM2, replicas sharing a volume), give each its own `queuePath`, and keep each worker's path the same across its restarts so the new process finds the old one's backlog: derive it from a stable slot such as PM2's `NODE_APP_INSTANCE` or a StatefulSet pod name, not from the PID.

| Option | Default | Description |
|---|---|---|
| `queuePath` | `~/.dunetrace/queue-ts.db` | Also configurable via `DUNETRACE_QUEUE_PATH` env var. Deliberately a different filename from the Python SDK's `queue.db` — a mixed-language deployment sharing `~/.dunetrace/` can't have one SDK corrupt the other's queue file. |
| `maxQueueEvents` | `100_000` | Oldest batches are evicted first once exceeded |
| `maxQueueBytes` | `100 * 1024 * 1024` (100MB) | Whichever cap (events or bytes) is hit first triggers eviction |
| `retryIntervalMs` | `30_000` | How often the backlog is retried, ± jitter |
| `retryJitterMs` | `5_000` | Prevents a thundering herd if many instances reconnect together |
| `maxBatchesPerRetry` | `50` | Backlog batches retried per pass, oldest first — a pass stops at the first retryable failure rather than skipping ahead, since order matters more than exhausting the backlog in one pass |

Node.js only — there is no browser build of this SDK today (`engines.node >= 22`, CommonJS, no bundler target), so there's no IndexedDB fallback to reach for.

## Run API

| Method | When to call |
|---|---|
| `run.llmCalled(model, promptTokens?)` | Before each LLM API call |
| `run.llmResponded({ completionTokens?, latencyMs?, finishReason?, outputText? })` | After LLM responds |
| `run.toolCalled(toolName, args?)` | Before each tool execution |
| `run.toolResponded(toolName, success, outputLength?, latencyMs?, error?, output?)` | After tool returns |
| `run.retrievalCalled(indexName, query?)` | Before vector search |
| `run.retrievalResponded(indexName, resultCount, topScore?, latencyMs?, content?)` | After retrieval returns |
| `run.externalSignal(signalName, source?, meta?)` | Rate limits, cache misses, upstream errors |
| `run.memoryWritten(key, value, source?)` | Agent persisted something to its memory (`source`: `user_input` / `retrieval` / `tool_output` / `llm_output` / `agent_reasoning` / `external`) |
| `run.memoryRead(key)` | Agent read from its memory |
| `run.memoryCleared(key?)` | Memory cleared (a key, or all when omitted) |
| `run.finalAnswer()` | When agent produces its final output |
| `run.runId` | Read-only UUID — use to correlate with an external tracing system |

## What it detects

38 structural detectors run on every completed run — no LLM, no configuration required. Detection runs server-side (the same detector worker processes every agent's events regardless of source SDK), so additions here apply to TypeScript agents automatically. A few of the main ones:

| Category | Detectors |
|---|---|
| Loops | `TOOL_LOOP` `RETRY_STORM` `DELEGATION_LOOP` |
| Cost & latency | `COST_SPIKE` `SESSION_LATENCY` |
| Security | `PROMPT_INJECTION_SIGNAL` `MEMORY_POISONING` |
| Silent degradation | `PREMATURE_TERMINATION` `RUNAWAY_ITERATION` |

→ [docs/detectors.md](https://github.com/dunetrace/dunetrace/blob/main/docs/detectors.md) for the full list of 38 detectors

You can also define **custom detectors** in plain English from the dashboard or API. They run in shadow mode on every run and accumulate results before any alert fires. → [Custom detectors](https://github.com/dunetrace/dunetrace/blob/main/docs/detectors.md#custom-detectors)

## Tests

```bash
npm test
```

123 tests, all offline — no running stack required.

## Links

- [Full integration guide](https://github.com/dunetrace/dunetrace/blob/main/docs/integrate-typescript-agent.md)
- [Vercel AI SDK guide](https://github.com/dunetrace/dunetrace/blob/main/docs/integrate-vercel-ai.md)
- [MCP server](https://github.com/dunetrace/dunetrace/blob/main/docs/mcp-server.md) — query agent signals from Claude Code or Cursor
- [GitHub](https://github.com/dunetrace/dunetrace)
