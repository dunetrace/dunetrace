# Integrating a TypeScript Agent with Dunetrace

<!--dunetrace:instrument
framework: typescript
language: typescript
install: npm install dunetrace
primary_symbol: dunetrace.Dunetrace
mechanism: context-manager
opens_own_run: true
requires_run_context: false
target_file: the module exporting your agent's entry function
target_example: `src/agent.ts`, `app/api/chat/route.ts`, or `src/index.ts`
target_hints: ["new OpenAI(", "new Anthropic(", "chat.completions.create", "messages.create"]
emits: [run.started, run.completed, run.errored, llm.called, llm.responded, tool.called, tool.responded]
verify_cmd: curl http://localhost:8002/v1/agents/my-agent/runs
-->

> **Using Python?** See [integrate-custom-python-agent.md](./integrate-custom-python-agent.md).
> **Using LangChain, CrewAI, AutoGen, or the Vercel AI SDK?** Those have dedicated guides — see [integrate-langchain-agent.md](./integrate-langchain-agent.md), [integrate-crewai-agent.md](./integrate-crewai-agent.md), [integrate-autogen-agent.md](./integrate-autogen-agent.md), [integrate-vercel-ai.md](./integrate-vercel-ai.md).

## Quick Start

```bash
npm install dunetrace
```

Save as `agent.ts` and run it. No API key and no LLM account needed:

```typescript
// agent.ts
import { Dunetrace } from "dunetrace";

async function webSearch(query: string): Promise<string[]> {
  return [`result for ${query}`];    // stand in for your real search
}

const dt = new Dunetrace({ endpoint: "http://localhost:8001" });          // local stack, no API key needed
const search = dt.tool(webSearch);   // wrap a tool function once

await dt.run("my-agent", { model: "gpt-4o" }, async (run) => {
  const results = await search("capital of France");
  console.log(results);
  run.finalAnswer();
});

await dt.shutdown();
```

```bash
npx tsx agent.ts
```

Start the backend once, locally, before running this: `docker compose up -d`. Requires Node 22+.

## Where this goes

`dt.run()` goes around the **one call that represents a whole agent
turn**. The client wrappers (`dt.wrapOpenAI`, `dt.wrapAnthropic`) or
`autoInstrument()` go once at startup, wherever the client is constructed.
**Without one of them, LLM calls are not recorded**: a run then reports only
`dt.tool()` functions. `autoInstrument()` also records outbound `fetch` calls.

Find the entry point by locating the LLM call:

```bash
grep -rn "chat.completions.create\|messages.create" --include=*.ts --include=*.tsx src app
```

In a Next.js App Router project that is usually a route handler such as
`app/api/chat/route.ts`, and the `dt.run()` wraps the handler body. In a plain
Node service it is usually `src/agent.ts`.

Wrapping the client without opening a run still records, as an *implicit* run
that closes after 30s idle, but its signals stay in shadow (no alerts) because
the boundary is a guess. Open a run at the entry point. If you would rather not
restructure it, `dt.trace(fn, "agent-id")` wraps a function so it opens and
closes its own run.

## What this does

Wrap your agent's entry point in `dt.run(...)`. Inside that callback, LLM calls through a wrapped or auto-instrumented client, `dt.tool()` functions and (with `autoInstrument()`) outbound `fetch` calls are traced and shipped to the backend in the background. Dunetrace detects structural failures (tool loops, retry storms, cost spikes, and 34 more) within ~15 seconds — no other code changes.

## Recommended usage pattern

Patch your LLM client once with `dt.wrapOpenAI()` / `dt.wrapAnthropic()`, and wrap tool functions with `dt.tool()`. Every call made inside a `dt.run()` context is then tracked automatically:

```typescript
import { Dunetrace } from "dunetrace";
import OpenAI from "openai";

const dt     = new Dunetrace({ endpoint: "http://localhost:8001" });
const openai = dt.wrapOpenAI(new OpenAI());
const search = dt.tool(webSearch);

await dt.run("my-agent", { model: "gpt-4o", tools: ["web_search"] }, async (run) => {
  const response = await openai.chat.completions.create({ model: "gpt-4o", messages });
  const results  = await search(query);
  run.finalAnswer();
});

await dt.shutdown();
```

`dt.wrapAnthropic(new Anthropic())` works the same way for Anthropic. Both
handle streamed calls (`stream: true`) on the same code path `autoInstrument()`
uses: `llm.called` fires at call time and `llm.responded` when the stream ends.
See [Streaming](#streaming) below.

## Initialization (optional)

```typescript
const dt = new Dunetrace({ endpoint: "http://localhost:8001" });   // default — local dev, no key needed
```

**Production** needs an API key.

A fresh self-hosted install has no keys, so the first one comes from the ingest
service's bootstrap endpoint. It is gated on `ADMIN_API_KEY` from your `.env`,
which is the operator's deployment secret rather than a tenant credential.
Omitting `scopes` mints an **admin** key, the one scope a fresh install cannot
obtain any other way:

```bash
curl -X POST http://localhost:8001/v1/keys \
  -H 'Content-Type: application/json' \
  -d '{"org_id": "my-company", "org_name": "My Company", "admin_key": "'"$ADMIN_API_KEY"'"}'
```

The response carries `key` once. It is stored only as a SHA-256 hash and is
never logged, so save it now. Keep it for operators.

Then mint a narrower key for the agent itself, from the Customer API, using the
admin key you just created. An agent needs `ingest` and nothing else:

```bash
curl -X POST http://localhost:8002/v1/keys \
  -H "Authorization: Bearer $DUNETRACE_ADMIN_KEY" \
  -H 'Content-Type: application/json' \
  -d '{"scopes": ["ingest"]}'
```

Give the agent that second key. An `ingest` key cannot mint keys, write
policies, or decide approvals, and `POST /v1/keys` returns 403 for any scope the
calling key does not itself hold, so an agent key cannot escalate to admin.

> **Do not INSERT into `api_keys` by hand.** Keys are verified with
> `WHERE key_hash = ... AND active = TRUE`. A row written with a plaintext
> `key` column and no `key_hash` never authenticates, and the schema migration
> marks any such row `active = FALSE`.

The SDK reads both settings from the environment, so nothing has to be passed in
code:

```bash
export DUNETRACE_ENDPOINT=https://your-dunetrace-ingest   # the ingest service (port 8001), not the Customer API
export DUNETRACE_API_KEY=dt_...
```

```typescript
const dt = new Dunetrace();
```

There is no default endpoint: with none configured, the constructor throws
`MissingEndpointError`. Do not add a `?? "http://localhost:8001"` fallback of
your own, because a production process missing the variable would then send its
events nowhere without an error.

Always call `await dt.shutdown()` before your process exits — this flushes any buffered events.

## Policies and approvals

Needs an SDK newer than 0.7.3. Policies made in the dashboard are fetched when a
run starts. Add your own with `addPolicy()`:

```typescript
import { ApprovalDenied, Dunetrace, PolicyViolation } from "dunetrace";

const dt = new Dunetrace({
  endpoint: "http://localhost:8001",            // or DUNETRACE_ENDPOINT
  apiUrl: "http://localhost:8002",              // approvals; or DUNETRACE_API_URL
  policySecret: process.env.DUNETRACE_POLICY_SECRET,
});

dt.addPolicy({
  name: "cap tool calls",
  condition: { trigger: "tool_call_count", operator: "gt", value: 20 },
  action: { type: "stop" },
});
dt.addPolicy({
  name: "approve large wires",
  condition: {
    trigger: "before_tool_call", operator: "eq", value: "wire_money",
    match: { "args.amount": { gt: 1000 } },
  },
  action: { type: "require_approval", params: { timeout_s: 300 } },
});

const wireMoney = dt.tool(async ({ to, amount }) => transfer(to, amount), "wire_money");

try {
  await dt.run("billing", {}, () => wireMoney({ to: "acct_123", amount: 5000 }));
} catch (err) {
  if (err instanceof ApprovalDenied) console.log(err.status, err.note);
  else if (err instanceof PolicyViolation) console.log(err.policyName);
  else throw err;
}
```

- **Set the policy secret.** Without `DUNETRACE_POLICY_SECRET`, a dashboard
  policy that would change what the agent does is only recorded. `addPolicy()`
  never needs it. See [Trust boundary](policies.md#trust-boundary).
- **Tools that need approval must be `async`.** A synchronous tool is refused.
  If you record calls by hand, use `await run.toolCalledAsync(name, args)`.
- **A `stop` on an LLM response** is raised at the run's next LLM or tool call,
  or when `dt.run()` ends.
- **Advisory actions set a field you read:** `run.modelOverride`,
  `run.popPromptAddition()`, `run.stopTts`, `run.escalateToHuman`,
  `run.recoveryPrompt` and `run.responsePace`.
- **`signal` policies need the Python SDK.** Use a metric trigger here.

Triggers, `match` conditions and dry run are the same as in Python: see
[Policies](policies.md).

## Auto instrumentation

`autoInstrument()` patches the OpenAI, Anthropic and Mistral SDKs once,
globally, plus the global `fetch`. Every client instance is then tracked
**inside a `dt.run()`**, including clients you never touch, such as ones
constructed inside a library.

> **Wrap your entry point in `dt.run()`, or use `dt.trace()`.** An LLM call
> outside a run still records, in an implicit run whose signals are held in
> shadow (see [Runs that open themselves](#runs-that-open-themselves)). An
> outbound `fetch` or a `dt.tool` outside a run records nothing.

```typescript
import OpenAI from "openai";
import Anthropic from "@anthropic-ai/sdk";
import { Dunetrace, autoInstrument } from "dunetrace";

const dt = new Dunetrace({ endpoint: "http://localhost:8001" });

// Pass the imported classes. Returns the targets it patched, e.g. ["openai", "anthropic"].
autoInstrument({ openai: OpenAI, anthropic: Anthropic });

// No wrapping at the call site — this is tracked because it runs inside dt.run().
const openai = new OpenAI();
await dt.run("my-agent", {}, async () => {
  await openai.chat.completions.create({ model: "gpt-4o", messages });
});
```

Called with no arguments it tries to `require` each SDK and patches whatever it finds:

```typescript
autoInstrument();  // CommonJS only — see below
```

**Pass the imports explicitly if you use ESM or a bundler.** The zero-argument form depends on `require`, which doesn't resolve under ESM. Passing the class works everywhere, so prefer it unless you know you're on CommonJS. Add `strict: true` to throw rather than skip silently when a requested SDK can't be found.

**How it works, and why it's shaped this way.** The Python SDK rebinds module attributes and every existing reference sees the patch. Node has no portable equivalent: under ESM an imported binding is read-only, and `require`-cache interception only covers CommonJS consumers. But ESM freezes the *binding*, not the *object* — and both SDKs define `create` on a resource-class prototype shared by every client. So `autoInstrument()` patches that prototype, which behaves identically under ESM, CommonJS, and bundlers, with no loader hook.

`autoInstrument()` is idempotent, and safe to combine with the per-client wrappers below — calling both won't double-count events.

### Streaming

Streamed calls are tracked. They can't be measured at call time — usage and the finish reason only exist once the stream is drained, and draining it to read them would consume the iterator out from under you. So `llm.called` is emitted immediately, and the stream is handed back through a pass-through proxy that observes chunks **as you pull them**, emitting `llm.responded` when it ends:

```typescript
await dt.run("my-agent", {}, async () => {
  const stream = await openai.chat.completions.create({
    model: "gpt-4o",
    messages,
    stream: true,
    stream_options: { include_usage: true },   // otherwise token counts are absent
  });
  for await (const chunk of stream) {          // llm.responded fires when this ends
    process.stdout.write(chunk.choices[0]?.delta?.content ?? "");
  }
});
```

Notes:

- **Pass `stream_options: { include_usage: true }`** for OpenAI, or the API never sends token counts and `completion_tokens` will be absent and a `cost_usd` policy misses the input tokens. Anthropic reports usage in its stream events natively.
- **Breaking out early still reports** what arrived — `break` reaches the iterator as `return()`.
- **A stream you never consume emits no `llm.responded`.** There's nothing to report; `llm.called` still stands, because the call did happen.
- The proxy only intercepts iteration. Other members — OpenAI's `.tee()`, `.controller`, `.toReadableStream()` — pass straight through.

### HTTP

`autoInstrument()` also patches the global `fetch`, emitting `tool.called` / `tool.responded` per request. This is the Node counterpart to the Python SDK's `httpx` and `requests` patches; `fetch` is what nearly all Node HTTP goes through.

Requests are named by hostname (`api.example.com`), which keeps full URLs out of the event while staying stable enough to group on. Two categories are deliberately excluded:

- **Requests made by an instrumented LLM SDK.** Both vendors call `fetch` internally, so without this a single `chat.completions.create()` would register as an LLM call *and* a tool call to `api.openai.com` — inflating tool counts and tripping tool-loop detection on one ordinary call.
- **Dunetrace's own ingest traffic.** Instrumenting the batch POST would emit an event describing the POST, which buffers another event, which POSTs.

Disable it while keeping the LLM patches with `targets`:

```typescript
autoInstrument({ openai: OpenAI, targets: ["openai"] });   // no HTTP instrumentation
```

**Not covered:**

| | |
|---|---|
| Errors | A failed call propagates unchanged and emits no `llm.responded` — there's no usage or output to describe. HTTP failures *are* recorded, as `tool.responded` with `success: false`. |
| LangChain.js | Needs a callback-handler integration rather than a patch — LangChain.js has no global handler registry equivalent to the Python `register_configure_hook` the Python SDK relies on. Use `dt.tool()` / `dt.trace()`, or the [Vercel AI SDK integration](./integrate-vercel-ai.md). |
| CrewAI | Python-only — there is no JavaScript port to instrument. |

A bug in event emission can never fail your LLM call: emission is wrapped so it warns and continues rather than throwing into your call path.

### Per-client wrapping

To instrument one client instead of the whole SDK, the wrappers shown above (`dt.wrapOpenAI`, `dt.wrapAnthropic`, `dt.tool`, `dt.trace`) remain available, so it's safe to wrap once at startup and call normally everywhere else. Inside a `dt.run()` context they attach to that run; a wrapped LLM call outside one opens an implicit run (see [Runs that open themselves](#runs-that-open-themselves)), and `dt.tool` outside a run records nothing.

`dt.trace()` wraps an entire agent function so it opens and closes its own run automatically:

```typescript
async function myAgent(query: string): Promise<string> {
  const response = await openai.chat.completions.create({ /* ... */ });
  return response.choices[0].message.content ?? "";
}

const agent = dt.trace(myAgent, "my-agent", { model: "gpt-4o" });
const answer = await agent("What is the capital of France?");
```

## Verification

Run your agent once, then check:

1. **Dashboard** — `http://localhost:3000` — the run appears within ~15 seconds
2. **Runs API** — `curl http://localhost:8002/v1/agents/my-agent/runs`

To confirm detectors fire, send a looping run:

```typescript
await dt.run("my-agent", { model: "gpt-4o", tools: ["web_search"] }, async (run) => {
  for (let i = 0; i < 5; i++) {
    run.llmCalled("gpt-4o");
    run.llmResponded({ finishReason: "tool_calls" });
    run.toolCalled("web_search", { query: "same query every time" });
    run.toolResponded("web_search", true, 256);
  }
  run.finalAnswer();
});
await dt.shutdown();
```

`TOOL_LOOP` should appear in the dashboard within ~15 seconds.


### If nothing arrives

Work down this list. The first two cover almost every case.

1. **Is a run open?** This integration opens its own run, so there is nothing to wrap. Confirm `autoInstrument()` (or the client wrapper) actually ran, and ran **before** the first LLM call. Without it the run carries `dt.tool()` calls but no LLM calls.

2. **Did the process flush?** A normal exit flushes what is still buffered, but
   a process that is killed, exits through `process.exit()`, or is frozen (a
   serverless function after it returns) loses it. Call `await dt.shutdown()`
   before the process ends, or `await dt.flush()` before a handler returns. See
   [Troubleshooting](troubleshooting.md#14-did-the-process-flush-before-exit).

3. **Is the backend reachable?** Both should return `{"status":"ok",...}`:

   ```bash
   curl -s localhost:8001/ready   # ingest
   curl -s localhost:8002/ready   # customer API
   ```

4. **Did anything land?** If your agent id is listed here, instrumentation is
   working and the problem is downstream:

   ```bash
   curl -s localhost:8002/v1/agents
   curl -s "localhost:8002/v1/agents/<your-agent-id>/runs?limit=5"
   ```

5. **Watch the events.** `new Dunetrace({ emitAsJson: true })` also prints every
   event as a JSON line.

**Runs appear but no signals?** That is usually correct, not a fault. The
detector polls every 5 seconds, and a healthy run produces no signals. Only
`STEP_COUNT_INFLATION` waits for run history (20 clean runs); the other
detectors use static thresholds until a baseline exists. Check
`docker compose logs detector` if you expected one, and see
[Troubleshooting](troubleshooting.md#2-my-run-completed-but-i-see-no-signals).

---

## Advanced (optional)

### Manual tracking (full control)

```typescript
await dt.run("my-agent", { model: "gpt-4o" }, async (run) => {
  run.llmCalled("gpt-4o", estimatedPromptTokens);
  const response = await openai.chat.completions.create({ model: "gpt-4o", messages });
  run.llmResponded({
    completionTokens: response.usage?.completion_tokens,
    finishReason:     response.choices[0].finish_reason ?? "stop",
    outputText:       response.choices[0].message.content ?? "",
  });
  run.finalAnswer();
});
```

Full `run` API: `llmCalled` / `llmResponded`, `toolCalled` / `toolResponded`, `retrievalCalled` / `retrievalResponded`, `externalSignal`, `memoryWritten` / `memoryRead` / `memoryCleared` (the agent memory channel — feeds `MEMORY_POISONING`), `finalAnswer`, `run.llm(model, promise)` (auto-extracts tokens from an OpenAI/Anthropic response).

### `getCurrentRun()`

Access the active run from any function without threading it through your call stack (works via `AsyncLocalStorage`):

```typescript
import { getCurrentRun } from "dunetrace";

async function dbQuery(sql: string) {
  const run = getCurrentRun();
  if (run) run.toolCalled("db_query", { sql });
  const result = await db.query(sql);
  if (run) run.toolResponded("db_query", true, result.length);
  return result;
}
```

### RAG / retrieval agents

```typescript
run.retrievalCalled("product-docs", query);
const docs = await vectorStore.search(query, { topK: 5 });
run.retrievalResponded("product-docs", docs.length, docs[0]?.score);
```

`RAG_EMPTY_RETRIEVAL` fires when `resultCount` is 0 or `topScore` is below 0.3 but the agent still answers.

### Sub-agent tracking

A run opened inside another run **auto-inherits** the active run's id as its
`parent_run_id` — no manual threading. Both appear in the dashboard with a
hierarchy indicator, and the parent/child graph feeds the `DELEGATION_LOOP` and
`HANDOFF_CONTEXT_LOSS` detectors:

```typescript
await dt.run("orchestrator", { model: "gpt-4o" }, async (parentRun) => {
  // Nested run: parent_run_id is set to orchestrator's id automatically.
  await dt.run("sub-agent", { model: "gpt-4o-mini" }, async (childRun) => {
    childRun.finalAnswer();
  });
  parentRun.finalAnswer();
});
```

Threading rides `AsyncLocalStorage`, so it survives `await`s within the same
async context. Pass `parentRunId` explicitly if you ever need to link across a
boundary the async context can't cross (it always wins over the inherited id).

### Deploy markers

```typescript
dt.markDeploy("my-agent", "v1.4.2", { commit: "abc123f", environment: "production" });
```

### Runs that open themselves

A client alone is enough for a script that uses a wrapped OpenAI,
Anthropic or Mistral client: a call with no run active opens an *implicit*
run, the calls that follow attach to it, and it closes after 30s without
events (`implicitRunIdleS`, env `DUNETRACE_IMPLICIT_RUN_IDLE_S`), at
`dt.shutdown()`, or at process exit. Such a run is marked (`implicit: true`,
`opened_by`) and the detector holds its signals in shadow, because its
boundary is a guess. `wrapGenerateText` and `wrapStreamText` open an exact
run around the call instead, closed when the call settles, which is what you
want for anything on the Vercel AI SDK. An uncaught exception becomes
`run.errored`. `implicitRuns: false` or `DUNETRACE_IMPLICIT_RUNS=0` turns the
guessing off. The full set of rules, in the order they apply, is in
[auto-instrumentation.md](integrations/auto-instrumentation.md#runs-that-open-themselves).
`DUNETRACE_DSN=https://<api_key>@host` configures endpoint and key in one value.

### OpenTelemetry export

Set `DUNETRACE_OTEL_ENABLED=1` and `DUNETRACE_OTEL_ENDPOINT` and the client
sends every run to your OTLP backend as spans, next to its own ingest. Needs
the `@opentelemetry/*` packages installed; see
[OpenTelemetry export](integrations/opentelemetry.md) for the full variable
list, or pass your own `DunetraceOtelExporter` as the `exporter` option.

### Grafana / Loki (no HTTP ingest)

```typescript
const dt = new Dunetrace({ emitAsJson: true, endpoint: null });
```

### Tuning detectors

Edit `detectors.yml` on the server, then restart **both** the detector and the ingest service — ingest serves the same file to SDKs over `GET /v1/detector-config`, so restarting only the detector leaves every agent's in-path pass on the old thresholds for the life of the ingest process:

```bash
docker compose restart detector ingest
```

```yaml
default:
  tool_loop:
    threshold: 5
my-agent:              # category name must match agent_id
  context_bloat:
    growth_factor: 5.0
```

### Manual client (no npm package)

If you can't add the `dunetrace` npm dependency, a self-contained client can be copied directly into your project — it sends events synchronously at run completion instead of background-buffering. Ask in the repo's discussions for the current reference implementation, or read `packages/sdk-ts/src/client.ts` and port the parts you need.

### Data handling

User input, tool arguments, retrieved content, and completions are sent to the backend over TLS as-is — content-aware detectors need to see what the agent actually said and did. Self-host for an air-gapped deployment. Full detector list: [docs/detectors.md](detectors.md).

### Tests

```bash
cd packages/sdk-ts && npm test
```
