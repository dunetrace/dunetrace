# Integrating a Python Agent with Dunetrace

<!--dunetrace:instrument
framework: custom-python
language: python
install: pip install dunetrace
primary_symbol: dunetrace.Dunetrace
mechanism: decorator
opens_own_run: true
requires_run_context: false
target_file: the module defining your agent's entry function
target_example: `app/agent.py`, `src/agent.py`, or the function `main.py` calls
target_hints: ["chat.completions.create", "messages.create", "client.responses.create"]
emits: [run.started, run.completed, run.errored, llm.called, llm.responded, tool.called, tool.responded]
verify_cmd: SCENARIO=failures python packages/sdk-py/examples/decorator_agent.py
-->

> **Using TypeScript/Node.js?** See [integrate-typescript-agent.md](./integrate-typescript-agent.md).
> **Using LangChain, CrewAI, or AutoGen?** Those have dedicated guides with zero manual instrumentation — see [integrate-langchain-agent.md](./integrate-langchain-agent.md), [integrate-crewai-agent.md](./integrate-crewai-agent.md), [integrate-autogen-agent.md](./integrate-autogen-agent.md).

## Quick Start

```bash
pip install dunetrace
```

Save as `agent.py` and run it. No API key and no LLM account needed:

```python
# agent.py
from dunetrace import Dunetrace

dt = Dunetrace(endpoint="http://localhost:8001")  # local stack, no API key needed
dt.init()         # patch installed LLM/HTTP clients so their calls are recorded

@dt.tool
def web_search(query: str) -> list:
    return [f"result for {query}"]      # stand in for your real search

@dt.trace
def my_agent(question: str) -> str:
    return web_search(question)[0]

if __name__ == "__main__":
    print(my_agent("What is the capital of France?"))
    dt.shutdown()
```

```bash
python agent.py
```

Start the backend once, locally, before running this: `docker compose up -d`.

## Where this goes

Call `dt.init()` once at startup, before the first LLM call. It patches the
installed LLM clients (OpenAI, Anthropic, Mistral, Bedrock) plus httpx and
requests. **Without it, LLM calls are not recorded**: a decorated function then
reports only its `@dt.tool` calls.

Put `@dt.trace` on the **one function that represents a whole agent
turn**, and `@dt.tool` on each local function the agent calls as a tool
(outbound HTTP calls through httpx or requests are recorded without it). Nothing
else moves.

Find the entry function by locating the LLM call and walking up to the nearest
function that owns a complete request:

```bash
grep -rn "chat.completions.create\|messages.create" --include=*.py .
```

In a typical layout that function lives in `app/agent.py` or `src/agent.py`. If
the LLM call sits directly inside a FastAPI or Flask route, do not decorate the
route: after `dt.init()` each HTTP request that calls an LLM is already one run
(the ASGI/WSGI middleware in Advanced does the same by hand).

If more than one function looks like an entry point, instrument the outermost
one. Two nested `dt.run()` contexts are recorded as a parent and child run, not
as one flat run, which is usually not what you want for a single agent.

## What this does

Call `dt.init()` at startup, wrap your agent's entry point with `@dt.trace` and your tool functions with `@dt.tool`. Dunetrace then records every LLM call and tool call made inside that function, ships the trace to the backend, and detects structural failures (tool loops, retry storms, cost spikes, and 34 more) within ~15 seconds — no other code changes.

## Recommended usage pattern

`@dt.trace` + `@dt.tool` decorators, as shown above. No SDK calls needed inside
your function bodies. Both work on sync and async functions identically.

The two do different things, and the difference matters:

- **`@dt.trace` (and `@dt.agent`) opens the run.** It wraps the function in a
  `dt.run()` context, so it is what makes everything inside trackable. Put it on
  your agent's entry point.
- **`@dt.tool` attaches to a run that is already open.** Outside one it is a
  no-op: the function still runs, it just is not recorded.

That is the whole shape of instrumenting a Python agent. Something has to open
the run, and `@dt.trace` is the least invasive way to do it.

For a single-function agent that calls OpenAI/Anthropic directly, `@dt.agent()` plus auto-instrumentation is equally simple — see [Auto instrumentation](#auto-instrumentation) below.

## Initialization (optional)

```python
dt = Dunetrace(endpoint="http://localhost:8001")   # default — local dev, no key needed
dt.init(agent_id="my-production-agent")             # optional: fixed default agent ID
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

The Python SDK reads `DUNETRACE_API_KEY` and `DUNETRACE_API_URL` from the
environment, so the usual production wiring needs no key in code:

```python
dt = Dunetrace()   # endpoint + api_key from DUNETRACE_ENDPOINT / DUNETRACE_API_KEY
```

Passing them explicitly also works:

```python
dt = Dunetrace(endpoint="https://your-ingest", api_key="dt_...")
```

Events are shipped from a background thread, so anything still buffered when the
process exits needs flushing. The SDK registers an `atexit` hook that does this
for you, which is what makes short-lived scripts, CLIs and one-shot jobs work
without ceremony.

Still call `dt.shutdown()` explicitly where you can — it flushes at a point you
control, with a full timeout rather than the shorter at-exit one, and surfaces
delivery problems while your process is still alive to log them. Calling it
cancels the at-exit hook, so events are never sent twice.

Set `DUNETRACE_ATEXIT_TIMEOUT` to change how long the at-exit flush may block
interpreter shutdown (seconds, default `2`), or to `0` to disable it entirely.

## Auto instrumentation

`dt.auto_instrument()` patches `openai`, `anthropic`, `mistral`, `botocore`
(AWS Bedrock), `httpx`, `requests`, `langchain`, `langgraph` and `crewai`,
so every LLM/HTTP call **inside an open run** is tracked with no manual event
calls.

> **Give the agent a run boundary.** `@dt.agent` / `@dt.trace` below (or an
> explicit `with dt.run(...)`, or the ASGI/WSGI middleware) mark exactly where a
> run starts and ends. Without one, a patched LLM call still records: after
> `dt.init()` it opens an *implicit* run that closes after 30s idle, held in
> shadow and never acted on by policies, because its boundary is a guess.
> HTTP-only activity attaches to a run but never opens one. See
> [auto-instrumentation.md](./integrations/auto-instrumentation.md#runs-that-open-themselves).

The decorator supplies the run, so this is tracked:

```python
dt.init(agent_id="my-production-agent")
dt.auto_instrument()

@dt.agent(model="gpt-4o", tools=["web_search"])
def run_agent(query: str) -> str:
    response = openai_client.chat.completions.create(
        model="gpt-4o",
        messages=[{"role": "user", "content": query}],
    )
    return response.choices[0].message.content
```

Uninstalled frameworks are silently skipped. Restrict to specific clients with `dt.auto_instrument(["openai", "anthropic"])`.

## Verification

Run your agent once, then check:

1. **Dashboard** — `http://localhost:3000` — the run appears within ~15 seconds
2. **Runs API** — `GET http://localhost:8002/v1/runs?agent_id=<your-agent-id>`

To confirm detectors and alerts fire end-to-end:

```bash
SCENARIO=failures python packages/sdk-py/examples/decorator_agent.py
```

This runs three agents that intentionally trigger `TOOL_LOOP`, `RETRY_STORM`, and `RAG_EMPTY_RETRIEVAL` — each should appear in the dashboard within ~15 seconds.


### If nothing arrives

Work down this list. The first two cover almost every case.

1. **Is a run open?** This integration opens its own run, so there is nothing to wrap. Confirm `dt.init()` actually ran, and ran **before** the first LLM call. Without it the run carries `@dt.tool` calls but no LLM calls.

2. **Did the process flush?** A normal exit flushes what is still buffered, but
   a process that is killed, exits through `os._exit()`, or is frozen (a
   serverless function after it returns) loses it. Call `dt.shutdown()` before
   the process ends, or `dt.flush(block=True)` before a handler returns. See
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

5. **Watch the events.** `Dunetrace(emit_as_json=True)` also prints every event
   as a JSON line, and `Dunetrace(debug=True)` logs each batch as it ships, with
   its event count and HTTP status.

**Runs appear but no signals?** That is usually correct, not a fault. The
detector polls every 5 seconds, and a healthy run produces no signals. Only
`STEP_COUNT_INFLATION` waits for run history (20 clean runs); the other
detectors use static thresholds until a baseline exists. Check
`docker compose logs detector` if you expected one, and see
[Troubleshooting](troubleshooting.md#2-my-run-completed-but-i-see-no-signals).

---

## Advanced (optional)

### FastAPI / ASGI middleware

One line — each HTTP request becomes one agent run.

```python
from dunetrace import Dunetrace, DunetraceASGIMiddleware
from fastapi import FastAPI

dt = Dunetrace(endpoint="http://localhost:8001")
dt.auto_instrument()
app = FastAPI()
app.add_middleware(DunetraceASGIMiddleware, dt=dt, agent_id="my-api-agent", model="gpt-4o")
```

Flask / Django: use `DunetraceWSGIMiddleware` the same way.

The run opens before your handler reads the request, so its user input is only
`POST /chat`. Detectors and semantic evaluators that compare against what the
user asked then have nothing to compare with. Say where the text is:

```python
app.add_middleware(
    DunetraceASGIMiddleware,
    dt=dt,
    agent_id="my-api-agent",
    user_input=lambda scope, body: json.loads(body)["message"],
)
```

The function gets the ASGI scope (or WSGI environ) and the raw body. If it
raises or returns nothing, the run falls back to the request line. So does a body
over 1 MB, such as a file upload, which is passed straight to your app.

### Manual `dt.run()` context manager

Use this for full control over every event — useful when decorators/middleware don't fit your architecture:

```python
with dt.run("my-agent", user_input=query, model="gpt-4o", tools=["web_search"]) as run:
    run.llm_called("gpt-4o", prompt_tokens=150)
    response = call_llm(query)
    run.llm_responded(
        completion_tokens=30, latency_ms=820, finish_reason="stop", output=response
    )

    run.tool_called("web_search", {"query": query})
    result = web_search(query)
    run.tool_responded("web_search", success=True, output=result)

    run.final_answer()
```

Pass the response text as `output=`: `output_length` defaults to its length.
A response reported with neither reads as empty, and an empty response that
stopped normally is what `EMPTY_LLM_RESPONSE` fires on. If you can't send the
text, pass `output_length=` with its real size instead.

Full `RunContext` API: `llm_called` / `llm_responded`, `tool_called` / `tool_responded`, `retrieval_called` / `retrieval_responded`, `external_signal`, `final_answer`.

### `get_current_run()`

Access the active run from any helper without threading it through your call stack:

```python
from dunetrace import get_current_run

def some_helper():
    run = get_current_run()
    if run:
        run.tool_called("cache_lookup")
```

### Already instrumented with OpenTelemetry / OpenLLMetry

```python
from dunetrace.integrations.otel_receiver import DunetraceOTelReceiver
DunetraceOTelReceiver.attach(tracer_provider, dt, agent_id="my-agent")
```

No agent code changes required.

### Grafana / Loki (no HTTP ingest)

```python
dt = Dunetrace(emit_as_json=True)
```

Writes each event as an NDJSON line to stdout instead of (or alongside) HTTP ingest.

### Tuning detectors

Edit `detectors.yml` on the server, then restart **both** the detector and the ingest service — ingest serves the same file to SDKs over `GET /v1/detector-config`, so restarting only the detector leaves every agent's in-path pass on the old thresholds for the life of the ingest process:

```bash
docker compose restart detector ingest
```

No code changes:

```yaml
default:
  tool_loop:
    threshold: 3
my-production-agent:       # per-agent-id override
  tool_loop:
    threshold: 6
```

### Configuring alerts

```env
SLACK_WEBHOOK_URL=https://hooks.slack.com/services/...
SLACK_MIN_SEVERITY=HIGH
```

### Data handling

User input, tool arguments, and completions are sent to the backend over TLS as-is — content-aware detectors need to see what the agent actually said and did. Self-host for an air-gapped deployment. Full detector list: [docs/detectors.md](detectors.md).
