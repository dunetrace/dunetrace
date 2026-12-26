# Dunetrace SDK

Runtime observability for AI agents. Detects tool loops, context bloat, prompt injection, and 20 other failure patterns in real-time — with a Slack alert while the run is still live.

Zero external dependencies.

## Install

```bash
pip install dunetrace                    # core SDK
pip install 'dunetrace[langchain]'       # + LangChain / LangGraph
pip install 'dunetrace[otel]'            # + OpenTelemetry exporter
pip install 'dunetrace[regex]'           # + per-match timeout for policy `matches` patterns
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

**2. Point the SDK at it**, with `endpoint="http://localhost:8001"` as below or
`export DUNETRACE_ENDPOINT=http://localhost:8001`. There is no default
endpoint: `Dunetrace()` with neither raises `MissingEndpointError`, naming the
fix, instead of quietly sending events nowhere.

**3. Instrument your agent.**

**LangChain / LangGraph**

```python
from dunetrace import Dunetrace
from dunetrace.integrations.langchain import DunetraceCallbackHandler

dt = Dunetrace(endpoint="http://localhost:8001")
callback = DunetraceCallbackHandler(dt, agent_id="my-agent")

result = agent.invoke(input, config={"callbacks": [callback]})
dt.shutdown()
```

**Pure Python / custom agent — decorator style**

```python
from dunetrace import Dunetrace

dt = Dunetrace(endpoint="http://localhost:8001")

@dt.tool                                  # auto-emits tool.called / tool.responded
def web_search(query: str) -> list: ...   # args are redacted + capped, then transmitted

@dt.trace                                 # agent_id defaults to "my_agent"
def my_agent(question: str) -> str:
    return web_search(question)[0]        # zero SDK calls needed inside function bodies
```

`@dt.trace` supports bare usage (`@dt.trace` with no parens), explicit agent ID (`@dt.trace("research-agent")`), and keyword args (`@dt.trace(model="gpt-4o")`). `@dt.tool` works on both sync and async functions and is a no-op when called outside a run context.

**Or with `@dt.agent` + auto-instrumentation:**

```python
dt.init(agent_id="my-agent")   # patches openai, anthropic, mistral, httpx, requests, langchain, crewai

@dt.agent(model="gpt-4o")      # agent_id inherited from init()
def run_agent(query: str) -> str:
    return openai_client.chat.completions.create(...).choices[0].message.content
```

LangChain/LangGraph and CrewAI agents need zero manual callback wiring — see [docs/integrations/auto-instrumentation.md](../../docs/integrations/auto-instrumentation.md) for how agent attribution is resolved.

**FastAPI / Flask** — one line each, see [docs/integrate-custom-python-agent.md](../../docs/integrate-custom-python-agent.md).

## Runs that open themselves

After `dt.init()`, every event still belongs to a run even if you never write
one. LangGraph `invoke`/`stream`, CrewAI `kickoff`, and each FastAPI/Flask
request that calls a model open an exact run around themselves (the request
boundary is installed on apps built after `dt.init()`, and steps aside for a
`DunetraceASGIMiddleware` you added yourself). A patched LLM call outside all of
those opens an *implicit* run: the calls that follow attach to it, and it closes
after 30s without events (not while a call or stream is in flight), after 10
minutes or 1,000 events, at `dt.shutdown()`, or at process exit. It is marked
(`implicit: true`, `opened_by`), its signals are held in shadow, and policies
never act on it. An unhandled exception becomes `run.errored`. Turn the
guessing off with `Dunetrace(implicit_runs=False)` or `DUNETRACE_IMPLICIT_RUNS=0`.
`DUNETRACE_DSN=https://<api_key>@host` sets endpoint and key in one value. The
rules, in order, are in
[docs/integrations/auto-instrumentation.md](../../docs/integrations/auto-instrumentation.md#runs-that-open-themselves).

## What it detects

38 detectors run on every completed run — no configuration, no LLM. A few of the main ones:

| Detector                  | What it catches                                            | Severity    |
| ------------------------- | ---------------------------------------------------------- | ----------- |
| `TOOL_LOOP`               | Same tool called 3+ times in a 5-call window               | HIGH        |
| `RETRY_STORM`             | Same tool fails 3+ times in a row                          | HIGH        |
| `PROMPT_INJECTION_SIGNAL` | Input matches known injection / jailbreak patterns         | CRITICAL    |
| `COST_SPIKE`              | Total tokens 3× above per-agent P75 baseline               | MEDIUM      |
| `PREMATURE_TERMINATION`   | Agent claims success right after a tool call it made actually failed | HIGH/CRITICAL |
| `RUNAWAY_ITERATION`       | Step or cost ceiling crossed with no completion signal      | HIGH/CRITICAL |

→ [docs/detectors.md](../../docs/detectors.md) for the full list of 38 detectors


## Output modes


| Mode                  | How to enable                                   | Destination                                      |
| --------------------- | ----------------------------------------------- | ------------------------------------------------ |
| HTTP ingest (default) | `endpoint="http://…"`                           | Dunetrace backend → detection, alerts, dashboard |
| Loki NDJSON           | `emit_as_json=True`                             | stdout → Promtail / Grafana Alloy                |
| OpenTelemetry         | `otel_exporter=DunetraceOTelExporter(provider)` | Tempo, Honeycomb, Datadog, Jaeger                |


## What leaves the process

Every free-text field the SDK ships — tool args and output, LLM output,
retrieval query/content, memory values, `input_text` and `system_prompt` — is
**capped** at `max_field_chars` (default 8192, the same limit the OTLP ingest
path enforces). A capped field carries `<field>_truncated: true` and
`<field>_original_length: N` beside it; an uncapped field carries neither, so
ordinary payloads are unchanged. Length fields such as `output_length` always
report the real size, and `ToolCall.args_length` keeps the real length so
`OVERSIZED_TOOL_ARGUMENTS` still fires in-path. In-path detectors read the
capped text — the same text the server sees.

Structured tool args (`tool_called` and approval requests) are also
**redacted by key** before they are serialised: any value under
`authorization`, `api_key`, `apikey`, `token`, `secret`, `password`, `cookie`
or `set-cookie` becomes `"[REDACTED]"`. Matching is case-insensitive after
normalising `-` to `_`, and a key matches when it equals an entry *or ends
with* `_<entry>` — so `Authorization`, `X-Api-Key`, `access_token`,
`client_secret` and `db_password` are all caught. Nested dicts and lists of
dicts are walked; keys are kept, only values are replaced. Plain-text fields
are capped, not redacted.

```python
dt = Dunetrace(
    max_field_chars=4096,                 # env: DUNETRACE_MAX_FIELD_CHARS; 0 disables the cap
    redact_keys=["x-session-id", "ssn"],  # extends the built-in denylist
    redact=lambda args: {**args, "account": "***"},  # runs first, then the denylist
)
```

`redact` receives a shallow copy of the args dict and must return a new dict.
If it raises or returns a non-dict, the SDK logs a WARNING once per process,
drops its output and continues with the built-in denylist alone — the agent is
never blocked by its own redaction code. Policy evaluation still sees the raw
args (a policy gating on `args.amount` needs the real value); only what is
shipped and what in-path detectors read is redacted.

## Deploy markers

Annotate the detector timeline with release boundaries so you can correlate failure spikes with deploys:

```python
# Call from your deploy script, CI/CD pipeline, or app startup
dt.mark_deploy("my-agent", version="v1.4.2", commit="abc1234", env="production")
```

The dashboard renders blue dashed vertical lines at each deploy timestamp on the 30-day detector rate chart. Fire-and-forget — runs on a background thread, never blocks the caller.

Additional keyword arguments are stored as `meta` and shown on hover.

## Policies

Runtime guardrails that fire mid-run — before a failure propagates. Define conditions with any supported trigger and attach a `stop`, `switch_model`, `inject_prompt`, or `log` action.

```python
from dunetrace import Dunetrace

dt = Dunetrace(endpoint="http://localhost:8001")

# Stop the run if tool call count exceeds 5
dt.add_policy(
    name="cap tool calls",
    condition={"trigger": "tool_call_count", "operator": "gt", "value": 5},
    action={"type": "stop"},
)

# Downgrade model when cost exceeds $0.50
dt.add_policy(
    name="cost cap",
    condition={"trigger": "cost_usd", "operator": "gt", "value": 0.50},
    action={"type": "switch_model", "params": {"model": "gpt-4o-mini"}},
)

# Inject a corrective prompt when a loop is detected
dt.add_policy(
    name="loop fix",
    condition={"trigger": "signal", "operator": "contains", "value": "TOOL_LOOP"},
    action={"type": "inject_prompt", "params": {"prompt": "Stop repeating tool calls. Summarise what you know and answer."}},
)

with dt.run("my-agent", user_input=query, tools=["search"]) as run:
    ...
    # After a stop policy fires, PolicyViolation is raised
    # After switch_model fires, check run.model_override
    # After inject_prompt fires, check run.pop_prompt_addition()
```

Policies can also be defined in the dashboard and fetched automatically at run start (60-second TTL cache per agent). See [docs/policies.md](../../docs/policies.md) for the full reference.

## MCP server

Query agent signals directly from Claude Code, Cursor, or any MCP-compatible editor — no context switch to the dashboard required.

```bash
pip install dunetrace-mcp
```

Ten tools: `list_agents`, `get_agent_signals`, `get_agent_health`, `get_run_detail`, `get_agent_runs`, `search_signals`, `get_signal_detail`, `get_agent_patterns`, `summarize_agent`, `get_instrumentation_guide`.

**Claude Code** — add to `~/.claude.json`:

```json
{
  "mcpServers": {
    "dunetrace": {
      "command": "dunetrace-mcp",
      "env": {
        "DUNETRACE_API_URL": "http://localhost:8002",
        "DUNETRACE_API_KEY": "dt_dev_test"
      }
    }
  }
}
```

**Cursor** — add to `.cursor/mcp.json` in your project root (same shape as above).

Once connected, ask your editor things like:
- *"Is my agent healthy?"*
- *"What failed in the last 24 hours?"*
- *"Show me signal #42 with its fix."*
- *"Is this failure systemic or a one-off?"*

→ [docs/mcp-server.md](../../docs/mcp-server.md)

## Tests

```bash
python -m unittest discover -s tests -v          # SDK tests (no network required)
cd ../mcp-server && python -m pytest tests/ -v   # MCP server tests (no network required)
```

SDK: 620 tests · MCP server: 154 tests — both run fully offline.

## Links

- [LangChain / LangGraph](../../docs/integrate-langchain-agent.md)
- [Hermes Agent (Nous Research)](../../docs/integrate-hermes-agent.md)
- [CrewAI](../../docs/integrate-crewai-agent.md)
- [Pydantic AI](../../docs/integrate-pydantic-ai.md)
- [AutoGen](../../docs/integrate-autogen-agent.md)
- [OpenAI Agents SDK](../../docs/integrate-openai-agents.md)
- [Google ADK](../../docs/integrate-google-adk.md)
- [Haystack 2.x](../../docs/integrate-haystack-agent.md)
- [LlamaIndex](../../docs/integrate-llamaindex.md)
- [LiteLLM](../../docs/integrate-litellm.md)
- [All integration guides](../../docs/)
- [GitHub](https://github.com/dunetrace/dunetrace)
- [Issues](https://github.com/dunetrace/dunetrace/issues)
