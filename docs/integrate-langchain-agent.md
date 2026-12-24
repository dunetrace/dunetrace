# Integrating a LangChain Agent with Dunetrace

<!--dunetrace:instrument
framework: langchain
language: python
install: pip install 'dunetrace[langchain]' langchain-openai
primary_symbol: dunetrace.integrations.langchain.DunetraceCallbackHandler
mechanism: callback-handler
opens_own_run: true
requires_run_context: false
target_file: the module that builds and invokes the graph or executor
target_example: `app/graph.py`, `src/agent.py`
target_hints: ["create_agent", "create_react_agent", "create_deep_agent", "define_deep_agent", "StateGraph", "AgentExecutor", "builder.compile(", ".invoke(", ".ainvoke("]
emits: [run.started, run.completed, run.errored, llm.called, llm.responded, tool.called, tool.responded, retrieval.called, retrieval.responded, memory.written, memory.read, memory.cleared]
verify_cmd: SCENARIO=tool_loop python packages/sdk-py/examples/langchain_agent.py
-->

> **Looking for `dt.auto_instrument()` instead?** It patches LangChain for you, no callback object needed, and a LangGraph `invoke` / `stream` (including `create_agent`) opens its own run. See [auto-instrumentation.md](./integrations/auto-instrumentation.md).

## Quick Start

```bash
pip install 'dunetrace[langchain]' langchain-openai
```

```python
from dunetrace import Dunetrace
from dunetrace.integrations.langchain import DunetraceCallbackHandler
from langchain_openai import ChatOpenAI
from langchain.agents import create_agent

dt = Dunetrace(endpoint="http://localhost:8001")   # local stack, no API key needed
callback = DunetraceCallbackHandler(dt, agent_id="my-agent", model="gpt-4o")

agent = create_agent(ChatOpenAI(model="gpt-4o"), tools=[])
result = agent.invoke(
    {"messages": [("human", "What is the capital of France?")]},
    config={"callbacks": [callback]},   # <-- this is the whole integration
)

dt.shutdown()
```

Start the backend once, locally, before running this: `docker compose up -d`.

## Where this goes

The handler is passed at the **top-level** `.invoke()` / `.ainvoke()`,
the one call that runs the whole agent. That is the only place it can open a run
from, because run creation hangs off LangChain's `on_chain_start`, which fires
only for a callback attached at the top-level chain or agent invoke.

Find it with:

```bash
grep -rn "create_agent\|create_react_agent\|AgentExecutor\|StateGraph\|\.invoke(" --include=*.py .
```

Typically `app/graph.py` or `src/agent.py`. Attach the handler where the graph
is invoked, not where a node is defined. A handler passed to a node's own
`config` records that node's LLM call but never opens a run, so the events have
nothing to attach to.

Two call sites to be careful about: a `.stream()` / `.astream()` loop takes the
same `config={"callbacks": [...]}`, and a LangServe or FastAPI route invokes the
graph inside the request handler, which is still the right place.

## What this does

`DunetraceCallbackHandler` plugs into LangChain's callback system and translates every LLM call, tool call, and retriever call into Dunetrace events automatically — no changes to your agent logic. Works with LangChain v1's `create_agent`, LangGraph custom graphs, and the older `create_react_agent` / `AgentExecutor` the same way; just pass the same `callback` in `config={"callbacks": [...]}`. Async (`ainvoke`) works identically to sync (`invoke`).

## Constructor options

| Parameter | Required | Description |
|---|---|---|
| `agent_id` | Yes | Identifier shown in the dashboard |
| `system_prompt` | No | Used to compute a version fingerprint when your prompt changes |
| `model` | No | Model name for display and detector context |
| `tools` | No | Tool name list — used by `TOOL_AVOIDANCE` |

## Known limitations

**`auto_instrument()` opens a run for LangGraph, not for every chain.** A
LangGraph graph opens its own. For a plain LCEL chain or an `AgentExecutor`,
wrap the top-level call in `dt.run(...)`, or use the callback handler above.

## Policies and approvals

Policies you add with `dt.add_policy()` or in the dashboard are enforced here,
sync and async. A `stop` raises `PolicyViolation` and a refused approval raises
`ApprovalDenied` out of `agent.invoke()`, before the tool runs. Conditions see
the tool's arguments as `args.<name>`. Needs `dunetrace` newer than 0.6.1: see
[Where policies are enforced](policies.md#where-policies-are-enforced).

## Verification

```bash
SCENARIO=tool_loop python packages/sdk-py/examples/langchain_agent.py
```

Calls `web_search` six times in one run, triggering `TOOL_LOOP`. Check the dashboard at `http://localhost:3000` — the signal should appear within ~15 seconds.


### If nothing arrives

Work down this list. The first two cover almost every case.

1. **Is a run open?** This integration opens its own run, so there is nothing to wrap. Confirm the registration call (`DunetraceCallbackHandler`) actually ran, and ran **before** the first agent invocation.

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

### RAG agents

Retriever calls are captured automatically — no extra code. `result_count` and `top_score` are extracted from document metadata (`score`, `relevance_score`, or `similarity`), feeding `RAG_EMPTY_RETRIEVAL`.

### Accessing the run inside a tool

`get_current_run()` returns the active run inside a tool, under both `invoke()`
and `ainvoke()`. Keep the `if run:` guard so the tool also works when it is
called with no run open:

```python
from dunetrace import get_current_run

@tool
def web_search(query: str) -> str:
    run = get_current_run()             # None when no run is open
    if run and rate_limited():
        run.external_signal("rate_limit", source="serpapi")
    return do_search(query)
```

### Concurrent invocations

The handler is thread-safe — one instance can be shared across concurrent `invoke()` calls, each tracked independently by LangChain's own root `run_id`. Stale runs (never completed after 30 minutes) are pruned automatically.

### What's captured

Every LLM call (model, tokens, latency, raw prompt/completion), every tool call (name, success/failure, raw args/output — including framework-handled errors via `handle_tool_error=True`), every retriever call (index, count, score, raw query), and run-level totals. Not captured: intermediate sub-chain inputs/outputs (only the root chain boundary is a run), and streaming token counts in some provider/version combinations.

### Troubleshooting

- **No runs appear** — confirm `dt.shutdown()` was called; try `Dunetrace(debug=True)` for verbose logs
- **Token counts missing** — some providers/LangChain versions omit `token_usage`; the handler falls back to `usage_metadata`, and omits the fields entirely if both are absent (doesn't break detectors)
- **Detectors fire too aggressively** — tune thresholds in `detectors.yml` and restart the detector service
