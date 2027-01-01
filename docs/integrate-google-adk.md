# Integrating a Google ADK Agent with Dunetrace

<!--dunetrace:instrument
framework: google-adk
language: python
install: pip install 'dunetrace[google-adk]'
primary_symbol: dunetrace.integrations.google_adk.DunetracePlugin
mechanism: plugin
opens_own_run: true
requires_run_context: false
target_file: where the ADK App or Runner is built
target_example: `agent.py`, `main.py`, `src/app.py`
target_hints: ["from google.adk", "App(", "Runner(", "InMemoryRunner("]
emits: [run.started, run.completed, run.errored, llm.called, llm.responded, tool.called, tool.responded]
verify_cmd: python adk_check.py  # the script under Verification; no API key needed
-->

## Quick Start

```bash
pip install 'dunetrace[google-adk]'
```

Requires `google-adk` 2.17 or later, below 3.

```python
from google.adk.agents import LlmAgent
from google.adk.apps import App
from google.adk.runners import InMemoryRunner
from dunetrace import Dunetrace
from dunetrace.integrations.google_adk import DunetracePlugin

dt = Dunetrace(endpoint="http://localhost:8001")   # local stack, no API key needed

root_agent = LlmAgent(name="assistant", model="gemini-2.5-flash", instruction="You are helpful.")

app = App(
    name="my_app",
    root_agent=root_agent,
    plugins=[DunetracePlugin(dt, agent_id="my-agent", model="gemini-2.5-flash")],
)
runner = InMemoryRunner(app=app)
```

Run the agent as usual with `runner.run_async(...)`, and call `dt.shutdown()`
before the process exits. Start the backend once, locally, before running
this: `docker compose up -d`.

## Where this goes

Add the plugin where the ADK `App` (or `Runner`) is built, once. Agent
definitions are untouched. Find it with:

```bash
grep -rn "App(\|Runner(\|InMemoryRunner(" --include=*.py .
```

Pass it in `App(plugins=[...])`. ADK 2.17 still accepts `Runner(plugins=[...])`
but deprecates it. A plugin applies to every agent under that app, sub-agents
and `AgentTool` agents included, so one is enough.

## What this does

`DunetracePlugin` is a native ADK plugin (`BasePlugin`). Each ADK invocation,
meaning one `run_async` call, becomes one Dunetrace run:

| ADK callback | Dunetrace event |
|---|---|
| `before_run_callback` | `run.started` |
| `after_run_callback` | `run.completed` |
| `on_run_error_callback` | `run.errored` |
| `before_model_callback` | `llm.called` |
| `after_model_callback` | `llm.responded` (the complete response, not each streamed fragment) |
| `on_model_error_callback` | `llm.responded` with `finish_reason: error` |
| `before_tool_callback` | `tool.called` |
| `after_tool_callback` / `on_tool_error_callback` | `tool.responded` |

The run's input is the user message of the invocation. Token counts come from
the response's `usage_metadata`: input includes tool-use prompt tokens, and
output includes thinking tokens, so cost estimates cover both. Thinking is not
also reported as `reasoning_tokens`, so token totals count it once. A response
that carries function calls reports `finish_reason: tool_calls`; otherwise the
provider's own value is kept (Gemini's `STOP`, `MAX_TOKENS`, ...).

A nested invocation, such as an `AgentTool` that shares the parent's plugins,
becomes its own run with `parent_run_id` set to the calling run. So does an
invocation started inside an open `dt.run()`. One plugin instance can serve
concurrent invocations.

### Constructor options

| Parameter | Required | Description |
|---|---|---|
| `client` | Yes | The `Dunetrace` client |
| `agent_id` | Yes | Identifier shown in the dashboard, used for every run this plugin records |
| `system_prompt` | No | Used for the version fingerprint |
| `model` | No | Shown on `run.started`; used for a model call whose request names no model |
| `tools` | No | Tool name list, for `run.started` and `TOOL_AVOIDANCE` |
| `name` | No | ADK plugin name, default `"dunetrace"`; must be unique within an app |

## Known limitations

**Policies and approvals are not enforced yet.** The plugin only records. A
`stop` policy does not stop the run, a `require_approval` policy does not
pause the tool, and neither sends `policy.triggered`. This also holds for a
`@dt.tool` function called from inside an ADK tool while the plugin's run is
active.

**A cancelled invocation never closes its run.** When the task running an
invocation is cancelled from outside (`asyncio.timeout`, task cancellation, a
client disconnect), ADK calls neither `after_run_callback` nor
`on_run_error_callback`. The run stays open without `run.completed` or
`run.errored`. The run is dropped from memory once it has been idle for 30
minutes with no call in flight, but only when a later invocation starts on the
same plugin; until then it stays in memory. The next invocation, in the same
task or any other, is recorded normally. A
run that ends because the caller stopped reading events early is recorded as
`run.completed`, since ADK reports it through `after_run_callback`.

**Cancelled model and tool calls have no response.** ADK reports a cancelled
call to the error callbacks. It is not counted as a failure: its
`llm.called` or `tool.called` is kept and no response is sent.

**A model call answered by another callback has no response.** When another
plugin or an agent `before_model_callback` returns a response itself (a cache,
say), the model is not called and ADK fires no further model callback. That
call's `llm.called` stays without an `llm.responded`.

**Overlapping calls of one tool are reported late.** Dunetrace pairs a tool's
response with its call by tool name. When the model calls the same tool more
than once in one turn and the calls run at the same time, only one of them
has an open `tool.called` at a time. Each of the others sends `tool.called`
when the open one finishes, or together with its own `tool.responded` if it
finishes first. For those calls the `tool.called` timestamp and step mark
when it was reported, not when the tool started. `latency_ms` is still
measured from the real start. A queued call that is cancelled before it is
reported sends its `tool.called` only after the open call settles, and never
gets a response, so it cannot take the open call's result. Calls of different
tools, and calls of one tool that do not overlap, are reported as they start.

**Do not wrap ADK tools in `@dt.tool` as well.** Both would record the same
call, so it appears twice.

**Live (bidirectional streaming) runs are not covered.** Only `run_async` /
`run` invocations were tested.

### LiteLLM models

ADK's `LiteLlm` model works with the plugin, and each call is recorded once,
as `llm.called` / `llm.responded`. That holds with `dt.auto_instrument()` on:
while a model call is in flight, the plugin switches off the
auto-instrumentation patches for it. Without that, the `httpx` patch would
record every LiteLLM request a second time, as a tool call named after the
provider's host (`api.openai.com`, `api.anthropic.com`). LiteLLM sends both
OpenAI and Anthropic requests through `httpx`, not through the `openai` /
`anthropic` client methods that auto-instrumentation patches, so the
duplicate would be a phantom tool call rather than a second LLM call. HTTP
requests your own tools make are still recorded.

## Verification

This script needs no model account and no API key: the model is scripted.
Save it as `adk_check.py` and run it with the backend up.

```python
# adk_check.py
import asyncio

from google.adk.agents import LlmAgent
from google.adk.apps import App
from google.adk.models.base_llm import BaseLlm
from google.adk.models.llm_response import LlmResponse
from google.adk.runners import InMemoryRunner
from google.genai import types

from dunetrace import Dunetrace
from dunetrace.integrations.google_adk import DunetracePlugin


class ScriptedModel(BaseLlm):
    model: str = "scripted"

    async def generate_content_async(self, llm_request, stream=False):
        last = llm_request.contents[-1]
        if not any(p.function_response for p in last.parts or []):
            call = types.FunctionCall(name="lookup", args={"q": "Paris"}, id="c1")
            yield LlmResponse(content=types.Content(role="model", parts=[types.Part(function_call=call)]))
        else:
            yield LlmResponse(content=types.Content(role="model", parts=[types.Part(text="Paris it is.")]))


async def lookup(q: str) -> dict:
    """Look something up."""
    return {"answer": q}


async def main() -> None:
    dt = Dunetrace(endpoint="http://localhost:8001")
    plugin = DunetracePlugin(dt, agent_id="adk-check", model="scripted", tools=["lookup"])
    agent = LlmAgent(name="assistant", model=ScriptedModel(), tools=[lookup])
    runner = InMemoryRunner(app=App(name="adk_check", root_agent=agent, plugins=[plugin]))
    session = await runner.session_service.create_session(app_name="adk_check", user_id="u")
    message = types.Content(role="user", parts=[types.Part(text="What is the capital of France?")])
    async for _ in runner.run_async(user_id="u", session_id=session.id, new_message=message):
        pass
    print("run_id:", plugin.last_run_id)
    dt.shutdown()


asyncio.run(main())
```

```bash
python adk_check.py
```

Check the dashboard at `http://localhost:3000`: agent `adk-check` should show
one run with two LLM calls and one `lookup` tool call within about 15 seconds.
To see the events without a backend, build the client with
`Dunetrace(endpoint="http://localhost:8001", emit_as_json=True)`, which also
prints every event as a JSON line.

### If nothing arrives

Work down this list. The first two cover almost every case.

1. **Is the plugin registered?** This integration opens its own run, so there
   is nothing to wrap. Confirm `DunetracePlugin` is in the `plugins` of the
   `App` (or `Runner`) that actually runs the agent. A second runner built
   elsewhere without it records nothing.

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
