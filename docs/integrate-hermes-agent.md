# Hermes Agent Integration

<!--dunetrace:instrument
framework: hermes
language: python
install: pip install dunetrace hermes-agent
primary_symbol: dunetrace.integrations.hermes.DunetraceHermesPlugin
mechanism: plugin
opens_own_run: true
requires_run_context: false
target_file: startup, before the first run_conversation()
target_example: `main.py`
target_hints: ["AIAgent(", "run_conversation("]
emits: [run.started, run.completed, run.errored, llm.called, llm.responded, tool.called, tool.responded]
verify_cmd: SCENARIO=tool_loop PYTHONPATH=packages/sdk-py python packages/sdk-py/examples/hermes_agent.py
-->

## Quick Start

```bash
pip install dunetrace hermes-agent
```

```python
# agent.py
import os

from run_agent import AIAgent
from dunetrace import Dunetrace
from dunetrace.integrations.hermes import DunetraceHermesPlugin

dt = Dunetrace(endpoint="http://localhost:8001")   # local stack, no API key needed
plugin = DunetraceHermesPlugin(dt, agent_id="my-agent", model="hermes-3-llama-3.1-70b")
plugin.attach()   # registers hooks with the Hermes global PluginManager, once per process

agent = AIAgent(api_key=os.getenv("OPENAI_API_KEY"), model="gpt-4o-mini", quiet_mode=True)
result = agent.run_conversation("What is the capital of France?")

dt.flush()
```

Start the backend once, locally, before running this: `docker compose up -d`.

## Where this goes

`plugin.attach()` registers with the Hermes global `PluginManager` and
goes **once per process**, before the first `run_conversation()`.

```bash
grep -rn "AIAgent(\|run_conversation(" --include=*.py .
```

Each `run_conversation()` call becomes one Dunetrace run, keyed on Hermes's own
`turn_id`.

## What this does

Dunetrace hooks into [Hermes Agent](https://github.com/nousresearch/hermes-agent)'s plugin system — every LLM call, tool call, and session boundary is captured with no changes to your agent code. Each `run_conversation()` call becomes one Dunetrace run (Hermes's `turn_id` is used as the `run_id`).

## Policies and approvals

Policies act on Hermes's tool calls. A refused call never runs, and the model is
told why.

- **`stop`** refuses the tool call it fires on and every later one in the same
  turn. Hermes has no way to end a turn from a tool hook, so the model still
  gets to answer. The run is recorded as errored, with the policy's name.
- **`require_approval`** holds the call until someone decides. Hermes gives a
  hook 30 seconds by default and then refuses the call itself, so set
  `plugins.hook_callback_timeout` in the Hermes config above the policy's
  `timeout_s`.

Needs a Hermes version whose `pre_tool_call` hook can block. On one that only
observes, the plugin's answer is ignored and the tool runs, so check with one
denied call before relying on it. See
[Where policies are enforced](policies.md#where-policies-are-enforced).

## Verification

```bash
SCENARIO=tool_loop PYTHONPATH=packages/sdk-py python packages/sdk-py/examples/hermes_agent.py
```

Check the dashboard at `http://localhost:3000` — the run and the `TOOL_LOOP` signal should appear within ~15 seconds. Other scenarios: `happy`, `retry`, `abandon`, `edge`, `real`, `real_loop`, `all` (default).


### If nothing arrives

Work down this list. The first two cover almost every case.

1. **Is a run open?** This integration opens its own run, so there is nothing to wrap. Confirm the registration call (`DunetraceHermesPlugin`) actually ran, and ran **before** the first agent invocation.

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

### Persistent plugin (CLI users)

Install the plugin once so it activates for every `hermes` CLI session — see `~/.hermes/plugins/` in the Hermes docs for the plugin registration format. Configure via env vars: `DUNETRACE_ENDPOINT` (ingest), `DUNETRACE_API_URL` (Customer API, needed for approvals), `DUNETRACE_API_KEY`, `DUNETRACE_AGENT_ID`. `DUNETRACE_API_URL` on its own is still read as the ingest endpoint, as it was up to 0.6.2, with a warning.

### Data handling

User message, tool arguments, and error messages are sent to the backend as-is (`input_text`, `args`, `error`); token counts and latency as plain numbers.
