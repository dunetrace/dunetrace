# Dunetrace MCP Server

Query agent signals, run details, and health scores directly from Claude Code, Cursor, Codex, or any MCP-compatible client — without leaving your editor.

---

## What it is

The MCP server wraps the Dunetrace Customer API in the [Model Context Protocol](https://modelcontextprotocol.io). Your editor (or any LLM) can call it as a tool and ask things like:

- *"Is my `langchain-example-agent` healthy?"*
- *"What failed in the last 24 hours?"*
- *"Show me signal #518 — what happened and how do I fix it?"*
- *"Is the TOOL_LOOP I'm seeing systemic or a one-off?"*
- *"Walk me through run `019e2314-6b7` step by step."*

All data is sourced from the Customer API over your existing Dunetrace deployment.

**The server is read-only by default.** Nine tools write through to your
deployment: `create_policy`, `toggle_policy`, `delete_policy`,
`create_custom_detector`, `activate_custom_detector`, `pause_custom_detector`,
`delete_custom_detector`, `resolve_issue`, and `trigger_explain` (which spends
an LLM call). They're flagged **✎ writes** in the tool reference below, and they
are **not registered at all** unless you opt in:

```bash
DUNETRACE_MCP_READONLY=false   # register the nine write tools
```

Read-only is the default because an MCP server feeds a model untrusted agent
output — signal evidence, tool arguments, captured LLM text — which is exactly
the shape that turns a write tool into a confused deputy. `create_policy` and
`toggle_policy` affect **live agent runs**: a `stop` policy terminates real runs
as soon as the SDK next pulls policies.

**Opting in also needs the right credential.** Seven of the nine write tools —
the three policy tools and the four custom-detector tools — call Customer API
endpoints that require an API key with the **`admin`** scope, so in prod mode
`DUNETRACE_API_KEY` has to carry it or those calls return `403`. `resolve_issue`
and `trigger_explain` work with any key for the org. Every read tool works with
an agent's ingest-only key, and that is the right key for a read-only server:
give the MCP server an admin key only when you have turned the write tools on.
In `AUTH_MODE=dev` (the local quickstart) every request is already admin, so
nothing changes there. How keys and scopes are minted is in
[Operations › Deploying](operations.md#minting-the-first-api-key).

> Earlier versions of this page advised issuing the MCP server "an API key
> scoped to reads". No read-scoped key exists in Dunetrace: an ingest-only key
> is now kept out of the seven admin-gated writes, but it can still resolve
> issues, trigger explains and submit events. Withholding the tools is the
> mechanism that actually works; the scope is the second lock, not the first.

---

## Prerequisites

- Dunetrace backend running (`docker compose up -d`)
- Python 3.11+
- The Customer API accessible at `http://localhost:8002` (or set `DUNETRACE_API_URL`)

---

## Install

```bash
pip install dunetrace-mcp
```

Or install from source (for development):

```bash
cd packages/mcp-server
pip install -e .
```

---

## Client setup

### Claude Code

Add to `~/.claude.json`:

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

Restart Claude Code. The `dunetrace` server will appear in the MCP tools list.

### Cursor

Create `.cursor/mcp.json` in your project root (or global `~/.cursor/mcp.json`):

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

### Codex / SSE clients

Run the server in SSE mode. It binds **loopback only** (`127.0.0.1:8000`) by
default:

```bash
dunetrace-mcp --sse
dunetrace-mcp --sse --port 9000            # custom port
dunetrace-mcp --sse --host 0.0.0.0         # expose it — read the warning below first
```

Point your client's tool endpoint at `http://127.0.0.1:8000/sse`.

> **The SSE server has no authentication.** There is no bearer check, no
> allow-list, nothing. Anyone who can reach the port can call every registered
> tool using *your* `DUNETRACE_API_KEY` — and under `AUTH_MODE=dev` that key is
> an admin of every org. With `DUNETRACE_MCP_READONLY=false` that includes the
> nine writing tools: `create_policy(action="stop")` terminates every
> production run of an agent as soon as the SDK next pulls policies, and
> `delete_policy` removes guardrails that are already in place.
>
> That is why the default bind is loopback and why `--host` exists: exposing it
> has to be a deliberate act. The server prints a warning on any non-loopback
> bind. If a remote client genuinely needs to reach it, put an authenticating
> reverse proxy in front and keep the server itself on loopback.

### Manual test (stdio)

```bash
dunetrace-mcp
```

The server speaks MCP over stdin/stdout. You can pipe JSON-RPC messages manually or use the MCP Inspector.

---

## Environment variables

| Variable | Default | Description |
|---|---|---|
| `DUNETRACE_API_URL` | `http://localhost:8002` | Customer API base URL |
| `DUNETRACE_API_KEY` | `dt_dev_test` | Bearer token (auth header) |
| `DUNETRACE_MCP_READONLY` | `true` | Withhold the nine write tools. Set `false` to register them |

For production, set `DUNETRACE_API_KEY` to a real key: an ingest-only key covers
every read tool; with `DUNETRACE_MCP_READONLY=false` the key must carry the
`admin` scope for the policy and custom-detector tools (see above).

---

## Tools

31 tools. **✎** marks a tool that writes to your deployment.

| Area | Tools |
|---|---|
| Agents | `list_agents`, `summarize_agent`, `get_agent_health`, `get_agent_patterns`, `get_agent_token_stats` |
| Runs | `get_agent_runs`, `get_run_detail`, `compare_runs` |
| Signals | `get_agent_signals`, `get_signal_detail`, `search_signals`, `get_failure_pattern_detail` |
| Root cause & fixes | `trigger_explain` ✎, `get_fix_status`, `list_agent_fixes` |
| Issues | `list_agent_issues`, `get_issue`, `search_issues`, `resolve_issue` ✎ |
| Policies | `list_policies`, `create_policy` ✎, `toggle_policy` ✎, `delete_policy` ✎ |
| Custom detectors | `list_custom_detectors`, `create_custom_detector` ✎, `activate_custom_detector` ✎, `pause_custom_detector` ✎, `delete_custom_detector` ✎ |
| Voice | `list_voice_calls`, `get_call_detail` |
| Onboarding | `get_instrumentation_guide` |

`search_signals` is also registered under the alias `list_all_signals`.

### `list_agents`

List all monitored agents with their run counts, signal counts, and failure type breakdown.

**No arguments.**

**Example output:**
```
AGENT                                RUNS  SIGS CRIT HIGH  LAST SEEN
───────────────────────────────────────────────────────────────────────────
python-example-agent                   52    48    0   47  12h ago
                                      FIRST_STEP_FAILURE×1, TOOL_LOOP×47
ts-example-agent                        4     3    0    3  21h ago
                                      TOOL_LOOP×3
langchain-example-agent               134    57    0   48  5d ago
                                      FIRST_STEP_FAILURE×1, TOOL_LOOP×48, STEP_COUNT_INFLATION×8
crewai-example-crew                     5     4    0    0  5d ago
                                      TOOL_AVOIDANCE×4
```

---

### `summarize_agent`

One-shot diagnosis of an agent. Combines health score, failure breakdown, recent signals with their fixes, and health component bars. Start here before diving deeper.

**Arguments:**

| Argument | Type | Description |
|---|---|---|
| `agent_id` | string | Agent ID (from `list_agents`) |

**Example — `langchain-example-agent`:**
```
═══ Agent summary: langchain-example-agent ═══

Health score:  🔴 48/100
Total runs:    134
Total signals: 57
Last seen:     5d ago

Failure breakdown:
  TOOL_LOOP                             48 signals  (36% of runs)
  STEP_COUNT_INFLATION                   8 signals  (6% of runs)
  FIRST_STEP_FAILURE                     1 signals  (1% of runs)

Most recent signals:
  🟠 TOOL_LOOP  conf=90%  5d ago  run=019e2314…
     The agent called `web_search` 6 times in steps 2–7 with identical
     arguments every time. It is not tracking which queries it has
     already tried.
     Impact: Looping agents burn tokens and cost money without producing
     value. A 5-step loop at typical gpt-4o pricing costs roughly
     $0.15–$0.30 — with nothing to show for it.
     Fix: Deduplicate `web_search` calls — identical arguments seen 6×

  🟠 TOOL_LOOP  conf=90%  5d ago  run=019e230c…
     [same pattern — web_search called 6× with identical args]

Health components:
  failure_rate         █████░░░░░░░░░░░░░░░  11/40
  loop_avoidance       █████░░░░░░░░░░░░░░░  7/25
  token_efficiency     ███████████████░░░░░  15/20
  latency              ████████████████████  15/15
```

---

### `get_agent_health`

Health score (0–100) and per-component breakdown for an agent.

**Arguments:**

| Argument | Type | Description |
|---|---|---|
| `agent_id` | string | Agent ID |

**Scoring components:**

| Component | Max points | Measures |
|---|---|---|
| `failure_rate` | 40 | % of runs that triggered any signal |
| `loop_avoidance` | 25 | % of runs without a tool loop |
| `token_efficiency` | 20 | Avg prompt tokens vs. per-agent baseline |
| `latency` | 15 | Avg LLM latency vs. per-agent baseline |

Requires ≥3 runs for a score. Token/latency components return neutral (half points) until ≥30 runs accumulate a baseline.

---

### `get_agent_patterns`

Analyze failure patterns: systemic vs. one-off classification, daily signal trend, failure rates by type, and input hashes that consistently trigger failures.

**Arguments:**

| Argument | Type | Description |
|---|---|---|
| `agent_id` | string | Agent ID |

**Systemic classification:** a failure marked `SYSTEMIC` has appeared in a high proportion of runs over an extended window. `⚠ Occasional` means isolated incidents.

**Input patterns:** when the same input hash reliably triggers a specific failure type, it appears in this section. Only patterns with ≥50% hit rate are shown.

**Example — `langchain-example-agent`:**
```
Failure patterns for: langchain-example-agent

Systemic patterns (recurring across many runs):
  🚨 SYSTEMIC  TOOL_LOOP  12/16 runs (75%)
            first seen 6d ago  last seen 5d ago

Daily signal counts (last 7 days):
  FAILURE TYPE              04-22  04-29  05-03  05-08  05-12  05-13
  ────────────────────────────────────────────────────────────────────
  TOOL_LOOP                     1      1      1      2      5      7

Failure rate by type (worst single-day rate):
  TOOL_LOOP     ████████████████████  100%  (5/5 runs on 2026-05-12)

Input patterns that reliably trigger failures (rate ≥ 50%):
  hash=e47617d3e1fdaa4f  TOOL_LOOP  40/41 runs (98%)
    → This input hash consistently causes this failure.
  hash=3d338680bc62299d  TOOL_LOOP  4/4 runs (100%)
    → This input hash consistently causes this failure.
  hash=3d338680bc62299d  STEP_COUNT_INFLATION  4/4 runs (100%)
    → This input hash consistently causes this failure.
```

The escalating daily trend (1 → 7) and the 98% input pattern hit rate together indicate this is a deterministic bug, not flaky behaviour — the same query always causes the loop.

---

### `get_agent_runs`

List recent runs for an agent with durations and signal status.

**Arguments:**

| Argument | Type | Default | Description |
|---|---|---|---|
| `agent_id` | string | required | Agent ID |
| `limit` | int | 20 | Max runs to return (max 100) |

**Example — `langchain-example-agent`:**
```
Recent runs for: langchain-example-agent

RUN ID       STARTED                   DUR STEPS SIGS  STATUS
──────────────────────────────────────────────────────────────────────
019e2314-6b7 5d ago                   4.1s     8  🔴 1
019e2314-53a 5d ago                   2.8s     4  ✅  0
019e2314-018 5d ago                   3.3s     4  ✅  0
019e230c-0c6 5d ago                   5.5s     8  🔴 1
019e230b-e1a 5d ago                   4.9s     4  ✅  0

5 of 134 runs shown.
```

The alternating 🔴 / ✅ pattern here is a tell: runs with 8 steps consistently fail, runs with 4 steps are clean. The loop is adding 4 extra steps every time it fires.

---

### `list_voice_calls`

List recent voice calls with call-level metrics: duration, how the call ended, silence percentage, voice signal count, and cost. A "call" is a voice agent's conversation (the runs that share one conversation id).

**Arguments:**

| Argument | Type | Default | Description |
|---|---|---|---|
| `agent_id` | string | "" | Filter to one voice agent (optional) |
| `completion_status` | string | "" | `natural`, `dropped`, or `escalated` (optional) |
| `cost_bucket` | string | "" | `low` (<$0.10), `medium` ($0.10–$1), or `high` (>$1) (optional) |
| `limit` | int | 20 | Max calls to return (max 100) |

**Example output:**
```
Voice calls

 CALL  AGENT              WHEN          DUR SILENCE  SIGS      COST  STATUS
────────────────────────────────────────────────────────────────────────────────────
  101  voice-support      5m ago        92s     12%     0 $  0.0423  ✅ natural
  102  voice-support      15m ago       45s     55%  🔴 2 $  0.5000  🔴 dropped
```

---

### `get_call_detail`

One voice call's full picture: call-level metrics, per-stage cost breakdown (STT / LLM / TTS / telephony), the voice failure signals detected, and links to the call audio when recorded.

**Arguments:**

| Argument | Type | Default | Description |
|---|---|---|---|
| `conversation_id` | int | required | Call id (from `list_voice_calls`) |

---

### `get_agent_signals`

Recent failure signals for a specific agent, with titles, explanations, and fix suggestions.

**Arguments:**

| Argument | Type | Default | Description |
|---|---|---|---|
| `agent_id` | string | required | Agent ID |
| `limit` | int | 20 | Max signals to return (max 100) |
| `severity` | string | — | Filter: `CRITICAL`, `HIGH`, `MEDIUM`, or `LOW` |

---

### `get_signal_detail`

Full detail for a specific signal: complete evidence dict, impact statement, and all suggested fixes with code snippets.

**Arguments:**

| Argument | Type | Description |
|---|---|---|
| `signal_id` | int | Integer signal ID (visible in `search_signals` output) |
| `agent_id` | string | Optional — omit to search all agents |

**Example — signal #518 (`langchain-example-agent`):**
```
🟠 Signal #518
Type:      TOOL_LOOP
Severity:  HIGH  confidence=90%
Agent:     langchain-example-agent  v1.0
Run:       019e2314-6b7…
Step:      7
Detected:  5d ago

What happened:
  The agent called `web_search` 6 times in steps 2–7 with identical
  arguments every time. It is not tracking which queries it has
  already tried.

Why it matters:
  Looping agents burn tokens and cost money without producing value.
  A 5-step loop at typical gpt-4o pricing costs roughly $0.15–$0.30
  — with nothing to show for it. Users waiting on a response will
  time out or give up.

Evidence:
  tool: web_search
  count: 6
  window: 6
  args_identical: True
  first_step: 2
  last_step: 7
  args: ['{"query": "LLM agent failure modes"}', '{"query": "LLM agent failure modes"}', ...]

Suggested fixes:
  1. Deduplicate `web_search` calls — identical arguments seen 6×
     ```python
     seen_queries = set()
     def web_search(query):
         if query in seen_queries:
             return "Already searched. Try rephrasing."
         seen_queries.add(query)
         return _do_search(query)
     ```
  2. Add to system prompt:
     "Do not repeat a search query you have already tried.
      If a search returned no useful results, reformulate
      the query before trying again."
```

---

### `search_signals`

Search signals across all agents with combined filters. Useful for cross-agent audits or time-bounded investigations.

**Arguments:**

| Argument | Type | Default | Description |
|---|---|---|---|
| `severity` | string | — | Filter: `CRITICAL`, `HIGH`, `MEDIUM`, or `LOW` |
| `failure_type` | string | — | Detector name e.g. `TOOL_LOOP`, `COST_SPIKE`, `CUSTOM_MY_DETECTOR` |
| `since_hours` | int | — | Only signals from the last N hours |
| `agent_id` | string | — | Restrict to one agent; searches all agents if omitted |
| `limit` | int | 30 | Max signals to return (max 200) |

Custom detector signals have `failure_type` values starting with `CUSTOM_` (e.g. `CUSTOM_CONSECUTIVE_IDENTICAL_TOOL_CALLS`). Only **active** custom detector signals appear here by default — shadow signals are excluded unless explicitly requested via the Customer API (`?include_shadow=true`).

**Example — all TOOL_LOOP signals for `langchain-example-agent`:**
```
Signals (3 shown, 48 matched):

🟠     5d ago  [HIGH    ]  TOOL_LOOP          agent=langchain-example-agent
   id=518  run=019e2314-6b7…  conf=90%
   Tool loop detected: `web_search` called 6× in steps 2–7

🟠     5d ago  [HIGH    ]  TOOL_LOOP          agent=langchain-example-agent
   id=496  run=019e230c-0c6…  conf=90%
   Tool loop detected: `web_search` called 6× in steps 2–7

🟠     5d ago  [HIGH    ]  TOOL_LOOP          agent=langchain-example-agent
   id=495  run=019e217d-bd2…  conf=90%
   Tool loop detected: `web_search` called 6× in steps 2–7
```

---

### `get_run_detail`

Full event timeline for a specific run.

**Arguments:**

| Argument | Type | Description |
|---|---|---|
| `run_id` | string | Run UUID |
| `agent_id` | string | Optional |

**Example — run `019e2314-6b7` (`langchain-example-agent`):**
```
Run: 019e2314-6b7…
Agent:    langchain-example-agent  v1.0
Started:  5d ago
Duration: 4.1s
Steps:    8
Exit:     run.completed

Signals (1):
  🟠 TOOL_LOOP  [HIGH]  conf=90%  step=7
     Tool loop detected: `web_search` called 6× in steps 2–7
     Fix: Deduplicate `web_search` calls — identical arguments seen 6×

Event timeline:
  [  0]  +0.0s  run.started
  [  1]  +0.0s  llm.called        model=gpt-4o-mini  512 tokens  →  820ms
  [  2]  +0.8s  tool.called       tool=web_search  ok=True  195ms
  [  3]  +1.0s  llm.called        model=gpt-4o-mini  612 tokens  →  780ms
  [  4]  +1.8s  tool.called       tool=web_search  ok=True  190ms
  [  5]  +2.0s  llm.called        model=gpt-4o-mini  710 tokens  →  810ms
  [  6]  +2.8s  tool.called       tool=web_search  ok=True  188ms
  [  7]  +3.0s  llm.called        model=gpt-4o-mini  805 tokens  →  800ms
  [  8]  +3.8s  run.completed
```

The prompt token growth across LLM calls (512 → 612 → 710 → 805) is a secondary signal: context is inflating with each redundant search result even though the queries are identical.

Note: `get_run_detail` is the tool for "give me the full trace of this run" — there is no separate `get_run` tool. If you're looking for one by that name, this is it.

---

### `get_issue`

Full context for a single issue — metadata, affected runs, root cause, and a suggested fix. The deep-dive tool for triaging one specific issue found via `search_issues` or `list_agent_issues`.

May trigger an LLM call to generate the root cause/fix (the same native root-cause analysis `trigger_explain` uses) and can take 5–15 seconds. If no LLM key is configured on the backend, `root_cause`/`suggested_fix` are omitted but the rest of the report still returns.

For the four `dunetrace_native` failure types — `TOOL_LOOP`, `RETRY_STORM`, `CASCADING_TOOL_FAILURE`, `STEP_COUNT_INFLATION` — the fix is a runtime policy rather than a diff, so the report adds a **SUGGESTED POLICY** block with the policy's name, agent, condition and action. The same body is returned machine-readably as `suggested_policy`, shaped exactly like `POST /v1/policies` expects, so it can be applied unchanged. (This path used to return a 500: the policy is a structured object and the field carrying it was typed as free text.)

`code_references` (the source file/line an issue maps to) is always empty for now — Dunetrace has no source-mapping capability yet.

**Arguments:**

| Argument | Type | Description |
|---|---|---|
| `issue_id` | int | The integer issue ID (from `search_issues` or `list_agent_issues`) |

**Example — issue `#7` (`TOOL_LOOP` on `support-bot`):**
```
Issue #7: TOOL_LOOP on support-bot
Status: open  (opened 5d ago, last seen 1h ago)
Affected runs: 12 total

AFFECTED RUNS (most recent):
  RUN ID           WHEN          STEP  CONF
  run-abc123       1h ago           5   90%
  run-def456       6h ago           3   85%

ROOT CAUSE:
  The agent loops on web_search without tracking prior queries.

SUGGESTED FIX:
  Deduplicate web_search calls by argument.

CODE REFERENCES:
  Not available yet — source mapping hasn't been configured for this agent.

To resolve: resolve_issue(issue_id=7, resolution_notes="...")
```

---

### `search_issues`

Search issues across ALL agents in your org — for triage across an entire fleet rather than one agent at a time (`list_agent_issues` is scoped to a single agent).

`query` is a plain substring match against `agent_id`/`failure_type`/`resolution_notes` — not full-text search or relevance ranking (issues have no free-text title/description field beyond `resolution_notes`, which is only populated once an issue has been manually resolved via `resolve_issue`).

**Arguments:**

| Argument | Type | Description |
|---|---|---|
| `query` | string | Substring to match. Empty matches everything. |
| `status` | string | `open` \| `resolved` \| `reopened`. Empty = all. |
| `agent_id` | string | Restrict to one agent. Empty = all agents. |
| `failure_type` | string | Restrict to one failure type, e.g. `TOOL_LOOP`. Empty = all. |
| `limit` | int | Max results (default 20). |

**Example:**
```
Issues matching filters (2 total, showing 2):

   ID  AGENT                 FAILURE TYPE                    LAST SEEN     RUNS  STATUS
───────────────────────────────────────────────────────────────────────────────────────
    7  support-bot           TOOL_LOOP                       1h ago          12  open
    8  billing-bot           COST_SPIKE                       2h ago           3  reopened
```

---

### `resolve_issue` ✎

Manually mark an issue resolved with notes on what fixed it — for when you've made a code/prompt change and want to close the loop, distinct from Dunetrace's automatic resolve-after-5-clean-runs detection.

If the failure recurs later, the issue reopens automatically regardless of whether it was auto- or manually-resolved — `resolution_notes` is kept as a historical record either way.

**Arguments:**

| Argument | Type | Description |
|---|---|---|
| `issue_id` | int | The integer issue ID to resolve |
| `resolution_notes` | string | What fixed it, e.g. "Added a per-tool call limit of 3." |

**Example:**
```
Issue #7 marked resolved.
Notes: Added a per-tool call limit of 3 in the agent's retry loop.
```

---

### `get_agent_token_stats`

Per-window token usage and waste breakdown for an agent: total tokens, wasted tokens (on runs with detected failures), and estimated API cost — for 1d / 7d / 30d windows. The 30-day view also breaks waste down by failure type so you can prioritise which failures to fix first.

**Arguments:**

| Argument | Type | Description |
|---|---|---|
| `agent_id` | string | Agent ID (from `list_agents`) |

**Example output:**
```
═══ Token stats: langchain-example-agent ═══

── Last 24 h ──
  Runs:               12  (4 with failures)
  Total tokens:     62.4k
  Wasted tokens:    18.1k  (29% of total)
  Total cost:       $0.0624
  Wasted cost:      $0.0181  (29% of total)

── Last 7 days ──
  ...

Waste by failure type (30 days):
  TOOL_LOOP                            150.0k tok     $0.15  (30 runs)
  COST_SPIKE                            75.0k tok     $0.08  (15 runs)
```

---

### `get_instrumentation_guide`

Quick-start code snippet for instrumenting an agent with Dunetrace.

**Arguments:**

| Argument | Type | Description |
|---|---|---|
| `framework` | string | `autogen`, `crewai`, `dify`, `google-adk`, `haystack`, `langchain`, `litellm`, `llamaindex`, `openai-agents`, `otel`, `pydantic-ai`, `python`, `smolagents`, `tools`, `typescript`, `vercel-ai`, `voice` |

Aliases: `adk`, `ag2`, `agent-development-kit`, `agents-sdk`, `ai-sdk`, `autogen-agentchat`, `crew`, `crew-ai`, `custom python`, `custom-python`, `google_adk`, `haystack-ai`, `haystack2`, `hs`, `javascript`, `js`, `langdock`, `langgraph`, `lc`, `lc-graph`, `lc_graph`, `litellm-proxy`, `llama-index`, `llama_index`, `next.js`, `nextjs`, `no-code`, `node`, `nodejs`, `open-telemetry`, `openai_agents`, `opentelemetry`, `otlp`, `py`, `pydantic_ai`, `pydanticai`, `rag`, `smol`, `smolagent`, `speech`, `stt`, `swarm`, `tool`, `tool-calls`, `tool_calls`, `tracking`, `ts`, `tts`, `vercel`, `voice-agent`, `voice-agents`, `voice_agent`, `zero-code`.

Each returns a short inline guide where one exists, followed by the full
Markdown guide. The guides are bundled into the wheel at build time, so a
`pip install dunetrace-mcp` gets the same content as a source checkout.

---

### `compare_runs`

Compare two runs side by side — duration, step count, token usage, signals, and exit reason. Useful for spotting a regression between a known-good run and a bad one, or for comparing runs either side of a deploy.

**Arguments:**

| Argument | Type | Description |
|---|---|---|
| `run_id_1` | string | First run UUID |
| `run_id_2` | string | Second run UUID |
| `agent_id` | string | Agent ID (optional; informational only) |

---

### `get_failure_pattern_detail`

Deep dive into one failure type for one agent: evidence aggregates, a 14-day trend with an ASCII bar chart, signals that co-occur with this failure, and the top example runs. Use it after `get_agent_patterns` tells you *which* failure dominates and you want to know *why*.

**Arguments:**

| Argument | Type | Description |
|---|---|---|
| `agent_id` | string | Agent ID (from `list_agents`) |
| `failure_type` | string | Detector type, e.g. `TOOL_LOOP`, `COST_SPIKE`, `CONTEXT_BLOAT` |

---

### `trigger_explain` ✎

Run root-cause analysis on a signal and return a fix suggestion. Calls `POST /v1/signals/{id}/explain`, which **spends an LLM call** on your configured provider — this is the one read-shaped tool that costs money.

Returns either a suggested Dunetrace policy (for `dunetrace_native` fixes) or a diff (for `customer_code` fixes). See [Root cause and fix classification](detectors.md) for what determines which.

**Arguments:**

| Argument | Type | Description |
|---|---|---|
| `signal_id` | int | The integer signal ID to analyze |
| `agent_id` | string | Agent ID (optional; not required for lookup) |

---

### `get_fix_status`

Check whether a fix applied for a signal actually reduced recurrence.

| Verdict | Meaning |
|---|---|
| `verified` | Signal has not recurred since the fix was applied |
| `likely_fixed` | Recurrence dropped significantly but not to zero |
| `still_occurring` | Signal is still firing at a similar rate |
| `insufficient_data` | Not enough post-fix runs to make a determination |

**Arguments:**

| Argument | Type | Description |
|---|---|---|
| `signal_id` | int | The integer signal ID to check |
| `agent_id` | string | Agent ID (optional; not required for lookup) |

---

### `list_agent_fixes`

List every fix applied for an agent's signals — which signal, the fix type, how it was applied (clipboard copy or GitHub PR), and whether it was verified effective.

**Arguments:**

| Argument | Type | Description |
|---|---|---|
| `agent_id` | string | Agent ID (from `list_agents`) |

**Example output:**
```
Fixes for: langchain-example-agent  (2 total)

 SIGNAL  TYPE                VIA         VERDICT               WHEN
───────────────────────────────────────────────────────────────────────────
    518  prompt_addition     clipboard   verified              3d ago
    502  code_change         github_pr   still_occurring       9d ago
```

---

### `list_policies`

List runtime policies configured for your agents. Policies act *during* a live run — they stop it, switch the model, inject a corrective prompt, or log — when a condition is met. See [policies.md](policies.md).

**Arguments:**

| Argument | Type | Description |
|---|---|---|
| `agent_id` | string | Filter to one agent. Empty = all agents. |

**Example output:**
```
Policies (2):

NAME                       AGENT            TRIGGER       OP    VALUE       ACTION              STATUS
────────────────────────────────────────────────────────────────────────────────────────────────────
cap-tool-calls             support-bot      tool_call_c   gt    5           stop                enabled
downgrade-on-cost          *                cost_usd      gt    0.5         switch_model        enabled
```

---

### `create_policy` ✎

Create a runtime policy. **This takes effect on live agent runs** as soon as the SDK next pulls policies at run start — a `stop` action will terminate real runs. Pass `mode="dry_run"` to preview it first: it records what it would have done and executes nothing.

**Arguments:**

| Argument | Type | Description |
|---|---|---|
| `name` | string | Human-readable policy name |
| `agent_id` | string | Agent to apply to (`*` for all agents) |
| `condition` | string | JSON: `{"trigger": ..., "operator": ..., "value": ...}` |
| `action` | string | JSON: `{"type": "stop"}`, `{"type": "switch_model", "params": {"model": ...}}`, `{"type": "inject_prompt", "params": {"prompt": ...}}`, or `{"type": "log"}` |
| `mode` | string | `enforcing` (default) or `dry_run`. See [Dry run](policies/dry-run.md); promote from the dashboard's Policies page |

Operators: `gt`, `gte`, `lt`, `lte`, `eq`. For the full condition and action reference — including the `match` block for gating on tool-argument values — see [policies.md](policies.md#condition-reference).

---

### `toggle_policy` ✎

Enable or disable an existing policy without deleting it.

**Arguments:**

| Argument | Type | Description |
|---|---|---|
| `policy_id` | string | The policy ID to toggle |
| `enabled` | bool | `true` to enable, `false` to disable |

---

### `delete_policy` ✎

Delete a runtime policy permanently. Prefer `toggle_policy` if you may want it back.

**Arguments:**

| Argument | Type | Description |
|---|---|---|
| `policy_id` | string | The policy ID to delete |

---

### `list_custom_detectors`

List custom detectors with status, fire rate, and run counts.

| Status | Meaning |
|---|---|
| `shadow` | Evaluating silently — results stored, no alerts fire |
| `active` | Firing live alerts when triggered |
| `paused` | Evaluation suspended |

**Arguments:**

| Argument | Type | Description |
|---|---|---|
| `agent_id` | string | Filter to one agent. Empty = all. |

**Example output:**
```
Custom detectors (2):

NAME                            STATUS     AGENT            FIRE RATE  TOTAL RUNS
────────────────────────────────────────────────────────────────────────────────
excessive-tool-calls            [shadow]   support-bot      3/120 (2%)  120
refund-over-10k                 [active]   billing-bot      1/40 (2%)   40
```

---

### `create_custom_detector` ✎

Create a custom detector from a plain-English description. The tool translates the description to a structured config via LLM (**spends an LLM call**), then creates the detector **in shadow mode** — it evaluates on every matching run but fires no alerts until you call `activate_custom_detector`.

If the description can't be expressed with the supported metrics and content fields, the tool returns the translator's reason instead of creating anything. See [detectors.md](detectors.md#custom-detectors) for what's expressible.

**Arguments:**

| Argument | Type | Description |
|---|---|---|
| `description` | string | Plain English, e.g. "Alert when total tool calls exceed 20 in a single run" |
| `agent_id` | string | Agent to apply to (`*` for all agents, the default) |

---

### `activate_custom_detector` ✎

Promote a shadow or paused detector to `active` so it fires live alerts. Check its shadow fire rate with `list_custom_detectors` first — that's what shadow mode is for.

**Arguments:**

| Argument | Type | Description |
|---|---|---|
| `detector_id` | string | The custom detector ID to activate |

---

### `pause_custom_detector` ✎

Pause a custom detector so it stops evaluating entirely, without deleting it or losing its history.

**Arguments:**

| Argument | Type | Description |
|---|---|---|
| `detector_id` | string | The custom detector ID to pause |

---

### `delete_custom_detector` ✎

Delete a custom detector permanently, **including all its historical evaluation results** (`custom_detector_results` cascades). Use `pause_custom_detector` if you only want to stop evaluation.

**Arguments:**

| Argument | Type | Description |
|---|---|---|
| `detector_id` | string | The custom detector ID to delete |

---

## Worked example: diagnosing `langchain-example-agent`

This is a real diagnostic session using actual data from the agent.

**Step 1 — triage**

```
You:   Is my LangChain agent healthy?

Claude: [calls list_agents]
        langchain-example-agent — 134 runs, 57 signals, health 48/100.
        Dominant failure: TOOL_LOOP (48 signals, 36% of runs).
        Let me dig in.

        [calls summarize_agent("langchain-example-agent")]
        Health is 🔴 48/100. TOOL_LOOP is the main issue — 48 signals
        across 36% of runs, confidence 90% on every one. The agent is
        calling web_search 6 times with identical arguments (steps 2–7)
        without tracking which queries it's already tried.
```

**Step 2 — check if it's systemic**

```
You:   Is it getting worse?

Claude: [calls get_agent_patterns("langchain-example-agent")]
        Yes — it's confirmed SYSTEMIC (75% of runs), and escalating:
        TOOL_LOOP signals went 1 → 1 → 1 → 2 → 5 → 7 over the last 7 days.
        Three specific input hashes trigger it at 98–100% rate — these are
        likely your standard test queries. It's a deterministic bug, not flaky.
```

**Step 3 — look at a specific failing run**

```
You:   Show me a failing run.

Claude: [calls get_agent_runs("langchain-example-agent", limit=5)]
        Most recent failing run: 019e2314-6b7 (4.1s, 8 steps, 1 signal).
        Clean runs have 4 steps. Failing runs always have 8 — the loop
        is adding exactly 4 extra steps every time.

        [calls get_run_detail("019e2314-6b7")]
        Event timeline confirms it: web_search is called at steps 2, 4, 6
        with identical args each time. Prompt tokens also growing 512 → 805
        as the redundant results accumulate in context.
```

**Step 4 — get the fix**

```
You:   What's the fix?

Claude: [calls get_signal_detail(518, "langchain-example-agent")]
        Two options:

        1. Code fix — add dedup in your tool wrapper:
           seen_queries = set()
           def web_search(query):
               if query in seen_queries:
                   return "Already searched. Try rephrasing."
               seen_queries.add(query)
               return _do_search(query)

        2. Prompt addition (faster to ship):
           "Do not repeat a search query you have already tried.
            If a search returned no useful results, reformulate
            the query before trying again."

        Option 2 is a diff you copy into your system prompt manually.
```

---

## Typical workflows

### Investigate a run from a Slack alert

The Slack alert includes a "View Run" button linking to the dashboard. You can also pass the run ID directly:

```
You:   Check run 019e2314-6b7

Claude: [calls get_run_detail("019e2314-6b7")]
        4.1s, 8 steps. TOOL_LOOP at step 7 — web_search called 6×
        with identical args. Context growing 512→805 tokens per call.
        Fix: add a dedup set or prompt instruction.
```

### Cross-agent audit

```
You:   Which agents had issues in the last 24 hours?

Claude: [calls list_agents]
        python-example-agent — 47 HIGH signals (TOOL_LOOP), last seen 12h ago.
        ts-example-agent — 3 HIGH signals (TOOL_LOOP), last seen 21h ago.
        Both are looping on web_search. Likely the same root cause — want me
        to compare?
```

### Before a deploy

```
You:   Is langchain-example-agent stable enough to deploy?

Claude: [calls get_agent_patterns("langchain-example-agent")]
        No — TOOL_LOOP is systemic (75% of runs) and escalating daily.
        Three input hashes trigger it at 98–100%. Ship the dedup fix first.
```

### How to instrument a new agent

```
You:   How do I add Dunetrace to my LangChain agent?

Claude: [calls get_instrumentation_guide("langchain")]
        pip install 'dunetrace[langchain]'

        from dunetrace import Dunetrace
        from dunetrace.integrations.langchain import DunetraceCallbackHandler

        dt = Dunetrace(endpoint="http://localhost:8001")
        callback = DunetraceCallbackHandler(dt, agent_id="my-agent",
                                            model="gpt-4o-mini",
                                            tools=["web_search"])
        agent.invoke(input, config={"callbacks": [callback]})
        dt.shutdown()
```

---

## Data Handling

All data served by the MCP tools comes from the Dunetrace Customer API:

- Tool arguments, LLM prompts and outputs → stored and returned as-is (shown as `args`, `output`, etc. in evidence)
- Token counts, latency, step counts → stored as plain numbers
- Run and signal metadata → stored as plain text

The `evidence` dict in signal responses contains the actual content the detector used, not a hash of it.

**Writes.** Nine tools mutate your deployment rather than just reading it — see
the ✎ markers in the tool index above. Two of them have effects outside
Dunetrace itself: `create_policy` and `toggle_policy` change how **live agent
runs** behave (a `stop` policy terminates real runs from the moment the SDK
next pulls policies), and `trigger_explain` / `create_custom_detector` each
spend an LLM call against your configured provider. Everything else is scoped
to Dunetrace's own records. The policy and custom-detector tools need an
`admin`-scoped `DUNETRACE_API_KEY` in prod mode; `resolve_issue` and
`trigger_explain` accept any key for the org.

---

## Troubleshooting

### `starlette` conflict with `fastapi`

```
ERROR: fastapi 0.115.x requires starlette<0.47.0, but you have starlette 1.0.0
```

The `mcp` package pulls in `starlette 1.0.0` (released 2025). FastAPI 0.115 and earlier capped starlette below that. FastAPI 0.136+ removed the upper bound and is fully compatible.

**Fix:**
```bash
pip install --upgrade fastapi
```

---

## Tests

```bash
cd packages/mcp-server
python -m pytest tests/ -v
```

105 tests, all offline — no running stack required. Tests cover every tool including edge cases: unknown IDs, empty results, `None` health scores, time-window filters, evidence truncation, code snippet truncation, all instrumentation guide aliases, and resource registration.

---

## Source

`packages/mcp-server/`

```
dunetrace_mcp/
  __init__.py
  client.py      # thin httpx wrapper around the Customer API
  server.py      # FastMCP server with 31 tools + 8 doc resources
tests/
  test_tools.py  # 105 unit tests (all offline)
pyproject.toml
```
