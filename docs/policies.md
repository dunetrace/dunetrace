# Policies

> **Remote policies that change agent behaviour require a verified signature.**
> A remote policy asking for `stop`, `require_approval`, `escalate_to_human`,
> `switch_model`, `inject_prompt`, `inject_recovery_prompt` or
> `stop_current_tts` is **downgraded to log-only** unless a policy secret is
> configured — set `DUNETRACE_POLICY_SECRET` in the agent's environment and
> `POLICY_SIGNING_SECRET` on the server. Without one there is no way to tell the
> policy came from your server, and these actions change what a production agent
> does. Policies you register in-process with `dt.add_policy()` are your own
> code and are never downgraded.
>
> Signing is a shared HMAC secret, so a server that is itself compromised holds
> the signing key. What this protects against is a party who cannot produce a
> correctly signed payload — a spoofed endpoint, a hijacked DNS record, a MITM.
> Closing the compromised-server case needs asymmetric signing, which needs a
> crypto library; the core SDK is deliberately zero-dependency.

Runtime guardrails evaluated mid-run after every `tool_called`, `llm_responded`, and `tool_responded` event. Policies fire at most once per run (except `log` policies, which fire every time).

Policy checks are synchronous and O(1) — running totals for `error_count` and `cost_usd` are maintained incrementally, and signal detector results are cached per step.

---

> **New to policies?** [Writing your first policy](policies/first-policy.md)
> walks the whole loop: write it, watch it in [dry run](policies/dry-run.md),
> read what it would have done, arm it.

## Where policies are enforced

Policies run inside the SDK, on events that pass through a run object.
An integration that only records events after the fact cannot enforce anything,
and a dry-run policy there reports no firings either. **Zero firings in dry run
is only evidence if your framework is covered below.**

| How the agent is instrumented | `stop` and other actions | `require_approval` |
|---|---|---|
| `@dt.tool`, or `run.tool_called()` before the tool | yes | yes |
| LangChain / LangGraph | yes | yes |
| CrewAI | yes | yes; the tool is skipped and the crew carries on |
| AutoGen | yes, on LLM calls; surfaces as AutoGen's `RuntimeError` | only tools wrapped in `@dt.tool` |
| OpenAI Agents SDK | only on `@dt.tool` functions | only tools wrapped in `@dt.tool` |
| smolagents step callback | only after the step has run | no, the tool has already run; wrap it in `@dt.tool` |
| Hermes | yes, by refusing tool calls | yes, within Hermes's hook timeout |
| Haystack | no | no |
| OpenTelemetry ingestion | no | no |
| TypeScript: `dt.tool()`, instrumented `fetch`, or `run.toolCalled()` before the tool | yes | yes, for `async` tools |
| TypeScript: Vercel AI SDK wrappers | yes, after the step it fires in | yes; the model sees a tool error and carries on |

**Hermes** can refuse a tool call but not end a turn. A `stop` refuses the call
it fires on and every later tool call in that turn; the model answers without
tools, and the run is recorded as errored. For `require_approval`, Hermes gives
a hook 30 seconds and then refuses the call, so raise
`plugins.hook_callback_timeout` in its config above the policy's `timeout_s`.

**TypeScript** has every trigger except `signal`: it has no in-process
detectors, so a `signal` policy is refused locally and skipped, with a warning,
when it comes from the dashboard. A `stop` that fires on an LLM response is
raised at the run's next LLM or tool call, or when `dt.run()` ends. See
[Policies and approvals](integrate-typescript-agent.md#policies-and-approvals).

[Implicit runs](integrations/auto-instrumentation.md#runs-that-open-themselves)
are record-only everywhere: open a real run around anything you want guarded.

> **Upgrade past `dunetrace` 0.6.1 before enforcing on LangChain or CrewAI.** Up
> to 0.6.1, a **denied** approval did not stop the tool in either one, and a
> `stop` policy did not stop a CrewAI run. On LangChain, `args.*` conditions
> also only matched as `args.input.*`; both forms work now.
>
> Up to 0.6.2, policies created in the dashboard reached only runs opened by
> `dt.run()`: the OpenAI Agents processor and a LangChain callback used on its
> own never fetched them. Hermes enforced nothing, and a `@dt.tool` under
> `function_tool` was recorded twice. The TypeScript SDK evaluated no policies up
> to 0.7.3.

---

## Structural signals only

The `trigger="signal"` condition (see [Condition reference](#condition-reference)
below) can only ever match a **structural** detector signal — never a
[semantic evaluation](semantic-evaluation.md) finding. This isn't a policy
choice; it's true by construction: `trigger="signal"`
runs the SDK's own in-process detector battery
(`dunetrace.detectors.run_detectors` over the per-agent list built from
`GET /v1/detector-config` — the 34 in-path detectors of the 38 in
[docs/detectors.md](detectors.md), with the server's `detectors.yml`
thresholds, packs and P75 baselines applied, or the `TIER1_DETECTORS` class
defaults until that first fetch succeeds) synchronously, inside your
agent's process, before the run has even finished. Thresholds are
server-authoritative: tune `detectors.yml` and both this pass and the
detector worker pick the change up (the SDK within 60s); `policy.evaluated`
events report `detector_config_stale` while the SDK is running on defaults.
See [Detection: Two Independent Paths](architecture.md#detection-two-independent-paths). Semantic evaluation runs
entirely after a run completes, in a separate `semantic_worker` service the
SDK never calls into — there is no code path by which an in-process policy
check could see a semantic finding, because none exist yet at the moment the
check runs.

Because such a policy could never fire, it is refused when it is created
rather than stored as a guardrail that prevents nothing. `POST`/`PUT
/v1/policies`, the MCP `create_policy` tool and `dt.add_policy()` all reject a
`signal` condition naming a type no in-path detector produces: a semantic
finding, one of the four server-only detectors (`PROMPT_INJECTION_SIGNAL`,
`HANDOFF_CONTEXT_LOSS`, `DELEGATION_LOOP`, `MEMORY_GROWTH_PATTERN`), or a
custom detector. Pack detector types are accepted. A remote policy already
stored with such a condition is skipped by the SDK with an ERROR log, and the
rest of the batch still installs. Each signal from `GET /v1/signals` carries
`policy_enforceable`, which the dashboard uses to offer a policy only where
one can act.

This also means policies (a **runtime prevention** mechanism) can never
"prevent" a semantic-evaluation finding — by the time semantic evaluation
sees a run, the run is already over. Runtime prevention and semantic
evaluation are complementary, not overlapping: policies stop a bad run
*while it's happening*; semantic evaluation judges quality *after the fact*
for things no in-process check can catch (hallucination, task completion,
cross-turn frustration).

---

## Local policies (no backend required)

```python
from dunetrace import Dunetrace, PolicyViolation

dt = Dunetrace(endpoint="http://localhost:8001")

# Stop the run if tool calls exceed 5
dt.add_policy(
    name="cap tool calls",
    condition={"trigger": "tool_call_count", "operator": "gt", "value": 5},
    action={"type": "stop"},
)

# Downgrade model when estimated cost exceeds $0.50
dt.add_policy(
    name="cost cap",
    condition={"trigger": "cost_usd", "operator": "gt", "value": 0.50},
    action={"type": "switch_model", "params": {"model": "gpt-4o-mini"}},
)

# Inject a corrective prompt when a loop is detected mid-run
dt.add_policy(
    name="loop fix",
    condition={"trigger": "signal", "operator": "contains", "value": "TOOL_LOOP"},
    action={"type": "inject_prompt", "params": {
        "prompt": "Stop repeating tool calls. Summarise what you know and answer directly."
    }},
)

# Log without stopping (fires every time the condition is true)
dt.add_policy(
    name="warn slow",
    condition={"trigger": "llm_latency_ms", "operator": "gt", "value": 10000},
    action={"type": "log"},
)
```

---

## Remote policies (dashboard-managed)

When an endpoint is set, the SDK fetches policies from the backend at run start and caches them for 60 seconds per agent. It sends its API key when it has one; a dev-mode backend (the local quickstart) serves the fetch without one, as it does ingest. Policies defined in the dashboard apply automatically — no code changes needed.

```python
dt = Dunetrace(api_key="dt_...", endpoint="https://ingest.example.com")
# Policies defined in the dashboard are pulled at run start.
```

Local policies (added via `add_policy`) take priority over remote ones at the same `priority` level and are never replaced by remote fetches.

**Wildcard policies follow the freshest fetch.** Every agent's fetch returns the
org's `agent_id="*"` policies alongside its own, and one process holds a bundle
per agent. A wildcard policy is taken only from the most recently loaded
bundle, so disabling or deleting it takes effect at the next fetch for any
agent, rather than lingering in an older bundle that has not been refreshed. A
bundle primed from the on-disk cache counts as loaded when the cache file was
written, not when it was read.

**Long-running agents:** the 60-second remote refresh window means a newly pushed policy may not reach an already-running agent until its next run. Signal-trigger policy checks (`trigger="signal"`) cache whether any such policy is active per engine generation — adding a new signal policy via `add_policy()` mid-run takes effect on the next policy-checked event.

### When the fetch fails

The fetch runs on a background thread at run start and never blocks or fails the run. It is **fail-open**: whatever bundle was last loaded for that agent stays in memory and keeps being enforced; if nothing was ever loaded, only local `add_policy()` policies apply. What changed is that a failure is no longer quiet:

- **Retry on a backoff, not the TTL.** Only a *successful* load starts the 60-second refresh window. A failed fetch is retried after 2s, then 4s, 8s, and every 15s after that (capped — well under the TTL), until one succeeds. A single failure therefore costs seconds of stale guardrails, not a minute. Concurrent runs starting together still make one request: an in-flight guard per agent replaces the old "mark as fetched before the request" stampede guard.
- **Log levels.** The first failure in a streak logs at `WARNING` on the `dunetrace` logger with the agent id, the endpoint host, the exception class and message, and the next retry delay. Later failures in the same streak log at `DEBUG` (one warning per outage, not one per retry). The fetch that ends a streak logs at `INFO`: `recovered after N failure(s)`.
- **Staleness on the wire.** When [evaluation reporting](policies/condition-expressions.md#debugging-why-did-my-policy-fire) is enabled, every `policy.evaluated` payload carries `policy_bundle_stale` (bool) and `policy_bundle_age_s` (float, or `null`). `policy_bundle_age_s` is the seconds since the last successful remote load for that agent; `policy_bundle_stale` is `true` when remote fetching is configured and either no load has ever succeeded for that agent or a refresh is overdue (`age_s` past 60s). A client with no endpoint (one built with only a custom `emitter=`) has nothing to be stale relative to and reports `false` / `null`. Only this opt-in payload changed; the default wire format is unchanged.

**Optional on-disk cache.** A process that starts while the policy server is unreachable has no bundle at all until a fetch succeeds. To close that gap, point `policy_cache_path` (or `DUNETRACE_POLICY_CACHE_PATH`) at a writable directory:

```python
dt = Dunetrace(
    api_key="dt_...",
    endpoint="https://ingest.example.com",
    policy_cache_path="/var/lib/my-agent/dunetrace-policies",
)
```

Every successful fetch writes the raw server response for that agent to `<path>/<agent_id>.json` (atomic rename, one file per agent). On the first fetch attempt for an agent that has no bundle in memory, the SDK primes the engine from that file **through the same loader as a live response** — signature verification applies when a policy secret is set, and an unsigned enforcing action is downgraded to log-only when it is not — so editing the cache file cannot inject a `stop` or `require_approval` the server never issued. A primed bundle is reported as stale (`policy_bundle_age_s: null`) and does not delay the network fetch; a cache that cannot be read or written is logged (`WARNING`, once for write failures) and otherwise ignored. Off by default: nothing is written anywhere unless you opt in.

---

## Condition reference

| Trigger | Type | What it measures |
|---|---|---|
| `tool_call_count` | int | Total tool calls in the run so far |
| `step_count` | int | Current step index |
| `cost_usd` | float | Accumulated LLM cost in USD, priced from the SDK's model table (`dunetrace/pricing.py`, the same one the dashboard's cost figures use). A model not in the table is priced at $1 / $4 per 1M input / output tokens |
| `error_count` | int | Failed tool calls (`success=False`) |
| `finish_reason` | str | Latest LLM `finish_reason` (e.g. `"length"`, `"stop"`, `"tool_calls"`) |
| `llm_latency_ms` | int | Latest LLM call latency in milliseconds |
| `signal` | list[str] | Failure types detected so far this run — runs the full detector suite lazily. Pair it with `contains` (e.g. `"TOOL_LOOP"`); `eq` compares against the whole list and never matches |
| `before_tool_call` | str | Name of the tool about to be called — only valid with the `require_approval` action (human-in-the-loop). See [Approvals](approvals.md) |
| `expression` | — | Sentinel for a **pure-expression** policy: the flat fields are a no-op and a [`match` block](#expression-conditions-argument--metadata-values) carries the whole condition |

Supported operators (flat condition): `gt` `gte` `lt` `lte` `eq` `neq` `contains`

Operators are spelled out — `>`, `>=`, `==` are the *custom detector* syntax and
are rejected here. An operator that cannot match its trigger's metric type is
also rejected at registration rather than silently never firing: `signal` is
list-valued, so it takes `contains` and nothing else. `eq` against it can never
match and `neq` matches on *every* evaluation (firing the policy on every run,
signals or not) — both are refused, by `dt.add_policy()`, by `POST`/`PUT
/v1/policies`, and by the SDK's remote-policy loader.

### Expression conditions (argument & metadata values)

Beyond the flat trigger, a policy's `condition` may carry an optional **`match`**
block that gates on the *values* inside a run — tool arguments (`args.*`), run
metadata (`run.*`), event fields (`event.*`), and (when available) `agent.*` /
`org.*`. It supports 14 operators, `AND`/`OR` composition, and nesting, and ANDs
with the flat trigger when both are present:

```yaml
condition:
  trigger: before_tool_call
  operator: eq
  value: refund_customer
  match:
    args.amount: {gt: 10000}      # require approval only above $10k
action:
  type: require_approval
```

This is fully additive — policies without a `match` block are unchanged. See the
complete reference (every operator, every field path, composition, coercion,
and debugging) in **[Condition expressions](policies/condition-expressions.md)**.

---

## Action reference

| Action type | Effect | Required params |
|---|---|---|
| `stop` | Raises `PolicyViolation`; run exits with `exit_reason="policy_violation"` | — |
| `switch_model` | Sets `run.model_override` (str) | `model` |
| `inject_prompt` | Appends to `run.prompt_additions` (list) | `prompt` |
| `log` | Emits `policy.triggered` event; no interruption; fires on every matching event | — |
| `require_approval` | Blocks the guarded tool call until a human approves, or raises `ApprovalDenied` on deny/timeout (human-in-the-loop). Pairs only with the `before_tool_call` trigger | — (optional `timeout_s`, default 300) |

### Enforced vs. advisory actions

Two actions actively alter control flow; the rest set an attribute your agent
must read and honor:

| Action | Enforced? | How it takes effect |
|---|---|---|
| `stop` | **Enforced** | Raises `PolicyViolation` inside the tool-call hook, *before* the tool runs — but only if your code lets the exception propagate (don't catch-and-continue). |
| `require_approval` | **Enforced** | Blocks the call until a decision (or timeout), then raises `ApprovalDenied` on deny/timeout. |
| `switch_model` | Advisory | Sets `run.model_override`. The SDK does **not** swap your LLM call — you must read the attribute and use it. |
| `inject_prompt` / `inject_recovery_prompt` | Advisory | Appends to `run.prompt_additions` / sets `run.recovery_prompt`. You must read and prepend/speak it. |
| `escalate_to_human` / `stop_current_tts` | Advisory | Set `run.escalate_to_human` / `run.stop_tts`. Your loop must act on them. |
| `slow_response_pace` | Advisory | Sets `run.response_pace` (default `"slow"`). Your loop must slow the turn (filler token, lower TTS rate). |

If you configure an advisory action but never read the corresponding attribute in
your agent code, the action is a silent no-op. See [switch_model](#switch_model) /
[inject_prompt](#inject_prompt) for the read pattern.

**Conflict footgun:** among policies that act, only the highest-priority match
fires per event (lower `priority` number wins). A high-priority advisory policy
(`switch_model`, `inject_prompt`, ...) on the same trigger will therefore
**suppress** a lower-priority `stop`/`require_approval` safety policy. Give
safety-critical `stop`/`require_approval` policies the highest priority (lowest
number), and avoid stacking other acting policies on the same trigger. `log`
policies are exempt: they never compete for the event (see
[Conflict resolution](#conflict-resolution)). That includes a remote policy
downgraded to log-only for want of a signature, which used to mask a local
`stop` at a lower priority.

### `stop`

`PolicyViolation` propagates up through agent code. `dt.run()` catches it, emits `run.errored` with `exit_reason="policy_violation"` and `policy_name`, then re-raises. Catch it to handle gracefully:

```python
from dunetrace import PolicyViolation

try:
    with dt.run("my-agent", user_input=query, tools=TOOLS) as run:
        for step in agent_loop():
            ...
except PolicyViolation as exc:
    print(f"Stopped by policy: {exc.policy_name}")
```

### `switch_model`

The SDK sets `run.model_override` but does not intercept your LLM calls. Read it between steps:

```python
with dt.run("my-agent", user_input=query) as run:
    for step in agent_loop():
        model = run.model_override or "gpt-4o"
        response = openai_client.chat.completions.create(model=model, ...)
```

### `inject_prompt`

The SDK appends to `run.prompt_additions`. Read with `run.pop_prompt_addition()` and prepend to your next LLM messages:

```python
with dt.run("my-agent", user_input=query) as run:
    messages = [{"role": "system", "content": system_prompt}]
    for step in agent_loop():
        addition = run.pop_prompt_addition()
        if addition:
            messages.insert(0, {"role": "system", "content": addition})
        response = openai_client.chat.completions.create(model="gpt-4o", messages=messages, ...)
```

**Security:** `inject_prompt` policy content is validated against known prompt injection patterns at write time. Content matching patterns such as "ignore previous instructions," role-switching commands, or jailbreak phrases is rejected with HTTP 422. The same detector runs on both creation and updates (including action-only updates). See [Trust boundary](#trust-boundary) below.

### `require_approval`

Blocks a specific tool call until a human approves it. Unlike every other action, this one is evaluated **per tool call** (not fire-once) and **blocks** the run until a decision arrives or the timeout passes (fail-closed: a timeout denies). It's the only action driven by the `before_tool_call` trigger, whose value is the tool name:

```python
dt.add_policy(
    name="approve-wires",
    condition={"trigger": "before_tool_call", "operator": "eq", "value": "wire_money"},
    action={"type": "require_approval", "params": {"timeout_s": 300}},
)
```

Now any call to the `wire_money` tool (via `@dt.tool` or `run.tool_called("wire_money", ...)`) blocks until a human approves it in Slack or the dashboard. A deny or timeout raises `ApprovalDenied` **before the tool runs**. Full walkthrough — delivery channels, the decision flow, sync vs async — in **[Approvals](approvals.md)**.

---

## Conflict resolution

When multiple policies match simultaneously, every matching `log` policy fires, and of the policies that act (every other action type) only the highest-priority one fires (lower `priority` number = higher priority). The other acting policies are skipped for that event. If the same policy matches on the next event it will fire then, unless it has already been added to `_triggered_policies`.

- `log` policies are recorded first, then the acting policy runs. An audit log on the same trigger as a `stop` therefore records the event the stop fired on.
- A `stop` policy raises immediately — lower-priority acting policies in the same event never execute.
- Multiple `inject_prompt` policies that fire on different events accumulate additively in `run.prompt_additions`.
- Multiple `switch_model` policies: whichever fires last wins — the override is overwritten silently.

---

## `add_policy` parameters

| Parameter | Default | Description |
|---|---|---|
| `name` | required | Human-readable label shown in `policy.triggered` events |
| `condition` | required | `{trigger, operator, value}` dict; may also carry an optional [`match` expression block](policies/condition-expressions.md) |
| `action` | required | `{type, params?}` dict. An unknown `type` raises `PolicyConfigError` with the closest valid name, instead of loading a policy that matches and does nothing |
| `agent_id` | `"*"` | `"*"` applies to all agents; pass a specific agent_id to scope |
| `priority` | `100` | Lower numbers fire first |
| `enabled` | `True` | Set to `False` to disable without removing |

---

## Trust boundary

**Who can define policies:** every policy write — `POST`, `PUT`, `DELETE`, `PATCH …/toggle` — requires an API key with the **`admin`** scope. Reads (`GET`) accept any key for the org, including an agent's ingest-only key, which is what the SDK uses to pull its bundle — so the process a `stop` policy governs cannot rewrite or disable it. Admin keys are minted through `POST /v1/keys` by an existing admin key; the first one comes from the ingest bootstrap in [Operations › Deploying](operations.md#minting-the-first-api-key). In `AUTH_MODE=dev` (the local quickstart) auth is skipped and every request is admin — the quickstart binds port 8002 to `127.0.0.1` for exactly that reason; do not widen it in dev mode. `dt.add_policy()` in-process requires no auth; trust is whoever controls the code.

**Validation at write time:**
1. Trigger, operator, and action type are checked against fixed allowlists — unknown values are rejected with 422. The trigger and operator allowlists are imported from `dunetrace.policies` (`VALID_TRIGGERS` / `VALID_OPERATORS`), not restated in the API, so a value this service accepts is always one the in-process engine can evaluate.
2. Operator/trigger compatibility is checked against the metric's type — a combination that can never match (or that always matches) is rejected with 422 rather than stored as a policy that reads as enabled and prevents nothing. See the note under [Condition reference](#condition-reference).
3. `inject_prompt` prompt content is scanned against the prompt injection pattern detector. Matching content is rejected before it reaches the database.
4. Every policy is signed with HMAC-SHA256 at write time. The signature is stored alongside the policy. The signature covers the whole `condition` — including any [`match` expression block](policies/condition-expressions.md#signing) — so a tampered condition fails verification. The canonical form is versioned so new fields can be authenticated without invalidating signatures already issued: v1 is the original seven fields (byte-identical to pre-feature policies), v2 adds an authenticated prefix and is used by a policy with a `match` block, and v3 adds the policy's `mode`. A policy signs at the lowest version that can carry it, so an enforcing policy with no `match` block still signs at v1. `mode` is covered because it decides whether the policy enforces at all — see [Signing](policies/condition-expressions.md#signing).

**Signature verification:** Configure `POLICY_SIGNING_SECRET` (same value on server and SDK client) to enable end-to-end verification:

```python
dt = Dunetrace(
    api_key="dt_...",
    endpoint="https://ingest.example.com",
    policy_secret="your-shared-secret",
)
```

The SDK verifies each policy's signature before loading it. Policies with a non-matching signature are skipped and logged as warnings — a tampered or replayed policy never reaches the agent.

### Degraded policies (not enforcing)

An unsigned remote policy that asks for an enforcing action is **downgraded to
log-only**. That is correct: config whose origin cannot be verified must not
act on production traffic. What used to be wrong is that it was invisible. The
downgrade rewrote the action in place, so from the dashboard a policy forced to
log-only looked exactly like one someone chose to make log-only, and the only
evidence was a single log line on a background thread.

A downgraded policy is now labelled in three places:

- **The policy list** shows a **DEGRADED** badge, with the reason on hover.
- **`GET /v1/policies`** returns `enforcement` on every policy
  (`enforcing`, `log_only`, `degraded` or `disabled`) plus an
  `enforcement_reason` naming the fix. This is server-knowable: a policy the
  server never signed is downgraded by every SDK that loads it.
- **The agent logs one summary** when the degraded set changes, naming each
  policy and the action it asked for. It logs on change, not on every
  60-second refresh, so a steady state stays quiet.

```
2 of 3 policies are running DEGRADED (downgraded to log-only because their
origin cannot be verified): 'stop-runaway' (wanted stop), 'downgrade-model'
(wanted switch_model). These evaluate and record but enforce nothing. Set
DUNETRACE_POLICY_SECRET on this agent and POLICY_SIGNING_SECRET on the server
to restore enforcement.
```

**To resolve it:**

1. Set `POLICY_SIGNING_SECRET` on the server and `DUNETRACE_POLICY_SECRET` on
   the agent, to the same value.
2. Re-save each affected policy so the server signs it. A policy created before
   the secret existed has an empty signature and stays degraded until it is
   re-saved.
3. Confirm: the badge clears, `enforcement` reads `enforcing`, and the agent
   logs `Policy enforcement restored: no policies are running degraded.`

Policies registered in-process with `dt.add_policy()` are never downgraded.
They are the customer's own code, and there is nothing to verify.

**Not the same as dry run.** A degraded policy wanted to enforce and cannot. A
[dry-run](policies/dry-run.md) policy was asked not to. Both record and neither
acts, which is exactly why they are labelled differently.

**Audit log:** Every create, update, delete, and toggle is written to `policy_audit_log` with the customer ID, timestamp, and full before/after diff. Query it directly in Postgres for forensic review.

---

## Dashboard

Policies can be created, edited, toggled, and deleted from the **Policies** page in the dashboard at `http://localhost:3000`. Changes are fetched by the SDK within the 60-second TTL window.

REST API — the writes need the `admin` scope, `GET` any key in the org:

| Endpoint | Description |
|---|---|
| `GET /v1/policies` | List all policies |
| `POST /v1/policies` | Create a policy |
| `GET /v1/policies/{id}` | Get a single policy |
| `GET /v1/policies/{id}/evaluations` | Recent evaluation results — why the policy did/didn't fire (see [Condition expressions › Debugging](policies/condition-expressions.md#debugging-why-did-my-policy-fire)) |
| `PUT /v1/policies/{id}` | Update fields; `{"mode": "enforcing"}` promotes a dry-run policy |
| `DELETE /v1/policies/{id}` | Delete a policy |
| `PATCH /v1/policies/{id}/toggle` | Enable / disable |
| `GET /v1/policies/{id}/dry-run-summary` | What a [dry-run](policies/dry-run.md) policy would have done: fire rate, runs, matched branches |

The ingest endpoint also exposes `GET /v1/policies?agent_id=...` (used by the SDK for remote fetch), authenticated by `Authorization: Bearer <key>`; a dev-mode backend serves it without a key.
