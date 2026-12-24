"""
Policy engine: runtime guardrails evaluated during agent runs.

Define rules (condition → action) that fire mid-run before a failure
propagates. Three ways to load policies:

  1. Local config — always works, no network:
       dt.add_policy(
           name="stop at 5 tools",
           condition={"trigger": "tool_call_count", "operator": "gt", "value": 5},
           action={"type": "stop"},
       )

  2. Remote fetch — auto-pulled from the ingest endpoint at run start:
       dt = Dunetrace(endpoint="https://ingest.example.com", api_key="dt_live_...")
       # Policies defined in the dashboard apply automatically.

Supported triggers:
  before_tool_call — the name of the tool about to be called (str). Only
                     meaningful with a require_approval action — see below.
  tool_call_count  — total tool calls so far (int)
  step_count       — current step index (int)
  cost_usd         — accumulated LLM cost in USD (float)
  error_count      — failed tool calls (int)
  finish_reason    — latest LLM finish_reason string
  llm_latency_ms   — latest LLM call latency in ms (int)
  signal           — detector signal name e.g. "TOOL_LOOP"

Supported operators: gt  gte  lt  lte  eq  neq  contains

Supported actions:
  stop          — raises PolicyViolation; run exits with exit_reason="policy_violation"
  switch_model  — sets run.model_override (str); agent code reads it between steps
  inject_prompt — appends to run.prompt_additions (list); agent code prepends to messages
  log           — emits policy.triggered event, no interruption

Voice-agent actions (Phase 1.3) — same "Dunetrace sets intent, the agent's own
loop enforces it between turns" contract as switch_model. Intended for voice
agents; a text agent that never reads the attribute simply ignores it.
  stop_current_tts       — sets run.stop_tts (bool); agent halts in-progress TTS
  escalate_to_human      — sets run.escalate_to_human (bool) + run.escalation_reason
                           (str|None from params.reason); agent transfers the call
  inject_recovery_prompt — sets run.recovery_prompt (str, last-wins) from
                           params.prompt; agent speaks/prepends it next turn
  slow_response_pace     — sets run.response_pace (str, last-wins) from params.pace
                           (default "slow"); agent slows its turn (filler token
                           while thinking, lower TTS rate) until it reads "normal"

Human-in-the-loop action (Capability 2) — pairs with the before_tool_call
trigger:
  require_approval — blocks the guarded tool call until a human approves
                     (via Slack/dashboard/API) or it times out. Raises
                     ApprovalDenied on a deny or timeout (fail-closed). Unlike
                     the other actions this one is evaluated per tool call
                     (not fire-once): every invocation of a guarded tool is
                     approved independently. params.timeout_s sets the wait
                     (default 300). A require_approval policy's condition
                     matches on the tool name, e.g.
                     {"trigger": "before_tool_call", "operator": "eq",
                      "value": "wire_money"}.
"""

from __future__ import annotations

import hashlib
import hmac
import json as _json
import logging
import threading
import time
from dataclasses import dataclass, field
from typing import (
    Any,
    Dict,
    FrozenSet,
    List,
    Literal,
    Optional,
    Required,
    Set,
    Tuple,
    TypedDict,
    cast,
)

from dunetrace.pricing import estimate_cost
from dunetrace.remote_fetch import RemoteFetchState

# Expression-based conditions (condition.match). Parser + immutable tree; the
# evaluator lands in Phase 2. Re-exported here so callers keep importing from
# the stable `dunetrace.policies` namespace.
from dunetrace.policies.expressions import (  # noqa: E402,F401
    And,
    Comparison,
    ConditionExpression,
    EXPRESSION_OPERATORS,
    ExpressionError,
    FIELD_PREFIXES,
    MAX_DEPTH,
    Or,
    _closest,
    parse_condition,
    parse_match_block,
)
from dunetrace.policies.evaluator import (  # noqa: E402,F401
    ComparisonTrace,
    EvaluationContext,
    MISSING,
    evaluate,
)
from dunetrace.policies.observability import (  # noqa: E402,F401
    EVAL_LOGGER_NAME,
    EvaluationRateLimiter,
    PolicyEvaluationRecord,
    build_reason,
    eval_logger,
)


class PolicyCondition(TypedDict, total=False):
    trigger: Required[
        str
    ]  # tool_call_count | step_count | cost_usd | error_count | finish_reason | llm_latency_ms | signal
    operator: str  # gt | gte | lt | lte | eq | neq | contains  (default: gt)
    value: Any  # threshold value


class PolicyAction(TypedDict, total=False):
    type: Required[
        Literal[
            "stop",
            "switch_model",
            "inject_prompt",
            "log",
            # Voice-agent actions (Phase 1.3)
            "stop_current_tts",
            "escalate_to_human",
            "inject_recovery_prompt",
            "slow_response_pace",
            # Human-in-the-loop (Capability 2)
            "require_approval",
        ]
    ]
    params: Dict[str, Any]  # e.g. {"model": "gpt-4o-mini"} for switch_model


logger = logging.getLogger("dunetrace.policies")

# Actions a REMOTE policy may only take when its signature verified.
#
# These are the ones that change what a customer's production agent does rather
# than what Dunetrace records: halting a live run, blocking a tool call on a
# human, handing the conversation to a person, rewriting the prompt. The stated
# threat for policy signing is "a compromised or spoofed server halts a live
# agent", and with no configured secret there is nothing to verify against — so
# an unverifiable remote policy is downgraded to log-only rather than obeyed.
#
# Deliberately remote-only. A policy the customer registered in their own
# process via dt.add_policy() is their own code and needs no signature.
#
# NOTE ON THE RESIDUAL RISK: signing is a shared HMAC secret, so a server that
# is itself compromised holds the signing key and can still mint a valid stop
# policy. Closing that needs asymmetric signing (server signs with a private
# key, SDK verifies with a public one), which needs a crypto library — and the
# core SDK is deliberately zero-dependency. What this constant buys is that a
# party who cannot answer with a *correctly signed* payload — a spoofed
# endpoint, a hijacked DNS entry, a MITM — cannot stop anyone's agent.
ENFORCING_ACTIONS = frozenset(
    {
        "stop",
        "require_approval",
        "escalate_to_human",
        "stop_current_tts",
        "switch_model",
        "inject_prompt",
        "inject_recovery_prompt",
    }
)


def compute_run_cost(llm_calls: list) -> float:
    """Sum USD cost across all LLM calls tracked in a RunState. Priced from
    dunetrace.pricing, the same table every server-side cost rollup uses, so
    a cost_usd threshold means the number the dashboard shows."""
    total = 0.0
    for lc in llm_calls:
        total += estimate_cost(
            getattr(lc, "model", "") or "",
            int(getattr(lc, "prompt_tokens", None) or 0),
            int(getattr(lc, "completion_tokens", None) or 0),
        )
    return total


def build_metrics(
    state: Any,
    step: int,
    *,
    error_count: Optional[int] = None,
    cost_usd: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Compute all policy-evaluable metrics from the current RunState.

    Returns a dict keyed by trigger name. Values are None when the metric
    is not yet available (e.g. no LLM calls have happened yet).

    Pass pre-computed ``error_count`` and ``cost_usd`` to skip the O(n) scans
    when the caller maintains running totals.
    """
    llm_calls = getattr(state, "llm_calls", []) or []
    tool_calls = getattr(state, "tool_calls", []) or []

    last_llm = llm_calls[-1] if llm_calls else None

    return {
        "tool_call_count": len(tool_calls),
        "step_count": step,
        "cost_usd": cost_usd if cost_usd is not None else compute_run_cost(llm_calls),
        "error_count": (
            error_count
            if error_count is not None
            else sum(1 for tc in tool_calls if getattr(tc, "success", None) is False)
        ),
        "finish_reason": getattr(last_llm, "finish_reason", None),
        "llm_latency_ms": getattr(last_llm, "latency_ms", None),
        # "signal" is filled in by the engine when a detector-based policy exists
    }


# ── Condition evaluation ──────────────────────────────────────────────────────

_OPERATORS: Dict[str, Any] = {
    "gt": lambda a, b: a > b,
    "gte": lambda a, b: a >= b,
    "lt": lambda a, b: a < b,
    "lte": lambda a, b: a <= b,
    "eq": lambda a, b: a == b,
    "neq": lambda a, b: a != b,
    "contains": lambda a, b: b in (a if isinstance(a, (list, tuple, set)) else [a]),
}


# ── Registration-time condition validation ────────────────────────────────────
#
# Every "never fires" condition below used to register cleanly and then evaluate
# to False on every step, forever: `_legacy_matches` turns an unknown trigger
# (metrics.get -> None), an unknown operator (_OPERATORS.get -> None), and a
# TypeError from comparing mismatched types into the same silent False. A policy
# built that way looks correct in the dashboard, reports as enabled, and prevents
# nothing. These checks move that failure to registration time, where a human is
# looking. Same principle as the require_approval/before_tool_call pairing check
# in the API's routers/policies.py: dead config is rejected, not tolerated.

#: Triggers `build_metrics()` (plus the two special cases) can actually produce.
#: The API imports this rather than keeping its own copy — a trigger accepted by
#: one and unknown to the other is a policy that stores fine and never fires.
VALID_TRIGGERS: FrozenSet[str] = frozenset(
    {
        "tool_call_count",
        "step_count",
        "cost_usd",
        "error_count",
        "finish_reason",
        "llm_latency_ms",
        "signal",
        # Not in build_metrics: supplied per-call by find_approval_policy().
        "before_tool_call",
        # Sentinel for a pure-expression policy; the flat fields are a no-op.
        "expression",
    }
)

#: The mode a policy has unless it says otherwise. Enforcing, deliberately: a
#: guardrail that does nothing by default is the failure this work removes.
DEFAULT_MODE = "enforcing"
DRY_RUN_MODE = "dry_run"
VALID_MODES: FrozenSet[str] = frozenset({DEFAULT_MODE, DRY_RUN_MODE})

#: Every action type RunContext knows how to execute. The Customer API imports
#: this rather than restating it (routers/policies.py), same as VALID_TRIGGERS.
#: An action outside it used to register cleanly from dt.add_policy() and then,
#: because nothing executed it and nothing marked it fired, win every
#: evaluation tick for the rest of the run, masking every enforcing policy
#: below it. "log" is the default when a policy names no type.
VALID_ACTIONS: FrozenSet[str] = frozenset(
    {
        "log",
        "stop",
        "switch_model",
        "inject_prompt",
        # Voice-agent actions
        "stop_current_tts",
        "escalate_to_human",
        "inject_recovery_prompt",
        "slow_response_pace",
        # Human-in-the-loop
        "require_approval",
    }
)

#: The one action that re-fires on every tick its condition holds and never
#: competes for the tick: it changes nothing, so it cannot conflict with an
#: enforcing policy. See PolicyEngine.decide().
LOG_ACTION: str = "log"


#: Derived from the operator table itself, so the two can never disagree.
VALID_OPERATORS: FrozenSet[str] = frozenset(_OPERATORS)

#: Triggers whose metric is a list rather than a scalar. `contains` is the only
#: operator that means anything against one — see _reject_list_trigger_operator.
LIST_VALUED_TRIGGERS: FrozenSet[str] = frozenset({"signal"})

#: What `_legacy_matches` uses when a condition omits `operator`. Validated as if
#: it had been written out, so {"trigger": "signal", "value": "TOOL_LOOP"} is
#: rejected too — it is a `gt` against a list, i.e. just as dead.
DEFAULT_OPERATOR = "gt"

#: Symbolic spellings, which policies do not accept. Custom detectors DO use
#: these (`_VALID_OPERATORS` in api_svc/routers/custom_detectors.py is
#: {">=", "<=", ">", "<", "==", "!="}), so a user moving between the two
#: features reaches for them naturally. difflib will not connect ">" to "gt".
_OPERATOR_SYMBOL_HINTS: Dict[str, str] = {
    ">": "gt",
    ">=": "gte",
    "<": "lt",
    "<=": "lte",
    "==": "eq",
    "!=": "neq",
    "=": "eq",
    "<>": "neq",
}


class PolicyConfigError(ValueError):
    """Raised at policy registration for a condition that can never fire (or
    that fires unconditionally). The message names the fix, not just the fault.

    A ValueError like ExpressionError, its sibling for malformed `match` blocks.
    PolicyEngine.load() catches both and refuses to install the policy rather
    than letting a remote push seed a dead guardrail.
    """


def _reject_list_trigger_operator(trigger: str, operator: str, value: Any, where: str) -> None:
    """Guard the one trigger whose metric is a list (`signal`).

    Scoped deliberately to a **string** `value`, which is the documented and
    universally-used form: every doc, example and dashboard hint writes a
    failure-type name as a bare string. A list value is left permissive because
    it is genuinely live — `["TOOL_LOOP"] == ["TOOL_LOOP"]` is True — just
    order-sensitive and fragile. Rejecting that too would be guessing at intent;
    rejecting a string is stating a fact.
    """
    if trigger not in LIST_VALUED_TRIGGERS or operator == "contains":
        return
    if not isinstance(value, str):
        return
    if operator == "neq":
        # Not a no-op — the dangerous direction. [] != "TOOL_LOOP" is True, so
        # this matches at the FIRST policy check of every run, signals or not.
        problem = (
            f"operator {operator!r} matches on every evaluation, so this policy "
            f"fires on every run — including runs where no signal was detected "
            f"at all"
        )
    elif operator == "eq":
        problem = f"operator {operator!r} compares that list to a string and can never match"
    else:
        problem = (
            f"operator {operator!r} compares a list to a string, which raises "
            f"TypeError and evaluates as no match — it can never fire"
        )
    raise PolicyConfigError(
        f"Policy{where}: trigger {trigger!r} produces a list of failure types; "
        f"{problem}. Use 'contains' with the failure type name, e.g. "
        f'{{"trigger": "{trigger}", "operator": "contains", "value": "{value}"}}.'
    )


def in_path_signal_types() -> FrozenSet[str]:
    """Every failure type a `signal` policy can ever see.

    A signal policy is evaluated in the agent process as the run executes, so
    its `signal` list comes only from the in-path detectors: TIER1_DETECTORS
    plus the detectors of any pack (detector_config.py builds exactly that
    list). Semantic evaluators, the server-only structural detectors and
    custom detectors all run on the server after the run, so a policy naming
    one of their types stores fine and never fires. Not cached: packs register
    at import time and this runs only when a policy is created.
    """
    from dunetrace.detectors import TIER1_DETECTORS
    from dunetrace.packs import PACK_REGISTRY

    names = {d.name for d in TIER1_DETECTORS}
    for pack in PACK_REGISTRY.values():
        names.update(d.name for d in pack.detectors)
    return frozenset(names)


def _reject_signal_never_produced(trigger: str, value: Any, where: str) -> None:
    """Refuse a signal policy naming a type no in-path detector produces.

    The dashboard's Incidents page offered "+ Create policy" for every incident,
    semantic findings included, and then showed the incident as covered by a
    policy that could never fire.
    """
    if trigger not in LIST_VALUED_TRIGGERS:
        return
    if isinstance(value, str):
        names = [value]
    elif isinstance(value, (list, tuple)) and all(isinstance(v, str) for v in value):
        names = list(value)
    else:
        return
    known = in_path_signal_types()
    unknown = [n for n in names if n not in known]
    if not unknown:
        return
    import difflib

    # Not _closest(): it lowercases for the lower-case trigger names, which
    # would never match an upper-case failure type.
    close = difflib.get_close_matches(unknown[0].upper(), sorted(known), n=1, cutoff=0.6)
    hint = f" Did you mean {close[0]!r}?" if close else ""
    raise PolicyConfigError(
        f"Policy{where}: no detector in the agent process produces "
        f"{', '.join(repr(n) for n in unknown)}, so this signal policy can never "
        f"fire. Signal policies run in the SDK while the run executes; semantic "
        f"evaluations, server-only detectors and custom detectors run on the "
        f"server after it ends.{hint}"
    )


#: Expression prefixes that parse and validate but have no runtime source. The
#: sole EvaluationContext construction (run_context.py::_build_eval_context)
#: passes args/run/event only, so these two always resolve absent and any
#: comparison against them is False forever. They were added ahead of a
#: server-side metadata channel that does not exist yet; until it does, a policy
#: referencing them registers, reports enabled, and prevents nothing.
UNAVAILABLE_PREFIXES: FrozenSet[str] = frozenset({"agent", "org"})

#: The only trigger whose evaluation supplies ``args``. find_approval_policy()
#: builds a context carrying the call's raw arguments; the step-level path
#: (run_context.py:1311) passes none, so ``args.*`` is absent everywhere else.
ARGS_TRIGGER: str = "before_tool_call"

#: ``before_tool_call`` and ``require_approval`` are each other's only partner.
#: find_approval_policy() filters on BOTH, and ``before_tool_call`` is not in
#: build_metrics(), so either half alone can never fire. The Customer API
#: already enforced this pairing (routers/policies.py); the SDK did not, so the
#: same policy was rejected from the dashboard and accepted from code.
APPROVAL_ACTION: str = "require_approval"


def validate_policy_semantics(
    condition: Any,
    action: Any,
    match_expr: "Optional[ConditionExpression]",
    *,
    policy_name: str = "",
    downgraded_from: Optional[str] = None,
) -> None:
    """Raise PolicyConfigError for a policy that parses but can never enforce.

    ``validate_condition`` catches an unfireable *flat* condition. This catches
    the three ways a fully valid condition still never fires, each of which
    needs more than the flat fields to see: the expression's field prefixes, the
    prefix-to-trigger relationship, and the trigger-to-action pairing.

    Same contract as the rest of registration-time validation: a policy that
    cannot fire is refused here, where a human is reading the error, rather than
    installed and silently inert. The user's trust is in the absence of an
    event, so an inert policy is the worst thing this engine can produce.
    """
    where = f" {policy_name!r}" if policy_name else ""
    trigger = (condition or {}).get("trigger") if isinstance(condition, dict) else None
    action_type = (action or {}).get("type", "log") if isinstance(action, dict) else "log"

    if match_expr is not None:
        prefixes = {path.split(".", 1)[0] for path in match_expr.field_paths()}

        unavailable = sorted(prefixes & UNAVAILABLE_PREFIXES)
        if unavailable:
            named = ", ".join(f"{p}.*" for p in unavailable)
            raise PolicyConfigError(
                f"Policy{where}: condition references {named}, which is not available "
                f"at runtime. Nothing populates {'it' if len(unavailable) == 1 else 'them'}, "
                f"so every comparison evaluates as absent and this policy can never fire. "
                f"Available prefixes: args.* (with the {ARGS_TRIGGER!r} trigger), run.*, "
                f"event.*. Rewrite the condition against one of those, or drop the clause."
            )

        if "args" in prefixes and trigger != ARGS_TRIGGER:
            raise PolicyConfigError(
                f"Policy{where}: condition references args.*, but args is only supplied "
                f"at the {ARGS_TRIGGER!r} gate and this policy triggers on {trigger!r}. "
                f"Every args comparison evaluates as absent here, so this policy can "
                f'never fire. Either set "trigger": "{ARGS_TRIGGER}" (with action '
                f"{APPROVAL_ACTION!r}), or rewrite the clause against run.* / event.*."
            )

    # A downgraded policy is inert by design, and that is allowed *because it
    # is flagged*. load() rewrites an unverifiable require_approval to log,
    # which trips the pairing rule below; rejecting it there would delete the
    # policy outright and change downgrade behaviour. The distinction this
    # phase draws is not inert vs enforcing, it is inert-and-invisible vs
    # inert-and-labelled. `downgraded_from` is the label, the API reports it as
    # `degraded`, and the approval gate ignores it either way.
    if downgraded_from is not None:
        return

    if trigger == ARGS_TRIGGER and action_type != APPROVAL_ACTION:
        raise PolicyConfigError(
            f"Policy{where}: trigger {ARGS_TRIGGER!r} only reaches the approval gate, "
            f"which handles action {APPROVAL_ACTION!r} and nothing else — action "
            f"{action_type!r} is never consulted there, and {ARGS_TRIGGER!r} is not a "
            f"step-level metric, so this policy can never fire. Use action "
            f"{APPROVAL_ACTION!r}, or trigger on a step-level metric "
            f"(tool_call_count, step_count, cost_usd, error_count, signal, ...)."
        )

    if action_type == APPROVAL_ACTION and trigger != ARGS_TRIGGER:
        raise PolicyConfigError(
            f"Policy{where}: action {APPROVAL_ACTION!r} is only executed by the "
            f"approval gate, which considers {ARGS_TRIGGER!r} policies only — this one "
            f"triggers on {trigger!r}, so it can never fire. Set "
            f'"trigger": "{ARGS_TRIGGER}" with the tool name as the value.'
        )


def validate_condition(condition: Any, *, policy_name: str = "") -> None:
    """Raise PolicyConfigError if this flat condition can never fire as written.

    Checks, in order: the trigger is one the engine can supply a metric for; the
    operator is one the engine implements; and the operator means something
    against that trigger's metric type. The `match` block is NOT checked here —
    that is parse_condition's job, which raises ExpressionError.

    Only the flat condition is validated, so a pure-expression policy
    (trigger="expression") returns after the trigger check.
    """
    if not isinstance(condition, dict):
        raise PolicyConfigError(
            f"A policy condition must be a mapping, got {type(condition).__name__}."
        )
    where = f" {policy_name!r}" if policy_name else ""

    trigger = condition.get("trigger")
    if trigger not in VALID_TRIGGERS:
        hint_word = _closest(trigger, VALID_TRIGGERS)
        hint = f" Did you mean {hint_word!r}?" if hint_word else ""
        raise PolicyConfigError(
            f"Policy{where}: unknown trigger {trigger!r}. A policy on an unknown "
            f"trigger has no metric to read and can never fire. Valid triggers: "
            f"{sorted(VALID_TRIGGERS)}.{hint}"
        )

    if trigger == "expression":
        # The flat operator/value are ignored for this trigger; the whole
        # condition lives in the match block, validated by parse_condition.
        return

    raw_operator = condition.get("operator")
    if raw_operator is not None and raw_operator not in VALID_OPERATORS:
        hint_word = _OPERATOR_SYMBOL_HINTS.get(raw_operator) or _closest(
            raw_operator, VALID_OPERATORS
        )
        hint = f" Did you mean {hint_word!r}?" if hint_word else ""
        raise PolicyConfigError(
            f"Policy{where}: unknown operator {raw_operator!r}. An unrecognised "
            f"operator is skipped at evaluation, so this policy can never fire. "
            f"Valid operators: {sorted(VALID_OPERATORS)}.{hint}"
        )

    operator = raw_operator if raw_operator is not None else DEFAULT_OPERATOR
    _reject_list_trigger_operator(trigger, operator, condition.get("value"), where)
    _reject_signal_never_produced(trigger, condition.get("value"), where)


# ── Core data types ───────────────────────────────────────────────────────────


class PolicyViolation(RuntimeError):
    """Raised when a 'stop' policy fires. Carries the policy name and action."""

    def __init__(self, policy_name: str, action: dict, message: str = "") -> None:
        self.policy_name = policy_name
        self.action = action
        super().__init__(message or f"Policy '{policy_name}' triggered — run stopped")


class ApprovalDenied(RuntimeError):
    """Raised when a human-in-the-loop approval (Capability 2) resolves to
    anything other than 'granted' — an explicit deny, or a timeout (which is
    fail-closed: no human decided in time, so the guarded tool is blocked).

    Attributes:
      status      the terminal approval status: "denied" | "timeout", or "error"
                  when the request itself could not be made (approval_id is 0)
      note        what the deciding human wrote, or None. None on a timeout by
                  construction — nobody decided, so nobody wrote anything.
      decided_by  who decided, when the deciding surface attributed it.
      tool_name / approval_id

    `note` is the whole point of catching this: it is a human correction
    delivered into the run with provenance ("wrong Chen — it's Sarah,
    CUST_8834"). Feed it into the next planning step and retry *within the same
    run*. Dunetrace does not auto-append it to the prompt — steering stays the
    agent's job, consistent with every other advisory action.

    Naming note for anyone reading a diff: this attribute was `reason` and held
    the status. It is `status` now, and `note` is the human's text. One name per
    concept, no alias — `reason` was the wrong word the moment grants started
    carrying notes too.
    """

    def __init__(
        self,
        tool_name: str,
        status: str,
        approval_id: int,
        message: str = "",
        *,
        note: Optional[str] = None,
        decided_by: Optional[str] = None,
    ) -> None:
        self.tool_name = tool_name
        self.status = status  # "denied" | "timeout" | "error"
        self.approval_id = approval_id
        self.note = note
        self.decided_by = decided_by
        detail = f"status: {status}"
        if note:
            detail += f"; note: {note}"
        super().__init__(message or f"Approval for tool '{tool_name}' was not granted ({detail})")


@dataclass
class Policy:
    name: str
    condition: PolicyCondition
    action: PolicyAction
    agent_id: str = "*"  # "*" matches all agents
    enabled: bool = True
    priority: int = 100
    id: Optional[int] = None
    # Parsed form of condition["match"] (the expression-condition block), or None
    # for a legacy flat condition. Parsed once at construction so evaluation
    # never re-parses. Not an init arg and excluded from equality/repr — it's
    # derived state, fully determined by `condition`.
    match_expr: Optional[ConditionExpression] = field(
        default=None, init=False, compare=False, repr=False
    )
    #: The action this policy asked for, when load() downgraded it to log-only
    #: for want of a verifiable signature. None on every policy that was not
    #: downgraded, including deliberately log-only ones.
    #:
    #: The downgrade rewrites `action` in place. Without this field the only
    #: evidence was one WARNING on a daemon thread at fetch time, so the
    #: dashboard showed a policy whose action IS log and no way to tell it from
    #: one the user chose to make log-only. Degraded enforcement that looks
    #: identical to configured enforcement is the failure this phase exists to
    #: remove.
    downgraded_from: Optional[str] = field(default=None, compare=False)
    #: "enforcing" (default) or "dry_run". A dry-run policy evaluates its
    #: condition exactly as an enforcing one does and records what it would
    #: have done, then executes nothing. Signed from v3 — see _policy_canonical.
    mode: str = DEFAULT_MODE

    @property
    def is_dry_run(self) -> bool:
        return self.mode == DRY_RUN_MODE

    @property
    def is_degraded(self) -> bool:
        """True when this policy is running weaker than it was configured to."""
        return self.downgraded_from is not None

    def __post_init__(self) -> None:
        # Fail-fast: a condition that can never fire raises PolicyConfigError and
        # a malformed `match` raises ExpressionError, both here (at load) rather
        # than at fire time — which for these was never. This is the single choke
        # point for every SDK registration path: dt.add_policy(), from_dict() on
        # the remote-fetch path, and direct Policy(...) construction (it is in
        # dunetrace.__all__). PolicyEngine.load() catches both and skips.
        if self.mode not in VALID_MODES:
            # A typo here is not cosmetic. mode="dryrun" read as "not dry run"
            # would arm a policy its author meant only to watch.
            raise PolicyConfigError(
                f"Policy {self.name!r}: invalid mode {self.mode!r}. Valid: {sorted(VALID_MODES)}."
            )
        if not isinstance(self.action, dict):
            raise PolicyConfigError(
                f"Policy {self.name!r}: action must be a dict like "
                f'{{"type": "stop"}}, got {type(self.action).__name__}.'
            )
        action_type = self.action.get("type", LOG_ACTION)
        if action_type not in VALID_ACTIONS:
            # Not cosmetic either: nothing executes an unknown action, so a
            # typo like "stopp" used to register, enforce nothing, and win every
            # tick, so the real stop policy below it never fired.
            hint_word = _closest(str(action_type), VALID_ACTIONS)
            hint = f" Did you mean {hint_word!r}?" if hint_word else ""
            raise PolicyConfigError(
                f"Policy {self.name!r}: unknown action type {action_type!r}. "
                f"Valid: {sorted(VALID_ACTIONS)}.{hint}"
            )
        validate_condition(self.condition, policy_name=self.name)
        self.match_expr = parse_condition(dict(self.condition), policy_name=self.name)
        # Runs last because it needs the parsed expression (for its field
        # prefixes) and the action, neither of which validate_condition sees.
        validate_policy_semantics(
            self.condition,
            self.action,
            self.match_expr,
            policy_name=self.name,
            downgraded_from=self.downgraded_from,
        )

    @property
    def key(self) -> str:
        """Stable identifier used to deduplicate triggers within a run."""
        return str(self.id) if self.id is not None else self.name

    def matches(
        self, metrics: Dict[str, Any], context: "Optional[EvaluationContext]" = None
    ) -> bool:
        """True iff this policy's condition matches. The legacy flat trigger
        (metric/signal) and the new expression block (``condition.match``) are
        ANDed: both must hold. ``context`` supplies the expression's field
        namespaces (args/run/agent/org/event); when a policy has an expression
        but no context is available (e.g. a caller that can't provide args), the
        expression cannot match and the policy does not fire."""
        if not self._legacy_matches(metrics):
            return False
        if self.match_expr is not None:
            if context is None:
                return False
            return bool(evaluate(self.match_expr, context))
        return True

    def _legacy_matches(self, metrics: Dict[str, Any]) -> bool:
        trigger = self.condition.get("trigger", "")
        if trigger == "expression":
            # Pure-expression policy: the flat part is a no-op and match_expr
            # carries the whole condition. Guard against a malformed always-on
            # policy (trigger="expression" with no valid match block).
            return self.match_expr is not None
        operator = self.condition.get("operator", "gt")
        value = self.condition.get("value")
        current = metrics.get(trigger)
        if current is None:
            return False
        op_fn = _OPERATORS.get(operator)
        if op_fn is None:
            return False
        try:
            return bool(op_fn(current, value))
        except (TypeError, ValueError):
            return False

    @classmethod
    def from_dict(cls, d: dict) -> "Policy":
        return cls(
            id=d.get("id"),
            agent_id=d.get("agent_id", "*"),
            name=d.get("name", ""),
            condition=cast(PolicyCondition, dict(d.get("condition") or {})),
            action=cast(PolicyAction, dict(d.get("action") or {})),
            enabled=bool(d.get("enabled", True)),
            priority=int(d.get("priority", 100)),
            downgraded_from=d.get("_downgraded_from"),
            mode=d.get("mode") or DEFAULT_MODE,
        )


# ── HMAC signing canonical form (versioned) ───────────────────────────────────
#
# The canonical string that the HMAC-SHA256 policy signature is computed over.
# Versioned so the field set can evolve without invalidating already-signed
# policies. MUST stay in exact sync with api_svc's _policy_canonical / _sign_policy.
#
#   v1 — the original 7-field form (id, agent_id, name, condition, action,
#        enabled, priority), null-byte separated. condition is JSON-dumped with
#        sort_keys, so the `match` expression block — which lives *inside*
#        condition — is already covered: a tampered match fails verification.
#   v2 — identical fields, but a "v2" domain-separation token is prepended and
#        bound into the hash. Used for policies that carry a condition.match
#        block. Because the version token is authenticated, a v2 policy cannot be
#        downgraded to v1 (or vice-versa) to slip past verification.
#
# The current CURRENT_SIG_VERSION is what new capability-using policies sign as;
# legacy policies stay v1 forever (byte-identical), so old signatures and older
# SDKs keep working. Verification is driven by each policy's own sig_version.

#   v3 — v2 plus the policy's `mode`. Needed because mode decides whether the
#        policy enforces at all: left unsigned, an attacker who can reach the
#        policy feed could flip a signed enforcing policy to dry_run and
#        silently disarm it, which is precisely the failure this engine is
#        being hardened against. Signed only when mode is non-default, so every
#        already-signed policy stays byte-identical at v1/v2.

CURRENT_SIG_VERSION = 3


def sig_version_for_condition(condition: dict, mode: str = DEFAULT_MODE) -> int:
    """The minimum canonical-form version that can represent this policy.

    A non-default mode signs as v3, a `match` block as v2, everything else
    stays v1 (byte-identical to pre-feature policies). Taking the lowest
    version that can carry the policy is what lets old signatures keep
    verifying while new fields are still authenticated.
    """
    if mode and mode != DEFAULT_MODE:
        return 3
    if isinstance(condition, dict) and condition.get("match") is not None:
        return 2
    return 1


def _policy_canonical(
    version: int,
    policy_id: Any,
    agent_id: str,
    name: str,
    condition: dict,
    action: dict,
    enabled: Any,
    priority: Any,
    mode: str = DEFAULT_MODE,
) -> str:
    # Null-byte separator — safe against colons in agent_id or name.
    fields = [
        str(policy_id),
        agent_id,
        name,
        _json.dumps(condition, sort_keys=True),
        _json.dumps(action, sort_keys=True),
        str(enabled),
        str(priority),
    ]
    if version >= 3:
        fields.append(mode or DEFAULT_MODE)
    if version >= 2:
        fields.insert(0, "v%d" % version)  # authenticated domain separation
    return "\x00".join(fields)


def _verify_policy_signature(policy: dict, secret: str) -> bool:
    """Return True if the policy's HMAC-SHA256 signature matches. Always True when secret is empty.

    An empty signature with a non-empty secret is a FAILURE, not a migration
    case. Accepting unsigned policies "during migration" meant an attacker who
    could answer the policy fetch simply omitted the signature field and was
    obeyed — the verification was optional for exactly the party it was meant
    to constrain.

    The policy's own ``sig_version`` (default 1, for legacy policies with no such
    field) selects the canonical form — so v1-signed policies keep verifying under
    this newer code while v2 policies (those using condition.match) verify against
    the version-bound form.
    """
    if not secret:
        return True
    actual_sig = policy.get("signature") or ""
    if not actual_sig:
        logger.warning(
            "Policy '%s' (id=%s) is unsigned but a policy secret is configured — "
            "rejected. Re-save the policy so the server signs it.",
            policy.get("name"),
            policy.get("id"),
        )
        return False
    try:
        version = int(policy.get("sig_version", 1) or 1)
    except (TypeError, ValueError):
        version = 1
    mode = policy.get("mode") or DEFAULT_MODE
    if mode != DEFAULT_MODE and version < 3:
        # mode is only bound into the hash from v3. A non-default mode carried
        # on a v1/v2 signature is therefore unauthenticated, and honouring it
        # would let anyone who can reach the policy feed flip a signed
        # enforcing policy to dry_run and silently disarm it. Refuse rather
        # than guess which half the operator meant.
        logger.warning(
            "Policy '%s' (id=%s) declares mode %r on a v%d signature, which does not "
            "cover mode — rejected. Re-save the policy so the server signs it at v3.",
            policy.get("name"),
            policy.get("id"),
            mode,
            version,
        )
        return False

    canonical = _policy_canonical(
        version,
        policy.get("id", ""),
        policy.get("agent_id", ""),
        policy.get("name", ""),
        policy.get("condition", {}),
        policy.get("action", {}),
        policy.get("enabled", True),
        policy.get("priority", 100),
        mode,
    )
    expected_sig = hmac.new(secret.encode(), canonical.encode(), hashlib.sha256).hexdigest()
    return hmac.compare_digest(expected_sig, actual_sig)


# ── Engine ────────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class PolicyDecision:
    """What one policy evaluation tick asks the run to do. See
    PolicyEngine.decide()."""

    #: (policy, action) of the highest-priority matching enforcing policy not
    #: yet fired in this run, or None.
    enforce: Optional[Tuple["Policy", dict]] = None
    #: (policy, action) of every matching log policy, in priority order.
    logs: Tuple[Tuple["Policy", dict], ...] = ()


class PolicyEngine(RemoteFetchState):
    """
    Thread-safe policy evaluator. One instance lives on the Dunetrace client
    and is shared across all concurrent runs.

    The remote-fetch bookkeeping (needs_fetch / begin_fetch / mark_fetched /
    mark_fetch_failed / end_fetch / bundle_status, the 60s TTL and the
    2s→15s failure backoff) is inherited from ``RemoteFetchState`` and shared
    with the detector-config store, so the two refreshes cannot drift.
    """

    def __init__(self) -> None:
        super().__init__()  # _lock, _fetch_times, _fetch_failures, _fetch_in_flight
        self._policies: List[Policy] = []
        # Remote policies keyed by the agent_id they were fetched FOR, not by
        # the agent_id on the policy — a wildcard ("*") policy comes back on
        # every agent's fetch and so appears under several keys. Keeping them
        # separate is what stops one agent's fetch from wiping another's: the
        # fetch is already per-agent (see needs_fetch/mark_fetched), so a load
        # that replaced every remote policy left each agent in a two-agent
        # process unguarded for a fetch interval at a time, alternating.
        self._remote_by_agent: Dict[str, List[Policy]] = {}
        #: When each bucket's bundle was fetched (wall clock; a bundle primed
        #: from the disk cache carries the time it was originally fetched).
        #: The freshest bucket is authoritative for wildcard policies — see
        #: _merge_remote().
        self._remote_loaded_at: Dict[str, float] = {}
        #: Last reported degraded set, so _report_degraded() logs on change
        #: rather than on every 60s refresh.
        self._degraded_signature: Tuple = ()
        #: True when any loaded policy is in dry-run mode. Cached because the
        #: RunContext asks on every policy tick to decide whether to install
        #: the evaluation observer, and scanning the list there would put an
        #: O(policies) walk on the hot path.
        self._has_dry_run: bool = False
        self._generation: int = (
            0  # incremented on every load/add so RunContext can detect staleness
        )

    # ── Config API ────────────────────────────────────────────────────────────

    def add(self, policy: Policy) -> None:
        with self._lock:
            self._policies.append(policy)
            self._policies.sort(key=lambda p: p.priority)
            self._refresh_dry_run_flag()
            self._generation += 1

    def load(
        self,
        raw: List[dict],
        secret: str = "",
        agent_id: str = "",
        loaded_at: Optional[float] = None,
    ) -> None:
        """Replace the remote-sourced policies **for one agent** with a fresh
        list from the API.

        agent_id is the agent the fetch was made for. Policies fetched for other
        agents are untouched, so a process running several agents keeps every
        agent's guardrails loaded at once. Omitting it keeps the historical
        replace-everything behaviour, which is correct for a single-agent
        process and for callers that hold no per-agent notion.

        When ``secret`` is set, each policy's HMAC-SHA256 signature is verified
        before it is loaded. Policies that fail verification are skipped and logged
        as warnings — a tampered or replayed policy never reaches the agent.

        ``loaded_at`` is when the bundle was fetched from the server (default:
        now). Pass the original fetch time when loading an older copy, such as
        the on-disk cache, so it cannot override a fresher bundle's wildcard
        policies.
        """
        if loaded_at is None:
            loaded_at = time.time()
        verified = []
        for p in raw:
            if secret:
                if not _verify_policy_signature(p, secret):
                    logger.warning(
                        "Policy '%s' (id=%s) failed signature verification — skipped",
                        p.get("name"),
                        p.get("id"),
                    )
                    continue
            if not secret and (p.get("mode") or DEFAULT_MODE) != DRY_RUN_MODE:
                # A dry-run policy is exempt: the downgrade exists to stop an
                # unverified policy from changing what the agent does, and a
                # dry-run policy changes nothing. Downgrading it anyway rewrote
                # the action it was meant to preview, so its verdicts said
                # "would have: log" for a stop policy. It is downgraded like any
                # other the moment it is promoted and the feed says enforcing.
                action_type = (p.get("action") or {}).get("type", "log")
                if action_type in ENFORCING_ACTIONS:
                    # No secret means no way to tell this policy came from the
                    # real server, and this action would change what the
                    # customer's agent does. Record it, don't obey it.
                    #
                    # The per-policy warning is emitted by _report_degraded(),
                    # not here: this loop runs on every 60s refresh and is
                    # per-agent, so anything it kept to deduplicate would be
                    # clobbered by the next agent's load. Warning every minute
                    # about a steady state trains people to filter the message,
                    # which costs more than the message is worth.
                    p = {
                        **p,
                        "action": {"type": "log"},
                        # Keep the evidence. The action is genuinely log-only
                        # now, but the record has to say it was not asked for.
                        "_downgraded_from": action_type,
                    }
            try:
                verified.append(Policy.from_dict(p))
            except PolicyConfigError as exc:
                # A condition that can never fire (or always fires). Refuse to
                # install it rather than seeding a guardrail that prevents
                # nothing — installing it would be indistinguishable, from the
                # dashboard, from a working policy.
                #
                # ERROR, and deliberately not a raise: this runs on the daemon
                # thread _fetch_policies() starts, under an
                # `except Exception: logger.debug(...)` in client.py. Raising
                # here would be swallowed at DEBUG and kill the fetch for every
                # other policy in the batch — reproducing the silence this whole
                # check exists to remove.
                logger.error(
                    "Remote policy '%s' (id=%s) was NOT installed — its condition can "
                    "never fire as written: %s",
                    p.get("name"),
                    p.get("id"),
                    exc,
                )
            except ExpressionError as exc:
                # A malformed condition.match block — skip this one policy rather
                # than failing the whole load. A bad policy never reaches runtime.
                logger.warning(
                    "Policy '%s' (id=%s) has an invalid condition expression — skipped: %s",
                    p.get("name"),
                    p.get("id"),
                    exc,
                )

        with self._lock:
            local = [p for p in self._policies if p.id is None]
            if agent_id:
                self._remote_by_agent[agent_id] = verified
                self._remote_loaded_at[agent_id] = loaded_at
            else:
                self._remote_by_agent = {"": verified}
                self._remote_loaded_at = {"": loaded_at}
            remote = self._merge_remote()
            self._policies = sorted(local + remote, key=lambda p: p.priority)
            self._refresh_dry_run_flag()
            self._generation += 1
        logger.debug(
            "Policies loaded for %r: %d total (%d remote across %d agent(s))",
            agent_id or "*",
            len(self._policies),
            len(remote),
            len(self._remote_by_agent),
        )
        self._report_degraded()

    def _merge_remote(self) -> List[Policy]:
        """One list of remote policies out of the per-agent buckets. Caller
        holds the lock.

        Every agent's fetch returns every enabled wildcard ("*") policy in the
        org, so the most recently fetched bucket already holds the server's
        current view of all of them: wildcard policies come from that bucket
        alone. Merging them from every bucket and keeping whichever copy came
        first meant an older bucket's copy won. A threshold change or a disable
        fetched by agent B did not reach B's runs while agent A's bucket still
        held the old copy, and a deleted policy kept enforcing until A next
        refreshed, which for an idle agent was never.

        Agent-specific policies only ever arrive in their own agent's bucket.
        They are still deduped by id, freshest bucket first.
        """
        ordered = sorted(
            self._remote_by_agent,
            key=lambda k: self._remote_loaded_at.get(k, 0.0),
            reverse=True,
        )
        remote: List[Policy] = []
        seen_ids = set()
        for index, key in enumerate(ordered):
            for policy in self._remote_by_agent[key]:
                if policy.agent_id == "*" and index > 0:
                    continue  # superseded by the freshest bucket's view
                if policy.id is not None:
                    if policy.id in seen_ids:
                        continue
                    seen_ids.add(policy.id)
                remote.append(policy)
        return remote

    def degraded(self) -> List["Policy"]:
        """Policies running weaker than configured, highest priority first.

        The API and dashboard read this to distinguish a policy that is
        log-only because someone chose that from one that is log-only because
        its origin could not be verified.
        """
        with self._lock:
            return [p for p in self._policies if p.is_degraded]

    def _report_degraded(self) -> None:
        """One summary line whenever the degraded set changes.

        load() runs on every refresh (60s), so logging unconditionally would
        bury the signal in its own repetition and train people to filter it
        out. Keyed on the set, so the first load reports and a steady state
        stays quiet, but a policy newly degrading is announced immediately.
        """
        degraded = self.degraded()
        signature = tuple(sorted((p.id, p.name, p.downgraded_from) for p in degraded))
        with self._lock:
            if signature == self._degraded_signature:
                return
            previous = set(self._degraded_signature)
            self._degraded_signature = signature
        if not degraded:
            logger.info("Policy enforcement restored: no policies are running degraded.")
            return
        for policy in degraded:
            if (policy.id, policy.name, policy.downgraded_from) in previous:
                continue
            logger.warning(
                "Remote policy '%s' (id=%s) requests %r but no policy secret is "
                "configured, so its origin cannot be verified — downgraded to "
                "log-only. Set DUNETRACE_POLICY_SECRET (and POLICY_SIGNING_SECRET "
                "on the server) to enable enforcing remote policies.",
                policy.name,
                policy.id,
                policy.downgraded_from,
            )
        logger.warning(
            "%d of %d policies are running DEGRADED (downgraded to log-only because "
            "their origin cannot be verified): %s. These evaluate and record but "
            "enforce nothing. Set DUNETRACE_POLICY_SECRET on this agent and "
            "POLICY_SIGNING_SECRET on the server to restore enforcement.",
            len(degraded),
            len(self._policies),
            ", ".join(f"{p.name!r} (wanted {p.downgraded_from})" for p in degraded),
        )

    def has_dry_run(self) -> bool:
        """True when any loaded policy is in dry-run mode.

        Dry-run verdicts are the feature's entire output, so they cannot be
        gated behind the evaluation-reporting opt-in the way ordinary
        observability is. This is what tells the RunContext to install the
        observer regardless.
        """
        return self._has_dry_run

    def _refresh_dry_run_flag(self) -> None:
        self._has_dry_run = any(p.is_dry_run for p in self._policies)

    def has_remote_bundle(self, agent_id: str) -> bool:
        """True once any remote load (network or cache) has run for ``agent_id``."""
        with self._lock:
            return agent_id in self._remote_by_agent

    def __len__(self) -> int:
        with self._lock:
            return len(self._policies)

    # ── Evaluation ────────────────────────────────────────────────────────────

    @staticmethod
    def _evaluate_traced(
        policy: "Policy",
        metrics: Dict[str, Any],
        context: "Optional[EvaluationContext]",
    ) -> tuple:
        """Evaluate a policy while capturing an observability trace. Returns
        ``(trigger_matched, trace, fired)`` where ``trace`` is a list of
        ComparisonTrace for the expression block (empty for legacy-only policies).
        Semantically identical to ``policy.matches`` — same AND composition — but
        instrumented."""
        legacy_ok = policy._legacy_matches(metrics)
        trace: list = []
        if policy.match_expr is None:
            expr_ok = True
        elif context is None:
            expr_ok = False
        else:
            expr_ok = bool(evaluate(policy.match_expr, context, trace=trace))
        return legacy_ok, trace, (legacy_ok and expr_ok)

    def decide(
        self,
        agent_id: str,
        metrics: Dict[str, Any],
        triggered_already: set,  # policy keys already fired in this run
        context: "Optional[EvaluationContext]" = None,
        observer=None,
    ) -> "PolicyDecision":
        """Everything one evaluation tick asks the run to do.

        ``enforce`` is the highest-priority matching enforcing policy that has
        not already fired in this run, or None. ``logs`` is every matching
        ``log`` policy, in priority order.

        The two are separate because they do not compete. Priority exists to
        choose between actions that conflict, and a log policy conflicts with
        nothing: it re-fires on every tick its condition holds and is never
        marked fired. When it competed for the single winner slot, a log policy
        that matched once won every tick after that, so no enforcing policy at
        or below its priority could ever fire again. That included the
        customer's own dt.add_policy() stop, masked by a remote policy the
        engine had downgraded to log for want of a signature.

        A dry-run policy is never in either: it only reaches the observer.

        ``context`` (when supplied) carries the field namespaces expression
        conditions evaluate against. In this metric-driven path raw tool ``args``
        are not available, so a policy whose ``match`` references ``args.*`` will
        not fire here — that is the ``before_tool_call`` gate's job.

        ``observer`` (optional) enables evaluation observability: when set, every
        applicable policy is evaluated with a trace and reported via
        ``observer(policy, trigger_matched, trace, fired)``. When None (the
        production hot path) no traces are built, and enforcing policies below
        the winner are not evaluated at all.
        """
        with self._lock:
            snapshot = list(self._policies)

        enforce: Optional[Tuple[Policy, dict]] = None
        logs: List[Tuple[Policy, dict]] = []
        for policy in snapshot:
            if not policy.enabled:
                continue
            if policy.agent_id not in ("*", agent_id):
                continue
            # before_tool_call policies are gate-only — they can never fire in
            # the metric path (no such metric), so observing them here would
            # emit a misleading "trigger did not match" record every tick.
            # They're observed at the approval gate (find_approval_policy).
            if policy.condition.get("trigger") == ARGS_TRIGGER:
                continue
            already = policy.key in triggered_already
            is_log = (policy.action or {}).get("type", LOG_ACTION) == LOG_ACTION
            if observer is None:
                # A dry-run policy needs the observer to record its verdict, and
                # _policy_observer() always installs one while any is loaded, so
                # here it can only be a load racing this call: skip it.
                if already or policy.is_dry_run:
                    continue
                if not is_log and enforce is not None:
                    continue  # the winner is decided; nothing below can take it
                if policy.matches(metrics, context):
                    if is_log:
                        logs.append((policy, dict(policy.action)))
                    else:
                        enforce = (policy, dict(policy.action))
                continue
            # Observed path: evaluate with a trace and report every policy.
            trigger_matched, trace, fired = self._evaluate_traced(policy, metrics, context)
            observer(policy, trigger_matched, trace, fired)
            # A dry-run policy is evaluated and its verdict recorded (by the
            # observer), but it never wins. If it could, a matching dry-run
            # policy would take the tick from a lower-priority enforcing one,
            # so previewing a policy would change what is enforced.
            if not fired or already or policy.is_dry_run:
                continue
            if is_log:
                logs.append((policy, dict(policy.action)))
            elif enforce is None:
                enforce = (policy, dict(policy.action))

        return PolicyDecision(enforce=enforce, logs=tuple(logs))

    def evaluate(
        self,
        agent_id: str,
        metrics: Dict[str, Any],
        triggered_already: set,  # policy keys already fired in this run
        context: "Optional[EvaluationContext]" = None,
        observer=None,
    ) -> Optional[tuple]:
        """The single policy that matters most this tick: the enforcing winner
        if one matches, else the highest-priority matching log policy, else
        None. Returned as ``(policy, action_dict)``.

        A convenience over decide(), which RunContext uses so that every
        matching log policy fires as well. See decide() for the semantics.
        """
        decision = self.decide(agent_id, metrics, triggered_already, context, observer)
        if decision.enforce is not None:
            return decision.enforce
        return decision.logs[0] if decision.logs else None

    def find_approval_policy(
        self,
        agent_id: str,
        tool_name: str,
        context: "Optional[EvaluationContext]" = None,
        observer=None,
    ) -> Optional["Policy"]:
        """Return the highest-priority enabled, enforcing require_approval
        policy whose before_tool_call condition matches this tool name, or None.
        A dry-run one is reported to the observer and never returned.

        Deliberately NOT deduplicated against triggered_already like evaluate()
        is — approval is a per-call gate: every invocation of a guarded tool
        must be approved independently, so a second call to the same tool in one
        run is gated again.

        ``context`` carries this call's raw ``args`` (plus run/event metadata),
        so a policy with a ``match`` block like ``{args.amount: {gt: 10000}}``
        gates only the calls whose arguments actually match.

        ``observer`` mirrors ``evaluate``: when set, every candidate approval
        policy is evaluated with a trace and reported, and the first match is
        still returned as the gate decision."""
        metrics = {"before_tool_call": tool_name}
        with self._lock:
            snapshot = list(self._policies)
        winner = None
        for policy in snapshot:
            if not policy.enabled:
                continue
            if policy.agent_id not in ("*", agent_id):
                continue
            if policy.condition.get("trigger") != "before_tool_call":
                continue
            if policy.action.get("type") != "require_approval":
                continue
            if observer is None:
                if policy.is_dry_run:
                    continue  # see evaluate(): needs the observer, never gates
                if policy.matches(metrics, context):
                    return policy
                continue
            trigger_matched, trace, fired = self._evaluate_traced(policy, metrics, context)
            observer(policy, trigger_matched, trace, fired)
            # Recorded, never returned: a dry-run require_approval that won
            # here would block the tool call on a real approval.
            if fired and winner is None and not policy.is_dry_run:
                winner = policy
        return winner
