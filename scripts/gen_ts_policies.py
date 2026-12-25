#!/usr/bin/env python3
"""
Generate what the TypeScript SDK's policy engine shares with the Python SDK.

One policy guards agents in both SDKs, so both have to give the same answer. The
TypeScript engine is a port, and a port drifts. This writes, from the Python code:

* ``packages/sdk-ts/src/pricing-table.ts``: the price table, so a ``cost_usd``
  limit means the same amount in both. ``dunetrace/pricing.py`` is the one to edit.
* ``packages/sdk-ts/tests/fixtures/policy-parity.json``: inputs with the answers
  the Python engine gives, which ``policy-parity.test.ts`` replays.

    python scripts/gen_ts_policies.py           # (re)write both
    python scripts/gen_ts_policies.py --check   # exit 1 if either is stale

Needs nothing but the standard library.
"""

from __future__ import annotations

import argparse
import hashlib
import hmac
import itertools
import json
import pathlib
import re
import sys
from typing import Any, Dict, List

_REPO = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO / "packages" / "sdk-py"))

from dunetrace import pricing  # noqa: E402
from dunetrace.policies import (  # noqa: E402
    ExpressionError,
    Policy,
    PolicyConfigError,
    _policy_canonical,
    parse_match_block,
    sig_version_for_condition,
)
from dunetrace.policies.evaluator import EvaluationContext, evaluate  # noqa: E402
from dunetrace.policies.regex_safety import backtracking_risk  # noqa: E402

PRICING_TS = _REPO / "packages/sdk-ts/src/pricing-table.ts"
FIXTURE = _REPO / "packages/sdk-ts/tests/fixtures/policy-parity.json"

_SUBJECTS = [
    "",
    "a",
    "aaa",
    "ab",
    "foo",
    "FOO",
    "bar\n",
    "2024-01-02",
    "x@example.com",
    "a]b",
    "{,3}",
]
_PATTERNS = [
    # safe
    "a+", "^foo$", "bar$", r"bar\Z", r"\Afoo", "(?i)foo", "(foo|bar)+", "(foo|fab)+", "(ab|a)+$",
    r"^\d{4}-\d{2}-\d{2}$", r"@example\.com$", r"(?P<y>\d+)-(?P=y)", r"(\d)\1", "(a|b)+", r"(\w|\d)+",
    "[]a]b", "[^]a]", "[a-z]+@[a-z.]+", "a{,3}$", "a{2}", "{,3}", "(?:a|b)*c", "(?=a)a", "(?<!x)a", "a?b?",
    "(a{3})+", "(a+)?", r"[\w.-]+", "a(?#note)b", "(?s)a.b", "(a|b|)", r"\x61", r"[\d-]", "a|", "x*?", "a{,}b", "a{}", "a{x}",
    # refused by the screen
    "(a+)+$", "(a*)*", r"(\w+\s?)*", "(a|aa)+", "(?i)(a|A)+b", "(a|ab)*c", "(.|a)+", "((ab)*c*)*", "(a|a?)+",
    "(?:a{2,})+", "([a-z]|a1)+",
    # malformed
    "(", "a**", "[a", "*a", r"\q", ")", "a{2}{3}", "[z-a]",
]  # fmt: skip

_CONTEXT = {
    "args": {
        "amount": 5000, "ratio": 0.5, "text": "1500", "hex": "0x10", "empty": "", "under": "1_000",
        "to": "Alice", "tags": ["a", 1, True], "nested": {"deep": {"x": 1}}, "none": None,
        "yes": True, "zero": 0, "obj": {"k": 1}, "nums": [1, 2],
    },
    "run": {"step_count": 3, "agent_id": "a"},
    "event": {"type": "before_tool_call", "hour": 9},
}  # fmt: skip
_FIELDS = [
    "args.amount", "args.ratio", "args.text", "args.hex", "args.empty", "args.under", "args.to",
    "args.tags", "args.nested.deep.x", "args.nested.deep.x.y", "args.none", "args.yes", "args.zero",
    "args.obj", "args.nums", "args.absent", "run.step_count", "event.hour", "agent.name",
]  # fmt: skip
_VALUES: List[Any] = [
    0, 1, 5000, 0.5, "1500", "Alice", "0x10", "", "1000", "a", True, False, None, [1, 2], ["a", 1, True],
    {"k": 1}, "inf",
]  # fmt: skip


def _expressions() -> List[Dict[str, Any]]:
    ctx = EvaluationContext(**_CONTEXT)
    blocks: List[Any] = [
        {f: {op: v}}
        for f, op, v in itertools.product(
            _FIELDS, ["eq", "ne", "gt", "gte", "lt", "lte", "contains"], _VALUES
        )
    ]
    blocks += [{f: {op: True}} for f in _FIELDS for op in ("exists", "not_exists")]
    blocks += [{f: {op: _VALUES}} for f in _FIELDS for op in ("in", "not_in")]
    blocks += [{f: {op: "15"}} for f in _FIELDS for op in ("starts_with", "ends_with", "matches")]
    a, b = {"args.amount": {"gt": 10}}, {"args.to": {"eq": "Bob"}}
    blocks += [
        {**a, **b}, {"or": [a, b]}, {"and": [a, {"or": [b, a]}]}, {"args.amount": {"gt": 1, "lt": 9}},
        {"args.amount": {"neq": 1}},
        # malformed
        {}, [], "x", {"or": []}, {"or": a}, {"amount": {"gt": 1}}, {"foo.x": {"gt": 1}}, {"args.": {"gt": 1}},
        {"args.a..b": {"gt": 1}}, {"args.x": {}}, {"args.x": 5}, {"args.x": {"above": 5}},
        {"args.x": {"in": 5}}, {"args.x": {"starts_with": 5}}, {"args.x": {"matches": 5}},
        {"args.x": {"matches": "(a+)+"}}, {"or": [{"and": [{"or": [a]}]}]},
    ]  # fmt: skip
    out = []
    for block in blocks:
        try:
            out.append([block, evaluate(parse_match_block(block), ctx)])
        except ExpressionError:
            out.append([block, "error"])
    return out


def _policies() -> List[Dict[str, Any]]:
    """Which (condition, action) pairs register, and whether they match."""
    metrics = {
        "tool_call_count": 5, "step_count": 0, "cost_usd": 0.25, "error_count": 1,
        "finish_reason": "length", "llm_latency_ms": None,
    }  # fmt: skip
    conditions: List[Any] = [
        {"trigger": t, "operator": op, "value": v}
        for t, op, v in itertools.product(
            list(metrics),
            ["gt", "gte", "lt", "lte", "eq", "neq", "contains"],
            [5, 0, 0.25, "length", "5", True, None],
        )
    ]
    conditions += [
        {"trigger": "tool_call_count", "value": 4}, {"trigger": "tool_call_count"},
        {"trigger": "tool_calls", "operator": "gt", "value": 5},
        {"trigger": "tool_call_count", "operator": ">", "value": 5}, {}, None, "x",
        {"trigger": "expression", "match": {"run.step_count": {"gte": 0}}}, {"trigger": "expression"},
        {"trigger": "expression", "match": {"args.x": {"gt": 1}}},
        {"trigger": "expression", "match": {"agent.x": {"gt": 1}}},
        {"trigger": "tool_call_count", "operator": "gt", "value": 1, "match": {"org.x": {"gt": 1}}},
        {"trigger": "before_tool_call", "operator": "eq", "value": "t"},
        {"trigger": "before_tool_call", "operator": "eq", "value": "t", "match": {"args.x": {"gt": 1}}},
    ]  # fmt: skip
    context = EvaluationContext(run={"step_count": 0})
    out = []
    for condition in conditions:
        for action in ("stop", "require_approval") if condition else ("stop",):
            case = {"condition": condition, "action": {"type": action}}
            try:
                policy = Policy(name="p", condition=condition, action={"type": action})
                out.append({**case, "fires": policy.matches(metrics, context)})
            except (PolicyConfigError, ExpressionError):
                out.append({**case, "fires": "error"})
    for action in ({"type": "stopp"}, {}, {"type": "log"}, "stop"):
        condition = {"trigger": "step_count", "operator": "gte", "value": 0}
        try:
            Policy(name="p", condition=condition, action=action)
            out.append({"condition": condition, "action": action, "fires": True})
        except PolicyConfigError:
            out.append({"condition": condition, "action": action, "fires": "error"})
    return out


def _signed() -> List[Dict[str, str]]:
    """Policies as they arrive on the wire. Kept as text: ``10.0`` and ``10``
    sign differently, and JSON.parse alone cannot tell them apart."""
    secret = "s3cret"
    base = {"id": 7, "agent_id": "*", "name": "cap", "enabled": True, "priority": 100}
    stop: Dict[str, Any] = {"type": "stop", "params": {"message": "no"}}
    cost = {"trigger": "cost_usd", "operator": "gt", "value": 10.0}
    variants: List[Dict[str, Any]] = [
        {**base, "condition": cost, "action": stop},
        {**base, "condition": {**cost, "value": 10}, "action": stop},
        {**base, "condition": {**cost, "value": 1e-07}, "action": stop},
        {**base, "condition": {**cost, "value": -0.5}, "action": stop, "enabled": False},
        {**base, "name": "café \U0001f6d1", "condition": cost, "action": {
            "type": "stop", "params": {"message": "arrêt \"q\" \\ \n \x7f \U0001f6d1", "b": None, "a": [1, 2.0, []], "e": {}}}},
        {**base, "condition": {"trigger": "expression", "match": {"run.step_count": {"gt": 5}}},
         "action": stop},
        {**base, "condition": cost, "action": stop, "mode": "dry_run"},
    ]  # fmt: skip
    out = []
    for p in variants:
        mode = p.get("mode", "enforcing")
        version = sig_version_for_condition(p["condition"], mode)
        canonical = _policy_canonical(
            version, p["id"], p["agent_id"], p["name"], p["condition"], p["action"],
            p["enabled"], p["priority"], mode,
        )  # fmt: skip
        p["sig_version"] = version
        p["signature"] = hmac.new(secret.encode(), canonical.encode(), hashlib.sha256).hexdigest()
        out.append({"wire": json.dumps(p), "canonical": canonical})
    return out


def _regexes() -> List[Dict[str, Any]]:
    out = []
    for pattern in _PATTERNS:
        try:
            compiled = re.compile(pattern)
        except re.error:
            out.append({"pattern": pattern, "ok": False})
            continue
        if backtracking_risk(pattern):
            out.append({"pattern": pattern, "ok": False})
        else:
            hits = [bool(compiled.search(s)) for s in _SUBJECTS]
            out.append({"pattern": pattern, "ok": True, "hits": hits})
    return out


def _prices() -> List[Any]:
    models = [
        *pricing.PRICES, "gpt-4o-mini-2024-07-18", "openai/gpt-4o", "azure/gpt-4o", "gpt-4.5-preview",
        "ft:gpt-4o-mini-2024-07-18:org::id", "us.anthropic.claude-sonnet-4-5-20250929-v1:0",
        "claude-sonnet-4-20250514", "meta-llama/Meta-Llama-3.3-70B", "mistral.mistral-large-2407-v1:0",
        "unknown", "", " GPT-4o ",
    ]  # fmt: skip
    return [[m, pricing.estimate_cost(m, 1000, 500)] for m in models]


def render_pricing() -> str:
    rows = "".join(f'  "{k}": [{i!r}, {o!r}],\n' for k, (i, o) in pricing.PRICES.items())
    strings = lambda xs: "[" + ", ".join(json.dumps(x) for x in xs) + "]"  # noqa: E731
    return (
        "// GENERATED by scripts/gen_ts_policies.py from packages/sdk-py/dunetrace/pricing.py. Do not edit.\n\n"
        "/** USD per 1M tokens, [input, output]. */\n"
        f"export const PRICES: Record<string, readonly [number, number]> = {{\n{rows}}};\n\n"
        f"export const DEFAULT_PRICE: readonly [number, number] = {list(pricing.DEFAULT_PRICE)!r};\n"
        f"export const VENDOR_PREFIXES: readonly string[] = {strings(pricing._VENDOR_PREFIXES)};\n"
    )


def render_fixture() -> str:
    sections = {
        "regexSubjects": _SUBJECTS,
        "regexes": _regexes(),
        "context": _CONTEXT,
        "expressions": _expressions(),
        "policies": _policies(),
        "signed": _signed(),
        "prices": _prices(),
    }
    body = ",\n".join(
        f"{json.dumps(k)}: [" + "\n" + ",\n".join(json.dumps(x, sort_keys=True) for x in v) + "\n]"
        if isinstance(v, list)
        else f"{json.dumps(k)}: {json.dumps(v, sort_keys=True)}"
        for k, v in sections.items()
    )
    return "{\n" + body + "\n}\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("--check", action="store_true", help="fail if a file is stale")
    check = parser.parse_args().check
    stale = []
    for path, text in ((PRICING_TS, render_pricing()), (FIXTURE, render_fixture())):
        if path.exists() and path.read_text(encoding="utf-8") == text:
            continue
        stale.append(str(path.relative_to(_REPO)))
        if not check:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
    if check and stale:
        print(f"Stale: {', '.join(stale)}. Run python scripts/gen_ts_policies.py", file=sys.stderr)
        return 1
    print(f"{'Checked' if check else 'Wrote'}: {', '.join(stale) if stale else 'up to date'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
