"""
Entry point for the explanation layer.

    from explainer_svc.explainer import explain

    explanation = explain(signal)
    print(explanation.title)
    print(explanation.as_slack_text())

Stateless and dependency-free — no network, no DB, no LLM.
Can be imported directly by any service.
"""

from __future__ import annotations

import json
import logging

from dunetrace.models import FailureSignal, FailureType
from explainer_svc.models import CodeFix, Explanation
from explainer_svc.templates import TEMPLATES

logger = logging.getLogger("dunetrace.explainer")


def coerce_failure_type(raw: str, evidence: dict | None) -> tuple[FailureType, dict]:
    """Map a stored failure_type string onto the enum, tolerating open-set values.

    `failure_signals.failure_type` is TEXT, and several first-class writers
    deliberately store values that are not `FailureType` members: JSON-config
    custom detectors (`CUSTOM_*`), detector packs (`VOICE_*`), semantic
    evaluators, and the operational markers `SEMANTIC_QUOTA_EXCEEDED` /
    `EXTERNAL_INTEGRATION_DOWN`. Calling `FailureType(value)` directly on a read
    path therefore raises for rows that are perfectly valid.

    Unknown values map to the `CUSTOM` sentinel with the original name preserved
    at `evidence["raw_failure_type"]` — the convention `_fallback` below already
    reads to render a proper title, so the signal comes back with a real
    explanation instead of empty strings.

    Returns `(failure_type, evidence)`. The evidence dict is only copied when a
    key has to be added, so the common path allocates nothing.
    """
    try:
        return FailureType(raw), (evidence or {})
    except ValueError:
        enriched = dict(evidence or {})
        enriched.setdefault("raw_failure_type", raw)
        return FailureType.CUSTOM, enriched


def explain(signal: FailureSignal, rate_context: dict | None = None) -> Explanation:
    """Produce a human-readable Explanation from a FailureSignal. Returns a fallback for unknown failure types rather than raising — the caller should never crash on explain().

    rate_context: optional dict from fetch_signal_rate_context() with keys
    {total_runs, affected_runs, rate, is_systemic}. Attached to the Explanation
    so alert formatters can include trend context in Slack messages.
    """
    template = TEMPLATES.get(signal.failure_type)

    if template is None:
        # CUSTOM is the sentinel for every open-set type (semantic evaluators,
        # packs, custom detectors): the fallback is their intended renderer,
        # and a WARNING per signal read was ~1,000 log lines per ten minutes of
        # an open dashboard. A built-in type with no template is still a gap.
        log = logger.debug if signal.failure_type == FailureType.CUSTOM else logger.warning
        log("No template for failure_type=%s — using fallback", signal.failure_type)
        exp = _fallback(signal)
    else:
        try:
            exp = template(signal)
        except Exception as exc:
            logger.error("Template failed for %s: %s — using fallback", signal.failure_type, exc)
            exp = _fallback(signal)

    if rate_context:
        exp.rate_context = rate_context
    return exp


# Bookkeeping keys a reader gains nothing from: the original type name is
# already the title, and an evaluator's token counts and spend are reported
# on the cost pages, not in the explanation of what went wrong.
_UNSHOWN_EVIDENCE_KEYS = frozenset(
    {"raw_failure_type", "prompt_tokens", "completion_tokens", "cost_usd"}
)
_EVIDENCE_VALUE_CHARS = 200


def _reasoning(evidence: dict) -> str | None:
    """An evaluator's own explanation of its finding, when it gave one."""
    reasoning = evidence.get("reasoning")
    if isinstance(reasoning, str) and reasoning.strip():
        return reasoning.strip()
    return None


def _summarise_evidence(evidence: dict) -> str:
    """Readable evidence for a signal without a template.

    This used to be str(evidence): a Python dict repr, which is what the
    dashboard, Slack alerts, the MCP server and the root-cause prompt all
    showed for every semantic finding, quotes, token counts and the internal
    raw_failure_type key included. A semantic or external evaluation carries
    its reasoning, which is the summary; anything else is listed key: value.
    """
    reasoning = _reasoning(evidence)
    if reasoning is not None:
        return reasoning
    parts = []
    for key, value in evidence.items():
        if key in _UNSHOWN_EVIDENCE_KEYS or value is None:
            continue
        if isinstance(value, (dict, list, tuple)):
            text = json.dumps(value, default=str, ensure_ascii=False)
        else:
            text = str(value)
        if len(text) > _EVIDENCE_VALUE_CHARS:
            text = text[: _EVIDENCE_VALUE_CHARS - 1] + "…"
        parts.append(f"{key.replace('_', ' ')}: {text}")
    return "; ".join(parts) or "No evidence was recorded with this signal."


def _fallback(signal: FailureSignal) -> Explanation:
    """Generic explanation for failure types without a template. Used for Tier 2/3 types not yet implemented, custom detector signals, and as a safety net when a template raises."""
    # For custom detector signals, the raw failure_type name is preserved in evidence.
    evidence = signal.evidence or {}
    display_name = evidence.get("raw_failure_type", signal.failure_type.value)
    detector_label = display_name.replace("_", " ").title()
    if _reasoning(evidence) is not None:
        # An LLM evaluator's finding (semantic worker or an external
        # evaluation): it judged the run as a whole, so a step index says
        # nothing, and its reasoning is the evidence.
        what = f"An evaluator judged run `{signal.run_id}` and flagged {detector_label}."
    else:
        what = (
            f"The detector identified a {detector_label} condition "
            f"in run `{signal.run_id}` at step {signal.step_index}."
        )
    return Explanation(
        failure_type=display_name,
        severity=signal.severity.value,
        run_id=signal.run_id,
        agent_id=signal.agent_id,
        agent_version=signal.agent_version,
        confidence=signal.confidence,
        step_index=signal.step_index,
        detected_at=signal.detected_at,
        evidence=signal.evidence,
        title=f"{detector_label} detected",
        what=what,
        why_it_matters=(
            "This condition may indicate the agent is not behaving as intended. "
            "Review the run events for more context."
        ),
        evidence_summary=_summarise_evidence(evidence),
        suggested_fixes=[
            CodeFix(
                description="Review the run events in the Dunetrace dashboard",
                language="text",
                code=f"Run ID: {signal.run_id}",
            )
        ],
    )
