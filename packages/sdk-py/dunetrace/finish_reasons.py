"""
Provider finish reasons, grouped by what they mean.

Providers spell the same outcome differently, and the SDK records each one as
the provider sent it: OpenAI and Mistral say ``stop`` / ``length``, Anthropic
and Bedrock Converse ``end_turn`` / ``max_tokens``, Gemini and Cohere
``STOP`` / ``MAX_TOKENS`` / ``COMPLETE``. Code that asks "was this truncated?"
or "did the model end its turn normally?" must ask it here, not compare
against one vendor's word. Comparing against ``"length"`` and ``"stop"`` made
LLM_TRUNCATION_LOOP, EMPTY_LLM_RESPONSE and FIRST_STEP_FAILURE's empty-response
check unreachable for every Anthropic agent.

Comparisons are case-insensitive. Anything not listed (``tool_calls``,
``tool_use``, ``content_filter``, ``refusal``, ...) is neither.
"""

from __future__ import annotations

from typing import Any, FrozenSet

__all__ = [
    "TRUNCATED_FINISH_REASONS",
    "NATURAL_STOP_FINISH_REASONS",
    "is_truncated",
    "is_natural_stop",
]

#: The response was cut off at the output-token limit.
TRUNCATED_FINISH_REASONS: FrozenSet[str] = frozenset(
    {
        "length",  # OpenAI, Mistral, OTel gen_ai
        "max_tokens",  # Anthropic, Bedrock Converse, Gemini, Cohere
        "model_length",  # Mistral, context window reached
        "max_output_tokens",  # OpenAI Responses API incomplete reason
    }
)

#: The model ended its turn on its own: no truncation, no tool call, no filter.
NATURAL_STOP_FINISH_REASONS: FrozenSet[str] = frozenset(
    {
        "stop",  # OpenAI, Mistral, Gemini (STOP), OTel gen_ai
        "end_turn",  # Anthropic, Bedrock Converse
        "stop_sequence",  # Anthropic, Bedrock Converse
        "complete",  # Cohere
    }
)


def _normal(reason: Any) -> str:
    return reason.strip().lower() if isinstance(reason, str) else ""


def is_truncated(reason: Any) -> bool:
    """True when ``reason`` means the output hit its token limit."""
    return _normal(reason) in TRUNCATED_FINISH_REASONS


def is_natural_stop(reason: Any) -> bool:
    """True when ``reason`` means the model ended its turn normally. False for
    None: an unreadable finish reason is not a stop."""
    return _normal(reason) in NATURAL_STOP_FINISH_REASONS
