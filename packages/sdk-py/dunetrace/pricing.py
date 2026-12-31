"""
Model token prices: the one table every part of Dunetrace prices from.

The SDK reads it in-process for the ``cost_usd`` policy trigger and the
``COST_SPIKE`` detector; the services read it through
``explainer_svc.cost`` (a re-export) for every server-side cost rollup the
dashboard shows. There used to be two tables, one here and one in the
explainer, kept in step by a test that only compared the models both happened
to list. They disagreed on most of the rest: a ``claude-opus-4-1`` run cost 18x
more to the policy engine than on the dashboard, and the dashboard billed
``gpt-4.1`` at the GPT-4 rate, so a "stop at $X" set from what the dashboard
showed fired at a different spend. One table cannot disagree with itself.

It lives in the SDK because the SDK has no dependencies and cannot import a
service; every service image already ships the SDK.

Prices are list prices in USD per 1M tokens, ``(input, output)``. They are
estimates: caching, batching and negotiated rates all change the real bill.
"""

from __future__ import annotations

from typing import Dict, Tuple

__all__ = ["PRICES", "DEFAULT_PRICE", "normalise_model", "price_per_million", "estimate_cost"]

PRICES: Dict[str, Tuple[float, float]] = {
    # OpenAI. gpt-4.1 and gpt-5 families verified against
    # https://developers.openai.com/api/docs/pricing on 2026-12-08.
    "gpt-5": (1.25, 10.00),
    "gpt-5-mini": (0.25, 2.00),
    "gpt-5-nano": (0.05, 0.40),
    "gpt-4.1": (2.00, 8.00),
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-4.1-nano": (0.10, 0.40),
    "gpt-4o": (2.50, 10.00),
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4-turbo": (10.00, 30.00),
    "gpt-4": (30.00, 60.00),
    "gpt-3.5-turbo": (0.50, 1.50),
    "o1": (15.00, 60.00),
    "o1-mini": (3.00, 12.00),
    "o3": (2.00, 8.00),
    "o3-pro": (20.00, 80.00),
    "o3-mini": (1.10, 4.40),
    "o4-mini": (1.10, 4.40),
    # Meta / Alibaba / DeepSeek models via common hosted inference providers
    # (https://www.together.ai/pricing, https://docs.fireworks.ai/serverless/pricing).
    "llama-3.3-70b": (0.88, 0.88),
    "llama-3.1-405b": (3.50, 3.50),
    "deepseek-r1": (3.00, 7.00),
    "deepseek-v3": (1.25, 1.25),
    "qwen2.5-72b": (1.20, 1.20),
    # Anthropic. opus-4-1, opus-4-5, sonnet-4-5 and haiku-4-5 verified against
    # https://platform.claude.com/docs/en/about-claude/pricing on 2026-12-08
    # (haiku-4-5 was carried at 0.80/4.00, the Haiku 3.5 rate). The bare
    # claude-opus-4 / claude-sonnet-4 / claude-haiku-4 keys price a 4.x model
    # this table does not list by name, including dated snapshots such as
    # claude-sonnet-4-20250514; the most specific key always wins.
    "claude-opus-4-7": (15.00, 75.00),
    "claude-opus-4-5": (5.00, 25.00),
    "claude-opus-4-1": (15.00, 75.00),
    "claude-opus-4": (15.00, 75.00),
    "claude-sonnet-4-6": (3.00, 15.00),
    "claude-sonnet-4-5": (3.00, 15.00),
    "claude-sonnet-4": (3.00, 15.00),
    "claude-haiku-4-5": (1.00, 5.00),
    "claude-haiku-4": (1.00, 5.00),
    "claude-3-5-sonnet": (3.00, 15.00),
    "claude-3-5-haiku": (0.80, 4.00),
    "claude-3-opus": (15.00, 75.00),
    "claude-3-sonnet": (3.00, 15.00),
    "claude-3-haiku": (0.25, 1.25),
    # Google
    "gemini-1.5-pro": (1.25, 5.00),
    "gemini-1.5-flash": (0.075, 0.30),
    "gemini-2.0-flash": (0.10, 0.40),
    # Gemini 2.5 and the Gemini 3 family, verified against
    # https://aistudio.google.com/docs/pricing and
    # https://aistudio.google.com/docs/deprecations on 2026-12-24. Paid
    # Standard tier, text input. gemini-3.1-pro-preview uses the rate for
    # prompts up to 200k tokens; longer prompts cost $4.00/$18.00.
    # gemini-3.8-flash and gemini-3.6-flash carry the rate that applies from
    # 2027-01-01; both are discounted to $0.75/$3.75 through 2026-12-31.
    "gemini-3.8-flash": (1.50, 7.50),
    "gemini-3.6-flash": (1.50, 7.50),
    "gemini-3.5-flash-lite": (0.30, 2.50),
    "gemini-3.1-pro-preview": (2.00, 12.00),
    "gemini-3.1-flash-lite": (0.25, 1.50),
    "gemini-3-flash-preview": (0.50, 3.00),
    "gemini-2.5-flash-lite": (0.10, 0.40),
    # Gemini 4, standard text rates from https://aistudio.google.com/docs/pricing
    # on 2026-12-27. Paid tier, text. Vertex AI lists the same rates from
    # 2026-12-01 (gemini-4-carbon was $2.00/$10.00 on Vertex before that).
    "gemini-4-carbon": (4.00, 20.00),
    "gemini-4-neon": (3.00, 15.00),
    "gemini-4-hydrogen": (1.50, 7.50),
    # Retired ids the API still accepts and serves with a newer model. Since
    # 2026-12-01, gemini-2.5-pro is served as gemini-3.8-flash and
    # gemini-2.5-flash as gemini-3.5-flash-lite, each billed at the newer
    # model's rate (deprecations page). gemini-3.7-flash is served as
    # gemini-3.8-flash and gemini-3.5-flash as gemini-3.6-flash; the page
    # does not state their rate, so they carry the newer model's rate too.
    "gemini-2.5-pro": (1.50, 7.50),
    "gemini-2.5-flash": (0.30, 2.50),
    "gemini-3.7-flash": (1.50, 7.50),
    # gemini-4-argon is served by gemini-4-carbon from 2026-12-15 (deprecations page).
    "gemini-4-argon": (4.00, 20.00),
    # Gemini API rate, where the model is served as gemini-3.6-flash. Vertex AI
    # lists gemini-3.5-flash at $1.50/$9.00 (https://cloud.google.com/vertex-ai/
    # generative-ai/pricing, read 2026-12-27); that rate is not used here.
    "gemini-3.5-flash": (1.50, 7.50),
    # Mistral, verified against https://mistral.ai/pricing/api on 2026-08-08
    # (magistral and devstral on 2026-08-09). mistral.ai/pricing (the FAQ
    # page) still quotes the retired $2/$6 Large rate; the per-model cards
    # agree with the numbers here.
    "magistral-medium": (2.00, 5.00),
    "magistral-small": (0.50, 1.50),
    "devstral-medium": (0.40, 2.00),
    "devstral-small": (0.10, 0.30),
    "mistral-medium": (1.50, 7.50),
    "mistral-large": (0.50, 1.50),
    "mistral-small": (0.15, 0.60),
    "ministral-3b": (0.10, 0.10),
    "ministral-8b": (0.15, 0.15),
    "ministral-14b": (0.20, 0.20),
    "codestral": (0.30, 0.90),
    # Embeddings bill on input only. Output stays 0 so an embedding call can't
    # pick up the default output rate.
    "mistral-embed": (0.10, 0.0),
    "codestral-embed": (0.15, 0.0),
}

#: Price for a model no key matches.
DEFAULT_PRICE: Tuple[float, float] = (1.00, 4.00)

_VENDOR_PREFIXES = (
    "openai/",
    "anthropic/",
    "google/",
    "mistral/",
    "meta/",
    "meta-llama/",
    "qwen/",
    "deepseek-ai/",
)
# Characters that may sit right before a key inside a longer model id:
# "us.anthropic.claude-sonnet-4-5-...", "mistral.mistral-large-2407-v1:0"
# (Bedrock), "ft:gpt-4o-mini-2024-07-18:org::id" (OpenAI fine-tunes),
# "azure/gpt-4o".
_LEFT = "/.:"
# ...and right after it. Deliberately not "." — that is how "gpt-4.1" matched
# "gpt-4" and was billed at the GPT-4 rate.
_RIGHT = "-:@"
# Longest first, so "gpt-4o-mini" wins over "gpt-4o" and "codestral-embed"
# over "codestral" without the dict having to be in a particular order.
_KEYS_LONGEST_FIRST = sorted(PRICES, key=len, reverse=True)


def normalise_model(model: str) -> str:
    """The price-table key for ``model``, or the lowercased id when none
    matches. A key matches when it appears in the id bounded by the start or
    one of ``/.:`` on the left and the end or one of ``-:@`` on the right; the
    longest matching key wins."""
    m = (model or "").lower().strip()
    for prefix in _VENDOR_PREFIXES:
        if m.startswith(prefix):
            m = m[len(prefix) :]
            break
    if m.startswith("meta-llama-"):
        m = m[len("meta-") :]
    for key in _KEYS_LONGEST_FIRST:
        start = m.find(key)
        while start != -1:
            end = start + len(key)
            left_ok = start == 0 or m[start - 1] in _LEFT
            right_ok = end == len(m) or m[end] in _RIGHT
            if left_ok and right_ok:
                return key
            start = m.find(key, start + 1)
    return m


def price_per_million(model: str) -> Tuple[float, float]:
    """``(input, output)`` USD per 1M tokens for ``model``."""
    return PRICES.get(normalise_model(model), DEFAULT_PRICE)


def estimate_cost(
    model: str,
    prompt_tokens: int,
    completion_tokens: int,
    reasoning_tokens: int = 0,
) -> float:
    """Estimated cost in USD. 0.0 when both token counts are zero.

    ``reasoning_tokens`` is accepted for callers that track it but not added:
    providers report reasoning tokens as part of ``completion_tokens``, so
    adding them again would bill them twice.
    """
    prompt_tokens = prompt_tokens or 0
    completion_tokens = completion_tokens or 0
    if not prompt_tokens and not completion_tokens:
        return 0.0
    inp, out = price_per_million(model)
    return (prompt_tokens * inp + completion_tokens * out) / 1_000_000
