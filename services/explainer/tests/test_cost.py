"""
Tests for model pricing and cost estimation.

Run (the table lives in the SDK, so it must be importable):
    PYTHONPATH=packages/schemas-py:packages/sdk-py:services/explainer \
      python -m pytest services/explainer/tests/test_cost.py -v
"""

from __future__ import annotations

import os
import sys
import unittest
from importlib.util import module_from_spec, spec_from_file_location


cost_path = os.path.join(os.path.dirname(__file__), "..", "explainer_svc", "cost.py")
spec = spec_from_file_location("explainer_cost", cost_path)
assert spec and spec.loader
cost = module_from_spec(spec)
sys.modules[spec.name] = cost
spec.loader.exec_module(cost)
estimate_cost = cost.estimate_cost


class TestCostEstimation(unittest.TestCase):
    def test_new_model_price_lookups(self):
        cases = [
            ("o3", 10.00),
            ("meta-llama/Llama-3.3-70B-Instruct-Turbo", 1.76),
            ("meta-llama/Meta-Llama-3.1-405B-Instruct-Turbo", 7.00),
            ("deepseek-ai/DeepSeek-R1", 10.00),
            ("deepseek-ai/DeepSeek-V3", 2.50),
            ("Qwen/Qwen2.5-72B-Instruct-Turbo", 2.40),
        ]

        for model, expected in cases:
            with self.subTest(model=model):
                self.assertAlmostEqual(
                    estimate_cost(model, 1_000_000, 1_000_000),
                    expected,
                )

    def test_mistral_price_lookups(self):
        # USD for 1M input + 1M output, verified against
        # https://mistral.ai/pricing/api on 2026-08-08. The old table priced
        # mistral-large at (3.00, 9.00), which was 6x the current Large 3 rate.
        cases = [
            ("mistral-large-latest", 2.00),
            ("mistral-large-2512", 2.00),
            ("mistral-medium-latest", 9.00),
            ("mistral-medium-3-5", 9.00),
            ("mistral-small-latest", 0.75),
            ("mistral-small-2603", 0.75),
            ("ministral-3b-latest", 0.20),
            ("ministral-8b-2512", 0.30),
            ("ministral-14b-latest", 0.40),
            ("codestral-2508", 1.20),
            # Vendor prefix is stripped by _normalise before lookup.
            ("mistral/mistral-large-latest", 2.00),
        ]

        for model, expected in cases:
            with self.subTest(model=model):
                self.assertAlmostEqual(estimate_cost(model, 1_000_000, 1_000_000), expected)

    def test_gemini_price_lookups(self):
        # USD for 1M input + 1M output, verified against
        # https://aistudio.google.com/docs/pricing and /docs/deprecations on
        # 2026-12-24. All of these used to fall through to the default (5.00).
        cases = [
            ("gemini-3.8-flash", 9.00),
            ("gemini-3.6-flash", 9.00),
            ("gemini-3.5-flash-lite", 2.80),
            ("gemini-3.1-pro-preview", 14.00),
            ("gemini-3.1-pro-preview-customtools", 14.00),
            ("gemini-3.1-flash-lite", 1.75),
            ("gemini-3-flash-preview", 3.50),
            ("gemini-2.5-flash-lite", 0.50),
            # Gemini 4 generation, standard text rates from /docs/pricing on 2026-12-27.
            ("gemini-4-carbon", 24.00),
            ("gemini-4-neon", 18.00),
            ("gemini-4-hydrogen", 9.00),
        ]
        for model, expected in cases:
            with self.subTest(model=model):
                self.assertAlmostEqual(estimate_cost(model, 1_000_000, 1_000_000), expected)

    def test_retired_gemini_ids_bill_at_the_model_that_serves_them(self):
        # The API still accepts these ids and serves each with a newer model.
        cases = [
            ("gemini-2.5-pro", "gemini-3.8-flash"),
            ("gemini-2.5-flash", "gemini-3.5-flash-lite"),
            ("gemini-3.7-flash", "gemini-3.8-flash"),
            ("gemini-3.5-flash", "gemini-3.6-flash"),
            ("gemini-4-argon", "gemini-4-carbon"),
        ]
        for retired, serving in cases:
            with self.subTest(model=retired):
                self.assertEqual(cost.price_per_million(retired), cost.price_per_million(serving))
        # gemini-2.5-pro was carried at its old list price of (1.25, 10.00).
        self.assertAlmostEqual(estimate_cost("gemini-2.5-pro", 1_000_000, 1_000_000), 9.00)

    def test_gemini_input_and_output_rates_are_not_swapped(self):
        self.assertAlmostEqual(estimate_cost("gemini-3.1-pro-preview", 1_000_000, 0), 2.00)
        self.assertAlmostEqual(estimate_cost("gemini-3.1-pro-preview", 0, 1_000_000), 12.00)

    def test_gemini_lite_models_do_not_take_the_full_model_rate(self):
        # Longest key wins, so a -lite id must not normalise to its parent.
        self.assertAlmostEqual(estimate_cost("gemini-2.5-flash-lite", 0, 1_000_000), 0.40)
        self.assertAlmostEqual(estimate_cost("gemini-2.5-flash", 0, 1_000_000), 2.50)
        self.assertAlmostEqual(estimate_cost("gemini-3.5-flash-lite", 0, 1_000_000), 2.50)
        self.assertAlmostEqual(estimate_cost("gemini-3.5-flash", 0, 1_000_000), 7.50)

    def test_gemini_wrapped_ids_resolve(self):
        # google-genai and Vertex report ids with a resource prefix, and
        # LiteLLM with a provider prefix.
        cases = [
            ("models/gemini-3.6-flash", 9.00),
            ("google/gemini-3.5-flash-lite", 2.80),
            ("gemini/gemini-3.1-flash-lite", 1.75),
            ("vertex_ai/gemini-3-flash-preview", 3.50),
            ("models/gemini-4-neon", 18.00),
        ]
        for model, expected in cases:
            with self.subTest(model=model):
                self.assertAlmostEqual(estimate_cost(model, 1_000_000, 1_000_000), expected)

    def test_mistral_embeddings_bill_input_only(self):
        self.assertAlmostEqual(estimate_cost("mistral-embed", 1_000_000, 0), 0.10)
        self.assertAlmostEqual(estimate_cost("codestral-embed", 1_000_000, 0), 0.15)

    def test_codestral_embed_does_not_take_the_chat_rate(self):
        # _normalise sorts keys longest-first, so codestral-embed must not
        # normalise down to codestral (0.30 in, 0.90 out).
        self.assertAlmostEqual(estimate_cost("codestral-embed", 1_000_000, 0), 0.15)

    def test_ministral_does_not_collide_with_mistral_small(self):
        self.assertAlmostEqual(estimate_cost("ministral-8b-latest", 1_000_000, 0), 0.15)

    def test_reasoning_tokens_are_billed_as_output_tokens(self):
        # reasoning_tokens is a subset of completion_tokens; no double-billing
        self.assertAlmostEqual(
            estimate_cost("o4-mini", 1_000_000, 1_000_000, reasoning_tokens=500_000),
            5.50,
        )

    def test_only_reasoning_tokens_are_billable(self):
        # Pure reasoning run: completion_tokens == reasoning_tokens
        self.assertAlmostEqual(
            estimate_cost("o3", 0, 1_000_000, reasoning_tokens=1_000_000),
            8.00,
        )


class TestOneTable(unittest.TestCase):
    """There is one price table, dunetrace.pricing, and this module re-exports
    it. There used to be two, kept in step by a test that compared only the
    models both listed, and they disagreed on most of the rest: the cost_usd
    policy and the dashboard priced claude-opus-4-1 18x apart."""

    def test_services_price_from_the_sdk_table(self):
        import dunetrace.pricing as pricing

        self.assertIs(cost.estimate_cost, pricing.estimate_cost)
        self.assertIs(cost._PRICES, pricing.PRICES)

    def test_policy_cost_equals_dashboard_cost(self):
        from types import SimpleNamespace

        from dunetrace.policies import compute_run_cost

        for model in ("claude-opus-4-1", "claude-sonnet-4-5", "gpt-4.1", "gpt-5", "x-unknown"):
            with self.subTest(model=model):
                call = SimpleNamespace(model=model, prompt_tokens=1_000, completion_tokens=500)
                self.assertAlmostEqual(compute_run_cost([call]), estimate_cost(model, 1_000, 500))


class TestModelResolution(unittest.TestCase):
    def test_dotted_versions_do_not_fall_back_to_the_major_version(self):
        # "gpt-4.1" used to match "gpt-4" through a "." separator rule and
        # was billed at the GPT-4 rate.
        self.assertAlmostEqual(estimate_cost("gpt-4.1", 1_000_000, 1_000_000), 10.00)
        self.assertAlmostEqual(estimate_cost("gpt-4.1-mini", 1_000_000, 1_000_000), 2.00)
        self.assertAlmostEqual(estimate_cost("gpt-4", 1_000_000, 1_000_000), 90.00)

    def test_current_anthropic_models(self):
        # Verified against platform.claude.com pricing on 2026-12-08.
        cases = [
            ("claude-opus-4-1-20250805", 90.00),
            ("claude-opus-4-5", 30.00),
            ("claude-sonnet-4-5", 18.00),
            ("claude-sonnet-4-20250514", 18.00),
            ("claude-haiku-4-5", 6.00),
        ]
        for model, expected in cases:
            with self.subTest(model=model):
                self.assertAlmostEqual(estimate_cost(model, 1_000_000, 1_000_000), expected)

    def test_provider_wrapped_ids_resolve(self):
        cases = [
            ("us.anthropic.claude-sonnet-4-5-20250929-v1:0", 18.00),  # Bedrock
            ("mistral.mistral-large-2407-v1:0", 2.00),  # Bedrock
            ("ft:gpt-4o-mini-2024-07-18:org::abc", 0.75),  # OpenAI fine-tune
            ("azure/gpt-4o", 12.50),
        ]
        for model, expected in cases:
            with self.subTest(model=model):
                self.assertAlmostEqual(estimate_cost(model, 1_000_000, 1_000_000), expected)

    def test_unknown_model_uses_the_default(self):
        self.assertAlmostEqual(estimate_cost("gpt-5.1", 1_000_000, 1_000_000), 5.00)


if __name__ == "__main__":
    unittest.main()
