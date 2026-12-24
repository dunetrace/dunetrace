"""
The per-org ceiling on the Customer API's own LLM calls.

Run:
    PYTHONPATH=packages/schemas-py:packages/sdk-py:services/explainer:services/api \
      python -m pytest services/api/tests/test_llm_budget.py -v
"""

from __future__ import annotations

import unittest
from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient

from api_svc import llm_provider
from api_svc.config import settings
from api_svc.llm_budget import LLMBudget, LLMBudgetExceeded
from api_svc.main import create_app
from llm_test_utils import configured_llm


def _limits(rpm: int, daily: int):
    return patch.multiple(settings, API_LLM_RATE_LIMIT_RPM=rpm, API_LLM_DAILY_LIMIT=daily)


class TestWindows(unittest.TestCase):
    def setUp(self):
        self.now = 1000.0
        self.budget = LLMBudget(clock=lambda: self.now)

    def test_minute_limit_refuses_then_recovers(self):
        with _limits(2, 0):
            self.budget.spend("a")
            self.now += 10
            self.budget.spend("a")
            with self.assertRaises(LLMBudgetExceeded) as cm:
                self.budget.spend("a")
            self.assertEqual(cm.exception.status_code, 429)
            self.assertEqual(cm.exception.headers["Retry-After"], "50")
            self.now += 50
            self.budget.spend("a")

    def test_daily_limit_holds_across_minutes(self):
        with _limits(0, 3):
            for _ in range(3):
                self.budget.spend("a")
                self.now += 3600
            with self.assertRaises(LLMBudgetExceeded):
                self.budget.spend("a")
            self.now += 86_400
            self.budget.spend("a")

    def test_a_refused_call_is_not_counted(self):
        with _limits(1, 0):
            self.budget.spend("a")
            for _ in range(5):
                with self.assertRaises(LLMBudgetExceeded):
                    self.budget.spend("a")
            self.now += 60
            self.budget.spend("a")

    def test_one_org_cannot_spend_anothers(self):
        with _limits(1, 0):
            self.budget.spend("a")
            self.budget.spend("b")

    def test_zero_disables(self):
        with _limits(0, 0):
            for _ in range(100):
                self.budget.spend("a")


class TestEnforcedAtTheChokePoint(unittest.IsolatedAsyncioTestCase):
    async def test_complete_stops_calling_the_provider(self):
        dispatch = AsyncMock(return_value="ok")
        with configured_llm(), _limits(1, 0), patch.object(llm_provider, "_dispatch", dispatch):
            await llm_provider.complete("s", "u", max_tokens=5, org_id="a")
            with self.assertRaises(LLMBudgetExceeded):
                await llm_provider.complete("s", "u", max_tokens=5, org_id="a")
        self.assertEqual(dispatch.await_count, 1)


class TestRoutesAnswer429(unittest.TestCase):
    """The routes wrap LLM failures in a 502/503; a spent budget is neither."""

    def setUp(self):
        self.client = TestClient(create_app(), raise_server_exceptions=False)
        patch.object(settings, "AUTH_MODE", "dev").start()
        self.addCleanup(patch.stopall)
        patch.object(llm_provider, "_dispatch", AsyncMock(return_value="{}")).start()

    def test_preview(self):
        with configured_llm(), _limits(1, 0):
            codes = [
                self.client.post(
                    "/v1/custom-detectors/preview", json={"description": "many tool calls"}
                )
                for _ in range(2)
            ]
        self.assertEqual(codes[1].status_code, 429)
        self.assertIn("Retry-After", codes[1].headers)

    def test_explain(self):
        signal = {
            "id": 1,
            "run_id": "r",
            "agent_id": "a",
            "agent_version": "v",
            "failure_type": "CONTEXT_BLOAT",
            "severity": "HIGH",
            "step_index": 1,
            "confidence": 0.9,
            "evidence": {},
        }
        with (
            configured_llm(),
            _limits(1, 0),
            patch("api_svc.routers.signals.get_signal_by_id", AsyncMock(return_value=signal)),
            patch("api_svc.routers.signals.get_run_detail", AsyncMock(return_value=None)),
        ):
            codes = [self.client.post("/v1/signals/1/explain").status_code for _ in range(2)]
        self.assertEqual(codes, [200, 429])


if __name__ == "__main__":
    unittest.main()
