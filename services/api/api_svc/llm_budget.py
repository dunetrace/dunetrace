"""
Per-org ceiling on the Customer API's own LLM calls.

Explain, custom-detector preview, issue detail and fix-diff generation each make
a paid completion, and they accept an ordinary ingest key — the one every agent
process holds. Without a ceiling, a leaked key or a client polling
``GET /v1/issues/{id}`` in a loop spends the operator's LLM budget freely.

Enforced in ``llm_provider.complete``, the one function all four go through, so
a fifth feature cannot forget it. Counts live in this process: N API replicas
allow up to N times the configured limits, and a restart clears them. That is
enough to stop a runaway; it is not billing.
"""

from __future__ import annotations

import math
import time
from collections import deque

from fastapi import HTTPException, status

from api_svc.config import settings

_MINUTE_S = 60.0
_DAY_S = 86_400.0


class LLMBudgetExceeded(HTTPException):
    """429 with ``Retry-After``. An HTTPException so a route that lets it
    through answers correctly without a handler of its own."""

    def __init__(self, limit: int, window: str, retry_after_s: int) -> None:
        super().__init__(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=(
                f"This organisation has used its {limit} LLM calls per {window}. "
                f"Retry in {retry_after_s}s."
            ),
            headers={"Retry-After": str(retry_after_s)},
        )


class LLMBudget:
    def __init__(self, clock=time.monotonic) -> None:
        self._clock = clock
        # org_id -> times of the calls made in the last day, oldest first.
        self._calls: dict[str, deque[float]] = {}

    def spend(self, org_id: str) -> None:
        """Count one call, or raise LLMBudgetExceeded without counting it."""
        per_minute = settings.API_LLM_RATE_LIMIT_RPM
        per_day = settings.API_LLM_DAILY_LIMIT
        now = self._clock()
        calls = self._calls.setdefault(org_id, deque())
        while calls and calls[0] <= now - _DAY_S:
            calls.popleft()
        if per_day > 0 and len(calls) >= per_day:
            # The call that has to expire before another fits. Not calls[0]: the
            # limit may have been lowered below what is already counted.
            self._refuse(calls[-per_day], now, _DAY_S, per_day, "day")
        if per_minute > 0 and len(calls) >= per_minute:
            oldest = calls[-per_minute]
            if oldest > now - _MINUTE_S:
                self._refuse(oldest, now, _MINUTE_S, per_minute, "minute")
        calls.append(now)

    @staticmethod
    def _refuse(oldest: float, now: float, window_s: float, limit: int, window: str) -> None:
        raise LLMBudgetExceeded(limit, window, max(1, math.ceil(oldest + window_s - now)))

    def reset(self) -> None:
        self._calls.clear()


budget = LLMBudget()
