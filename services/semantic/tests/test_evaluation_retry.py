"""
A failed evaluator call is retried instead of leaving the run looking clean.

The queue's SQL is checked against a real Postgres when DUNETRACE_TEST_PG_DSN
names a throwaway database (CI's boot-order job sets it); the rest is mocked.

Run:
    make test-semantic
"""

from __future__ import annotations

import os
import asyncio
import unittest
import uuid
from unittest.mock import AsyncMock, MagicMock, patch

import semantic_svc.db as db
from semantic_svc.db import MAX_EVALUATION_ATTEMPTS
from semantic_svc.worker import _run_evaluators, poll_once

DSN = os.getenv("DUNETRACE_TEST_PG_DSN", "")
_W = "semantic_svc.worker."


def _row(**over):
    return {
        "org_id": "o",
        "run_id": "r1",
        "evaluator": "HALLUCINATION",
        "agent_id": "a",
        "agent_version": "v",
        "attempts": 2,
        **over,
    }


class _Worker(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.evaluate = MagicMock(return_value=MagicMock(evaluator="HALLUCINATION", fired=True))
        self.record = AsyncMock()
        self.clear = AsyncMock()
        self.write = AsyncMock(return_value=1)
        for target, new in {
            "fetch_run_events": AsyncMock(return_value=[{"x": 1}]),
            "build_evaluation_input": MagicMock(),
            "_evaluators": {"HALLUCINATION": MagicMock(evaluate=self.evaluate)},
            "record_evaluation_failure": self.record,
            "clear_evaluation_failure": self.clear,
            "_record_result": self.write,
        }.items():
            patch(_W + target, new).start()
        self.addCleanup(patch.stopall)


class TestFailureIsQueued(_Worker):
    async def test_a_failed_call_is_queued(self):
        self.evaluate.side_effect = RuntimeError("429 rate limited")
        self.assertEqual(await _run_evaluators("r1", "a", "v", "o", None), 0)
        self.record.assert_awaited_once_with(
            "o", "r1", "a", "v", "HALLUCINATION", "RuntimeError: 429 rate limited"
        )

    async def test_a_successful_first_call_touches_no_queue(self):
        await _run_evaluators("r1", "a", "v", "o", None)
        self.record.assert_not_awaited()
        self.clear.assert_not_awaited()

    async def test_a_failed_write_is_not_queued(self):
        """The evaluator answered and was paid for; retrying would buy it twice."""
        self.write.side_effect = RuntimeError("db down")
        await _run_evaluators("r1", "a", "v", "o", None)
        self.record.assert_not_awaited()

    async def test_the_queue_being_down_does_not_break_the_run(self):
        self.evaluate.side_effect = RuntimeError("provider down")
        self.record.side_effect = RuntimeError("db down")
        self.assertEqual(await _run_evaluators("r1", "a", "v", "o", None), 0)


class TestRetry(_Worker):
    async def _poll(self, due, runs=()):
        with (
            patch(_W + "claim_due_evaluations", AsyncMock(return_value=due)),
            patch(_W + "fetch_unevaluated_runs", AsyncMock(return_value=list(runs))),
        ):
            return await poll_once()

    async def test_a_retry_that_succeeds_writes_the_signal_and_clears_the_row(self):
        """Runs with no new work in the poll, too: an outage often ends quietly."""
        self.assertEqual(await self._poll([_row()]), (0, 0, 1))
        self.clear.assert_awaited_once_with("o", "r1", "HALLUCINATION")

    async def test_the_row_is_cleared_even_if_the_write_then_fails(self):
        self.write.side_effect = RuntimeError("db down")
        await self._poll([_row()])
        self.clear.assert_awaited_once()

    async def test_a_retry_that_fails_keeps_the_row(self):
        self.evaluate.side_effect = RuntimeError("still down")
        await self._poll([_row(attempts=MAX_EVALUATION_ATTEMPTS)])
        self.clear.assert_not_awaited()
        self.record.assert_awaited_once()

    async def test_only_the_failed_evaluator_runs_again(self):
        other = MagicMock()
        with patch(
            _W + "_evaluators",
            {"HALLUCINATION": MagicMock(evaluate=self.evaluate), "TASK_COMPLETION": other},
        ):
            await self._poll([_row()])
        other.evaluate.assert_not_called()

    async def test_one_broken_row_does_not_cost_the_others_their_retry(self):
        self.clear.side_effect = [RuntimeError("db"), None]
        due = [_row(), _row(run_id="r2")]
        self.assertEqual(await self._poll(due), (0, 0, 1))

    async def test_new_runs_do_not_wait_for_retries(self):
        new_run_done = asyncio.Event()

        async def retry(*a, **k):
            await asyncio.wait_for(new_run_done.wait(), 5)
            return 1

        async def process(*a):
            new_run_done.set()
            return True, 1

        run = {"run_id": "new", "agent_id": "a", "agent_version": "v", "org_id": "o"}
        with patch(_W + "_run_evaluators", retry), patch(_W + "process_run", process):
            self.assertEqual(await self._poll([_row()], [run]), (1, 1, 2))

    async def test_a_broken_queue_does_not_stop_new_runs(self):
        run = {"run_id": "new", "agent_id": "a", "agent_version": "v", "org_id": "o"}
        with (
            patch(_W + "claim_due_evaluations", AsyncMock(side_effect=RuntimeError("db"))),
            patch(_W + "fetch_unevaluated_runs", AsyncMock(return_value=[run])),
            patch(_W + "process_run", AsyncMock(return_value=(True, 1))),
        ):
            self.assertEqual(await poll_once(), (1, 1, 1))


@unittest.skipUnless(DSN, "DUNETRACE_TEST_PG_DSN not set")
class TestQueueOnPostgres(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        import asyncpg

        self.pool = await asyncpg.create_pool(DSN)
        saved, db._pool = db._pool, self.pool
        self.addCleanup(setattr, db, "_pool", saved)
        with patch.object(db.settings, "DATABASE_URL", DSN):
            await db.ensure_semantic_schema()
        await self.pool.execute("DELETE FROM semantic_evaluation_failures")
        self.org = f"org-{uuid.uuid4()}"

    async def asyncTearDown(self):
        await self.pool.close()

    async def _fail(self, error="boom"):
        await db.record_evaluation_failure(self.org, "r1", "a", "v", "HALLUCINATION", error)

    async def _make_due(self):
        await self.pool.execute("UPDATE semantic_evaluation_failures SET next_attempt_at = NOW()")

    async def _state(self):
        return dict(
            await self.pool.fetchrow(
                "SELECT attempts, last_error, "
                "EXTRACT(EPOCH FROM next_attempt_at - NOW())::int AS wait "
                "FROM semantic_evaluation_failures"
            )
        )

    async def test_backoff_then_exhaustion(self):
        await self._fail()
        self.assertEqual(await db.claim_due_evaluations(10), [])
        waits = [(await self._state())["wait"]]
        attempts = []
        for _ in range(MAX_EVALUATION_ATTEMPTS + 2):
            await self._make_due()
            for row in await db.claim_due_evaluations(10):
                attempts.append(row["attempts"])
                waits.append((await self._state())["wait"])
                await self._fail(f"attempt {row['attempts']}")
        self.assertEqual(attempts, [2, 3, 4])
        for wait, expected in zip(waits, (300, 1800, 10_800)):
            self.assertAlmostEqual(wait, expected, delta=5)
        self.assertEqual((await self._state())["last_error"], "attempt 4")

    async def test_a_claimed_row_is_not_claimed_twice(self):
        await self._fail()
        await self._make_due()
        self.assertEqual(len(await db.claim_due_evaluations(10)), 1)
        self.assertEqual(await db.claim_due_evaluations(10), [])

    async def test_clear(self):
        await self._fail()
        await db.clear_evaluation_failure(self.org, "r1", "HALLUCINATION")
        self.assertEqual(
            await self.pool.fetchval("SELECT COUNT(*) FROM semantic_evaluation_failures"), 0
        )


if __name__ == "__main__":
    unittest.main()
