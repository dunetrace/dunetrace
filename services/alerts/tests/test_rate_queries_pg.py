"""
The alert-rate and weekly-digest queries, run against a real Postgres.

Every other test in this suite mocks the DB, which is how two bugs lived here:
an inner join that made every rate 100% (so every alert read "systemic"), and
digest joins on a bare run_id that counted another tenant's signals.

Skipped unless DUNETRACE_TEST_PG_DSN names a throwaway database — it writes
rows. CI's "Schema boot order (real Postgres)" job sets it. Locally:

    docker run -d --rm -p 127.0.0.1:55432:5432 -e POSTGRES_PASSWORD=x postgres:16-alpine
    DUNETRACE_TEST_PG_DSN=postgresql://postgres:x@127.0.0.1:55432/postgres \
      make test-alerts
"""

from __future__ import annotations

import os
import re
import unittest
import uuid
from pathlib import Path

import alerts_svc.db as db

DSN = os.getenv("DUNETRACE_TEST_PG_DSN", "")


class TestJoinsAreOrgScoped(unittest.TestCase):
    """Runs everywhere: run_id is caller-supplied, so two orgs can share one."""

    def test_every_signal_join_names_org_id(self):
        source = Path(db.__file__).read_text(encoding="utf-8")
        joins = re.findall(
            r"JOIN failure_signals fs\s+ON (.*?)(?:WHERE|JOIN|GROUP BY)", source, re.S
        )
        self.assertGreaterEqual(len(joins), 6)
        unscoped = [" ".join(j.split()) for j in joins if "org_id" not in j]
        self.assertEqual(unscoped, [])


@unittest.skipUnless(DSN, "DUNETRACE_TEST_PG_DSN not set")
class TestAgainstPostgres(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        import asyncpg

        from dunetrace_schemas.migrations import apply_migrations

        self.pool = await asyncpg.create_pool(DSN)
        async with self.pool.acquire() as conn:
            await apply_migrations(conn)
        self._saved, db._pool = db._pool, self.pool
        # Unique orgs, so the test needs no cleanup and tolerates a reused DB.
        self.org, self.other = f"org-{uuid.uuid4()}", f"org-{uuid.uuid4()}"

    async def asyncTearDown(self):
        db._pool = self._saved
        await self.pool.close()

    async def _run(self, org: str, run_id: str, agent: str = "a"):
        await self.pool.execute(
            "INSERT INTO processed_runs (org_id, run_id, agent_id, agent_version, trigger) "
            "VALUES ($1, $2, $3, 'v', 'completed')",
            org,
            run_id,
            agent,
        )

    async def _signal(self, org: str, run_id: str, failure_type: str, agent: str = "a"):
        await self.pool.execute(
            "INSERT INTO failure_signals (org_id, run_id, agent_id, agent_version, failure_type, "
            "severity, step_index, confidence, evidence, detected_at, shadow) "
            "VALUES ($1, $2, $3, 'v', $4, 'HIGH', 1, 0.9, '{}'::jsonb, NOW(), FALSE)",
            org,
            run_id,
            agent,
            failure_type,
        )

    async def test_rate_counts_the_clean_runs(self):
        for i in range(100):
            await self._run(self.org, f"r{i}")
        await self._signal(self.org, "r0", "TOOL_LOOP")
        ctx = await db.fetch_signal_rate_context(self.org, "a", "TOOL_LOOP")
        self.assertEqual(
            ctx, {"total_runs": 100, "affected_runs": 1, "rate": 0.01, "is_systemic": False}
        )

    async def test_a_common_failure_is_systemic(self):
        for i in range(10):
            await self._run(self.org, f"r{i}")
        for i in range(2):
            await self._signal(self.org, f"r{i}", "TOOL_LOOP")
        ctx = await db.fetch_signal_rate_context(self.org, "a", "TOOL_LOOP")
        self.assertEqual((ctx["rate"], ctx["is_systemic"]), (0.2, True))

    async def test_digest_rates_and_threshold(self):
        for i in range(20):
            await self._run(self.org, f"r{i}")
        for i in range(4):
            await self._signal(self.org, f"r{i}", "TOOL_LOOP")
        await self._signal(self.org, "r9", "COST_SPIKE")
        # A second agent: its runs dilute the org-wide rate, not agent a's.
        for i in range(20):
            await self._run(self.org, f"b{i}", agent="b")
        data = await db.fetch_weekly_digest_data(self.org)
        top = {
            f["failure_type"]: (f["affected_runs"], f["total_runs"]) for f in data["top_failures"]
        }
        self.assertEqual(top, {"TOOL_LOOP": (4, 40), "COST_SPIKE": (1, 40)})
        systemic = [
            (
                s["agent_id"],
                s["failure_type"],
                s["affected_runs"],
                s["total_runs"],
                float(s["rate"]),
            )
            for s in data["systemic"]
        ]
        self.assertEqual(systemic, [("a", "TOOL_LOOP", 4, 20, 0.2)])

    async def test_digest_ignores_another_orgs_signals_on_the_same_run_id(self):
        await self._run(self.org, "shared")
        await self._run(self.other, "shared")
        await self._signal(self.other, "shared", "COST_SPIKE")
        data = await db.fetch_weekly_digest_data(self.org)
        self.assertEqual(data["total_signals"], 0)
        self.assertEqual((data["top_failures"], data["top_agents"], data["systemic"]), ([], [], []))


if __name__ == "__main__":
    unittest.main()
