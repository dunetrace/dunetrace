"""
A policy's mode has to survive every hop: create, update, re-sign.

Dry run shipped with the SDK half and the dashboard card, but the API dropped
`mode` on create (the route validated it, then never passed it on), dropped it
on update (it was not in update_policy's column list, so "Promote to
enforcing" returned 200 and changed nothing), and re-signed every update at the
default mode, so an edited dry-run policy carried a v1/v2 signature that the
SDK rejects. A fresh install could not produce one dry-run verdict.

Run:
    PYTHONPATH=packages/schemas-py:packages/sdk-py:services/explainer:services/api \
      python -m pytest services/api/tests/test_policy_mode.py -v
"""

from __future__ import annotations

import time
import unittest
from contextlib import ExitStack
from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient

import api_svc.db.queries as q
from api_svc.config import settings
from api_svc.main import create_app
from dunetrace.policies import _verify_policy_signature
from dunetrace_schemas.scopes import ADMIN

SECRET = "test-signing-secret-mode"  # gitleaks:allow  (fake HMAC key for tests)

_COND = {"trigger": "tool_call_count", "operator": "gt", "value": 5}
_ACTION = {"type": "stop"}

_BODY = {
    "name": "cap-tools",
    "agent_id": "billing",
    "condition": _COND,
    "action": _ACTION,
    "mode": "dry_run",
}


def _row(**over):
    now = time.time()
    r = {
        "id": 12,
        "org_id": "org-1",
        "name": "cap-tools",
        "agent_id": "billing",
        "condition": dict(_COND),
        "action": dict(_ACTION),
        "priority": 100,
        "enabled": True,
        "signature": "",
        "sig_version": 1,
        "mode": "dry_run",
        "created_at": now,
        "updated_at": now,
    }
    r.update(over)
    return r


# ── Routes: the body's mode reaches the store ──────────────────────────────────


class _AdminClient(unittest.TestCase):
    def setUp(self):
        self._stack = ExitStack()
        self._stack.enter_context(patch.object(settings, "AUTH_MODE", "prod"))
        self._stack.enter_context(patch.object(settings, "INTERNAL_TOKEN", ""))
        self._stack.enter_context(
            patch(
                "api_svc.auth.verify_api_key_with_scopes",
                AsyncMock(return_value=("org-1", (ADMIN,))),
            )
        )
        self._stack.enter_context(patch("api_svc.routers.policies.log_policy_audit", AsyncMock()))
        # No `with`: the lifespan (DB pool) must not run.
        self.client = TestClient(create_app())

    def tearDown(self):
        self._stack.close()

    def _call(self, method, path, body=None):
        return self.client.request(
            method, path, json=body, headers={"Authorization": "Bearer dt_live_test"}
        )


class TestCreateCarriesMode(_AdminClient):
    def test_dry_run_reaches_the_store(self):
        with patch(
            "api_svc.routers.policies.create_policy", AsyncMock(return_value=_row())
        ) as create:
            r = self._call("POST", "/v1/policies", _BODY)
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(create.call_args.kwargs["mode"], "dry_run")

    def test_omitted_mode_is_enforcing(self):
        body = {k: v for k, v in _BODY.items() if k != "mode"}
        with patch(
            "api_svc.routers.policies.create_policy",
            AsyncMock(return_value=_row(mode="enforcing")),
        ) as create:
            r = self._call("POST", "/v1/policies", body)
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(create.call_args.kwargs["mode"], "enforcing")

    def test_unknown_mode_is_refused_before_the_store(self):
        with patch("api_svc.routers.policies.create_policy", AsyncMock()) as create:
            r = self._call("POST", "/v1/policies", {**_BODY, "mode": "dryrun"})
        self.assertEqual(r.status_code, 422, r.text)
        self.assertIn("dryrun", r.json()["detail"])
        create.assert_not_awaited()


class TestUpdateCarriesMode(_AdminClient):
    def test_promotion_reaches_the_store(self):
        with (
            patch("api_svc.routers.policies.get_policy_by_id", AsyncMock(return_value=_row())),
            patch(
                "api_svc.routers.policies.update_policy",
                AsyncMock(return_value=_row(mode="enforcing")),
            ) as update,
        ):
            r = self._call("PUT", "/v1/policies/12", {"mode": "enforcing"})
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(update.call_args.args[2], {"mode": "enforcing"})


# ── Queries: mode is written, and every signature covers it ────────────────────


class _Tx:
    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False


class _Conn:
    """Answers the policy writes the way Postgres would, from one held row."""

    def __init__(self, row):
        self.row = row
        self.sql: list = []

    def transaction(self):
        return _Tx()

    async def fetchrow(self, sql, *args):
        self.sql.append((sql, args))
        if sql.startswith("UPDATE policies SET signature"):
            self.row = {**self.row, "signature": args[0], "sig_version": args[1]}
        elif sql.lstrip().startswith("INSERT INTO policies"):
            # (name, agent_id, condition, action, priority, enabled, org_id, mode)
            self.row = {**self.row, "name": args[0], "mode": args[7]}
        elif sql.startswith("UPDATE policies SET") and "mode = $" in sql:
            self.row = {**self.row, "mode": args[0]}
        return self.row


class _Acquire:
    def __init__(self, conn):
        self._conn = conn

    async def __aenter__(self):
        return self._conn

    async def __aexit__(self, *exc):
        return False


class _Pool:
    def __init__(self, conn):
        self._conn = conn

    def acquire(self):
        return _Acquire(self._conn)


class _QueryTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self._stack = ExitStack()
        self._stack.enter_context(patch.object(q.settings, "POLICY_SIGNING_SECRET", SECRET))
        self._orig_pool = q._pool

    def tearDown(self):
        q._pool = self._orig_pool
        self._stack.close()

    def _use(self, row):
        conn = _Conn(row)
        q._pool = _Pool(conn)
        return conn


class TestCreatePolicyQuery(_QueryTest):
    async def test_dry_run_is_stored_and_signed_at_v3(self):
        conn = self._use(_row())
        out = await q.create_policy(
            "org-1", "cap-tools", "billing", dict(_COND), dict(_ACTION), mode="dry_run"
        )
        insert_args = conn.sql[0][1]
        self.assertEqual(insert_args[7], "dry_run")
        self.assertEqual(out["mode"], "dry_run")
        self.assertEqual(out["sig_version"], 3)
        self.assertTrue(_verify_policy_signature(out, SECRET))


class TestUpdatePolicyQuery(_QueryTest):
    async def test_mode_is_a_writable_column(self):
        conn = self._use(_row())
        out = await q.update_policy("org-1", 12, {"mode": "enforcing"})
        sql, args = conn.sql[0]
        self.assertIn("mode = $1", sql)
        self.assertEqual(args[0], "enforcing")
        self.assertEqual(out["mode"], "enforcing")

    async def test_promotion_resigns_at_the_lowest_version_and_verifies(self):
        self._use(_row())
        out = await q.update_policy("org-1", 12, {"mode": "enforcing"})
        self.assertEqual(out["sig_version"], 1)
        self.assertTrue(_verify_policy_signature(out, SECRET))

    async def test_editing_a_dry_run_policy_keeps_its_signature_valid(self):
        """A toggle or rename of a dry-run policy re-signs it. Signing at the
        default mode produced a v1 signature that the SDK rejects outright for
        a policy declaring dry_run."""
        self._use(_row(mode="dry_run"))
        out = await q.update_policy("org-1", 12, {"enabled": False})
        self.assertEqual(out["mode"], "dry_run")
        self.assertEqual(out["sig_version"], 3)
        self.assertTrue(_verify_policy_signature(out, SECRET))


if __name__ == "__main__":
    unittest.main()
