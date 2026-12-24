"""
An API key that could not be checked is not an invalid key — Customer API side.

A missing pool used to read as "Invalid or inactive API key" (401), and a driver
error escaped as an unhandled 500 whose traceback carries the driver's own text.
Both are now 503 + Retry-After. See services/ingest/tests/ for the ingest half.

Run:
    PYTHONPATH=packages/schemas-py:packages/sdk-py:services/explainer:services/api \
      python -m pytest services/api/tests/test_key_lookup_unavailable.py -v
"""

from __future__ import annotations

import asyncio
import logging
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

from fastapi.testclient import TestClient

from api_svc.config import settings
from api_svc.db import queries
from api_svc.main import create_app

_KEY = "dt_synthetic_valid_key_for_host58"
_DSN = "postgresql://svc_user:synthetic-pw@db-host-7.internal:5432/dunetrace"
_DRIVER_TEXT = f"could not connect to {_DSN} while binding param={_KEY!r}"
_HEADERS = {"Authorization": f"Bearer {_KEY}"}


def _pool(*, row=None, on_acquire=None, on_fetch=None):
    conn = MagicMock()
    conn.fetchrow = AsyncMock(return_value=row, side_effect=on_fetch)
    pool = MagicMock()
    pool.conn = conn
    pool.acquire.return_value.__aenter__ = AsyncMock(return_value=conn, side_effect=on_acquire)
    pool.acquire.return_value.__aexit__ = AsyncMock(return_value=False)
    return pool


def _outages():
    return {
        "missing pool": None,
        "connection refused": _pool(on_acquire=ConnectionRefusedError(_DRIVER_TEXT)),
        "connection lost mid-query": _pool(on_fetch=ConnectionResetError(_DRIVER_TEXT)),
        "acquire timeout": _pool(on_acquire=asyncio.TimeoutError(_DRIVER_TEXT)),
        "query timeout": _pool(on_fetch=asyncio.TimeoutError(_DRIVER_TEXT)),
    }


class _ProdClient(unittest.TestCase):
    def setUp(self):
        for name, value in (("AUTH_MODE", "prod"), ("INTERNAL_TOKEN", "")):
            p = patch.object(settings, name, value)
            p.start()
            self.addCleanup(p.stop)
        # What a real client sees: an unhandled exception is a 500, not a raise.
        self.client = TestClient(create_app(), raise_server_exceptions=False)


class TestUnavailableIs503(_ProdClient):
    def test_org_and_scope_guarded_routes(self):
        list_keys = AsyncMock(return_value=[])
        for name, pool in _outages().items():
            for path in ("/v1/agents", "/v1/keys"):  # require_org / require_scope("admin")
                with (
                    self.subTest(outage=name, path=path),
                    patch.object(queries, "_pool", pool),
                    patch("api_svc.db.queries.list_api_keys", list_keys),
                ):
                    r = self.client.get(path, headers=_HEADERS)
                    self.assertEqual(r.status_code, 503)
                    self.assertEqual(r.headers.get("Retry-After"), "5")
        list_keys.assert_not_awaited()

    def test_nothing_sensitive_in_the_response_or_logs(self):
        for name, pool in _outages().items():
            with self.subTest(outage=name), patch.object(queries, "_pool", pool):
                with self.assertLogs(level=logging.DEBUG) as captured:
                    r = self.client.get("/v1/agents", headers=_HEADERS)
                logged = "\n".join(captured.output)
                for text in (r.text, logged):
                    for secret in (_KEY, _DSN, "synthetic-pw", "db-host-7", "could not connect"):
                        self.assertNotIn(secret, text)

    def test_the_raised_error_does_not_carry_the_driver_exception(self):
        """`raise ... from None`: a chained cause would print the driver's text
        in any traceback this ever ends up in."""
        from dunetrace_schemas.keys import KeyLookupUnavailable

        with patch.object(queries, "_pool", _pool(on_acquire=OSError(_DRIVER_TEXT))):
            with self.assertRaises(KeyLookupUnavailable) as ctx:
                asyncio.run(queries.verify_api_key_with_scopes(_KEY))
        self.assertIsNone(ctx.exception.__cause__)
        self.assertTrue(ctx.exception.__suppress_context__)


class TestCompletedLookups(_ProdClient):
    def test_no_matching_active_key_is_401(self):
        with patch.object(queries, "_pool", _pool(row=None)):
            r = self.client.get("/v1/agents", headers=_HEADERS)
        self.assertEqual(r.status_code, 401)
        self.assertNotIn("Retry-After", r.headers)

    def test_missing_header_is_401_even_during_an_outage(self):
        with patch.object(queries, "_pool", None):
            self.assertEqual(self.client.get("/v1/agents").status_code, 401)

    def test_insufficient_scope_is_403(self):
        row = {"org_id": "org-1", "scopes": ["ingest"]}
        with patch.object(queries, "_pool", _pool(row=row)):
            r = self.client.get("/v1/keys", headers=_HEADERS)
        self.assertEqual(r.status_code, 403)

    def test_the_caller_is_still_resolved_once_per_request(self):
        pool = _pool(row={"org_id": "org-1", "scopes": ["admin"]})
        with (
            patch.object(queries, "_pool", pool),
            patch("api_svc.db.queries.list_api_keys", AsyncMock(return_value=[])),
        ):
            r = self.client.get("/v1/keys", headers=_HEADERS)
        self.assertEqual(r.status_code, 200)
        self.assertEqual(pool.conn.fetchrow.await_count, 1)

    def test_trusted_and_dev_requests_never_look_up_a_key(self):
        with patch.object(queries, "_pool", None):
            with patch.object(settings, "INTERNAL_TOKEN", "synthetic-internal-token"):
                headers = {"x-internal-token": "synthetic-internal-token", "x-org-id": "org-gw"}
                self.assertEqual(self.client.get("/v1/agents", headers=headers).status_code, 200)
            with patch.object(settings, "AUTH_MODE", "dev"):
                self.assertEqual(self.client.get("/v1/agents").status_code, 200)

    def test_the_lookup_is_bounded(self):
        from dunetrace_schemas.keys import KEY_LOOKUP_TIMEOUT_S

        pool = _pool(row=None)
        with patch.object(queries, "_pool", pool):
            asyncio.run(queries.verify_api_key_with_scopes(_KEY))
        self.assertEqual(pool.acquire.call_args.kwargs["timeout"], KEY_LOOKUP_TIMEOUT_S)
        self.assertEqual(pool.conn.fetchrow.await_args.kwargs["timeout"], KEY_LOOKUP_TIMEOUT_S)


if __name__ == "__main__":
    unittest.main()
