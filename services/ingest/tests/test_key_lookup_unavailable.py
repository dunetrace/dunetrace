"""
An API key that could not be checked is not an invalid key.

org_id_for_key() used to return None both for "no active key matches" and for
"the database could not be asked", so a Postgres outage turned every valid key
into a 401. Both SDKs treat 401 as permanent and drop the batch. These tests pin
the distinction at the HTTP boundary: 503 + Retry-After when the lookup did not
run, 401 only when it did (or when no credential was presented at all).

They use the real org_id_for_key over a fake pool; nothing needs Postgres. The
same behaviour against a real server is scripts/verify_auth_outage.py.

Run:
    PYTHONPATH=packages/sdk-py:packages/schemas-py:services/ingest \
      python -m pytest services/ingest/tests/test_key_lookup_unavailable.py -v
"""

from __future__ import annotations

import asyncio
import logging
import os
import sys
from unittest.mock import AsyncMock, MagicMock

import pytest
from httpx import ASGITransport, AsyncClient

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from test_ingest import make_batch
from test_otlp_auth import _otlp_body

pytestmark = pytest.mark.asyncio

# Synthetic. Every one of these must stay out of logs and response bodies.
_KEY = "dt_synthetic_valid_key_for_host58"
_DSN = "postgresql://svc_user:synthetic-pw@db-host-7.internal:5432/dunetrace"
_DRIVER_TEXT = f"could not connect to {_DSN} while binding param={_KEY!r}"


class _Pool:
    """acquire() / fetchrow() stand-in. `on_acquire` and `on_fetch` are an
    exception to raise; `row` is what a completed lookup returns."""

    def __init__(self, *, row=None, on_acquire=None, on_fetch=None):
        self.row, self.on_acquire, self.on_fetch = row, on_acquire, on_fetch
        self.lookups = 0

    def acquire(self, **_kwargs):
        pool = self

        class _Ctx:
            async def __aenter__(self):
                pool.lookups += 1
                if pool.on_acquire is not None:
                    raise pool.on_acquire
                return self

            async def __aexit__(self, *exc):
                return False

            async def fetchrow(self, _query, *_args, **_kwargs):
                if pool.on_fetch is not None:
                    raise pool.on_fetch
                return pool.row

        return _Ctx()


def _outages() -> dict:
    return {
        "missing pool": None,
        "connection refused": _Pool(on_acquire=ConnectionRefusedError(_DRIVER_TEXT)),
        "connection lost mid-query": _Pool(on_fetch=ConnectionResetError(_DRIVER_TEXT)),
        "acquire timeout": _Pool(on_acquire=asyncio.TimeoutError(_DRIVER_TEXT)),
        "query timeout": _Pool(on_fetch=asyncio.TimeoutError(_DRIVER_TEXT)),
        "driver error": _Pool(on_fetch=RuntimeError(_DRIVER_TEXT)),
    }


@pytest.fixture(params=list(_outages()))
def outage(request, monkeypatch):
    pool = _outages()[request.param]
    monkeypatch.setattr("ingest_svc.db.postgres._pool", pool)
    return pool


@pytest.fixture
def writes(monkeypatch):
    """Every write a rejected request could have reached."""
    mocks = {
        "insert_events": AsyncMock(side_effect=lambda events, batch_id, org_id: len(events)),
        "insert_policy_evaluations": AsyncMock(return_value=0),
    }
    for name, mock in mocks.items():
        monkeypatch.setattr(f"ingest_svc.db.postgres.{name}", mock)
    deploy = AsyncMock(return_value=1)
    monkeypatch.setattr("ingest_svc.routers.ingest.insert_deploy_event", deploy)
    otlp = AsyncMock()
    monkeypatch.setattr("ingest_svc.routers.otlp._persist_otlp", otlp)
    return [*mocks.values(), deploy, otlp]


@pytest.fixture
async def client(monkeypatch, writes):
    from ingest_svc.config import settings
    from ingest_svc.main import create_app
    from ingest_svc.rate_limiter import RateLimiter
    from ingest_svc.routers import otlp

    monkeypatch.setattr(settings, "AUTH_MODE", "prod")
    monkeypatch.setattr(settings, "INTERNAL_TOKEN", "")
    # A fresh limiter: these tests share a key, and must not share its budget.
    monkeypatch.setattr("ingest_svc.rate_limiter._limiter", RateLimiter())
    otlp._enable_cache.clear()
    transport = ASGITransport(app=create_app())
    async with AsyncClient(transport=transport, base_url="http://test") as c:
        yield c


_BEARER = {"Authorization": f"Bearer {_KEY}"}


def _requests(key: str = _KEY) -> dict:
    """Every ingest route that authenticates with an API key."""
    bearer = {"Authorization": f"Bearer {key}"}
    resource_key = [{"key": "dunetrace.api_key", "value": {"stringValue": key}}]
    return {
        "ingest": ("POST", "/v1/ingest", {"json": make_batch(api_key=key)}),
        "deploy": (
            "POST",
            "/v1/deploy",
            {"json": {"api_key": key, "agent_id": "a", "version": "v1"}},
        ),
        "policies": ("GET", "/v1/policies?agent_id=a", {"headers": bearer}),
        "detector-config": ("GET", "/v1/detector-config?agent_id=a", {"headers": bearer}),
        "otlp header key": (
            "POST",
            "/v1/otlp/traces",
            {"json": _otlp_body(), "headers": bearer},
        ),
        "otlp resource key": ("POST", "/v1/otlp/traces", {"json": _otlp_body(resource_key)}),
    }


_ROUTES = list(_requests())


async def _send(client, route: str, key: str = _KEY):
    method, url, kwargs = _requests(key)[route]
    return await client.request(method, url, **kwargs)


# ── The lookup could not run: 503, nothing authorized, nothing written ─────────


class TestUnavailableIs503:
    @pytest.mark.parametrize("route", _ROUTES)
    async def test_every_authenticated_route(self, client, outage, writes, route):
        r = await _send(client, route)

        assert r.status_code == 503, r.text
        assert r.headers["Retry-After"] == "5"  # the persist path's convention
        for write in writes:
            write.assert_not_awaited()

    @pytest.mark.parametrize("route", _ROUTES)
    async def test_nothing_sensitive_in_the_response_or_logs(self, client, outage, caplog, route):
        with caplog.at_level(logging.DEBUG):
            r = await _send(client, route)

        logged = "\n".join(
            rec.getMessage() + (rec.exc_text or "") + str(rec.exc_info or "")
            for rec in caplog.records
        )
        for text in (r.text, logged):
            for secret in (_KEY, _DSN, "synthetic-pw", "db-host-7", "could not connect"):
                assert secret not in text
        assert "Error" not in r.text and "Invalid" not in r.text

    async def test_the_operator_log_names_the_failure_type(self, client, monkeypatch, caplog):
        monkeypatch.setattr(
            "ingest_svc.db.postgres._pool",
            _Pool(on_acquire=ConnectionRefusedError(_DRIVER_TEXT)),
        )
        with caplog.at_level(logging.ERROR, logger="dunetrace.ingest.db"):
            await _send(client, "ingest")
        assert "ConnectionRefusedError" in caplog.text

    async def test_an_otlp_outage_is_not_counted_as_an_auth_failure(
        self, client, outage, monkeypatch
    ):
        """auth_failures climbing tells an operator the key is wrong."""
        stats = MagicMock()
        monkeypatch.setattr("ingest_svc.routers.otlp.get_otel_stats", lambda: stats)
        assert (await _send(client, "otlp header key")).status_code == 503
        stats.record_auth_failure.assert_not_called()


# ── The lookup ran, or was never needed: unchanged ─────────────────────────────


class TestCompletedLookups:
    @pytest.mark.parametrize("route", _ROUTES)
    async def test_no_matching_active_key_is_401(self, client, monkeypatch, writes, route):
        # Unknown and inactive keys are the same result: the query filters on
        # active = TRUE, so both come back as no row.
        monkeypatch.setattr("ingest_svc.db.postgres._pool", _Pool(row=None))
        r = await _send(client, route)
        assert r.status_code == 401
        assert "Retry-After" not in r.headers
        for write in writes:
            write.assert_not_awaited()

    async def test_valid_key_is_202(self, client, monkeypatch, writes):
        monkeypatch.setattr("ingest_svc.db.postgres._pool", _Pool(row={"org_id": "org-1"}))
        r = await _send(client, "ingest")
        assert r.status_code == 202
        assert writes[0].await_args.args[2] == "org-1"

    @pytest.mark.parametrize("route", _ROUTES)
    async def test_a_missing_credential_is_401_even_during_an_outage(self, client, outage, route):
        """Nothing to look up, so nothing to retry."""
        assert (await _send(client, route, key="")).status_code == 401

    async def test_a_key_that_cannot_be_encoded_is_invalid_not_unavailable(self, monkeypatch):
        """A lone surrogate survives JSON decoding but has no UTF-8 form. It
        can never match, so a 503 would have the sender retry it forever."""
        from ingest_svc.db.postgres import org_id_for_key

        monkeypatch.setattr("ingest_svc.db.postgres.settings.AUTH_MODE", "prod")
        monkeypatch.setattr("ingest_svc.db.postgres._pool", _Pool(row={"org_id": "org-1"}))
        assert await org_id_for_key("dt_\ud800") is None

    async def test_trusted_gateway_requests_never_look_up_a_key(self, client, outage, monkeypatch):
        from ingest_svc.config import settings

        monkeypatch.setattr(settings, "INTERNAL_TOKEN", "synthetic-internal-token")
        r = await client.post(
            "/v1/ingest",
            json=make_batch(api_key=_KEY),
            headers={"x-internal-token": "synthetic-internal-token", "x-org-id": "org-gw"},
        )
        assert r.status_code == 202

    @pytest.mark.parametrize("key", ["", "dt_dev_anything"])
    async def test_dev_mode_needs_no_database(self, client, outage, monkeypatch, key):
        from ingest_svc.config import settings

        monkeypatch.setattr(settings, "AUTH_MODE", "dev")
        assert (await _send(client, "ingest", key=key)).status_code == 202


# ── The middleware lookup is context, never a decision ─────────────────────────


class TestMiddlewareLookupIsNotAuthoritative:
    async def test_middleware_outage_then_recovery_is_202(self, client, monkeypatch):
        from dunetrace_schemas.keys import KeyLookupUnavailable

        monkeypatch.setattr(
            "ingest_svc.main.org_id_for_key", AsyncMock(side_effect=KeyLookupUnavailable())
        )
        monkeypatch.setattr("ingest_svc.db.postgres._pool", _Pool(row={"org_id": "org-1"}))
        assert (await _send(client, "ingest")).status_code == 202

    async def test_middleware_success_does_not_authorize_the_route(
        self, client, monkeypatch, writes
    ):
        monkeypatch.setattr("ingest_svc.main.org_id_for_key", AsyncMock(return_value="org-1"))
        monkeypatch.setattr("ingest_svc.db.postgres._pool", None)
        assert (await _send(client, "ingest")).status_code == 503
        writes[0].assert_not_awaited()


# ── A hung database must not hold the request open ─────────────────────────────


class TestLookupsAreBounded:
    async def test_key_lookup_passes_a_deadline_to_acquire_and_query(self, monkeypatch):
        """acquire(timeout=) is the one that matters: asyncpg reuses it for the
        release, which otherwise waits forever on a server that went silent."""
        from dunetrace_schemas.keys import KEY_LOOKUP_TIMEOUT_S
        from ingest_svc.db import postgres
        from ingest_svc.rate_limiter import RateLimiter

        conn = MagicMock()
        conn.fetchrow = AsyncMock(return_value=None)
        pool = MagicMock()
        pool.acquire.return_value.__aenter__ = AsyncMock(return_value=conn)
        pool.acquire.return_value.__aexit__ = AsyncMock(return_value=False)
        monkeypatch.setattr(postgres, "_pool", pool)
        monkeypatch.setattr(postgres.settings, "AUTH_MODE", "prod")

        # Everything that queries on the way to an auth decision.
        await postgres.org_id_for_key(_KEY)
        await postgres.get_agent_quota_by_key(_KEY, "a")
        await RateLimiter()._get_rpm(_KEY)

        assert pool.acquire.call_count == conn.fetchrow.await_count == 3
        for call in [*pool.acquire.call_args_list, *conn.fetchrow.await_args_list]:
            assert call.kwargs["timeout"] == KEY_LOOKUP_TIMEOUT_S
