"""
CORS has to allow every method the routes use.

A missing one breaks nothing on the server and no curl: only a browser on
another origin sends the preflight that fails. PUT was missing, so on the
quickstart (dashboard :3000, API :8002) promoting a dry-run policy, editing a
policy and the OTel receiver switch all did nothing.

Run:
    PYTHONPATH=packages/schemas-py:packages/sdk-py:services/explainer:services/api \
      python -m pytest services/api/tests/test_cors.py -v
"""

from __future__ import annotations

import unittest
from unittest.mock import patch

from fastapi.routing import APIRoute
from fastapi.testclient import TestClient

from api_svc.config import settings
from api_svc.main import create_app


def _preflight(app, method: str, origin: str = "http://localhost:3000"):
    return TestClient(app).options(
        "/v1/policies/1",
        headers={
            "Origin": origin,
            "Access-Control-Request-Method": method,
            "Access-Control-Request-Headers": "authorization,content-type",
        },
    )


class TestCors(unittest.TestCase):
    def test_every_method_a_route_uses_passes_the_preflight(self):
        with patch.object(settings, "AUTH_MODE", "dev"):
            app = create_app()
        methods = {m for r in app.routes if isinstance(r, APIRoute) for m in r.methods}
        self.assertIn("PUT", methods)
        blocked = sorted(m for m in methods if _preflight(app, m).status_code != 200)
        self.assertEqual(blocked, [])

    def test_prod_allows_only_configured_origins(self):
        with (
            patch.object(settings, "AUTH_MODE", "prod"),
            patch.object(settings, "CORS_ORIGINS", ["https://dash.example.com"]),
        ):
            app = create_app()
        self.assertEqual(_preflight(app, "PUT", "https://dash.example.com").status_code, 200)
        self.assertEqual(_preflight(app, "PUT", "https://evil.example.com").status_code, 400)

    def test_prod_allows_no_origin_by_default(self):
        with (
            patch.object(settings, "AUTH_MODE", "prod"),
            patch.object(settings, "CORS_ORIGINS", []),
        ):
            app = create_app()
        self.assertEqual(_preflight(app, "GET", "https://dash.example.com").status_code, 400)


if __name__ == "__main__":
    unittest.main()
