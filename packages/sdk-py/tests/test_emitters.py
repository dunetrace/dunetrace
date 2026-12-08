"""
Tests for the BatchingEmitter ABC and its four concrete implementations, plus
Dunetrace's wiring of a custom emitter and the endpoint-resolution fix.

No network required — urllib.request.urlopen is mocked throughout.
Run: python -m unittest tests.test_emitters -v
"""

from __future__ import annotations

import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

from dunetrace.client import Dunetrace, MissingEndpointError
from dunetrace.emitters import (
    USER_AGENT,
    BatchingEmitter,
    ConsoleBatchingEmitter,
    FileBatchingEmitter,
    HttpBatchingEmitter,
    NoopBatchingEmitter,
)
from dunetrace.models import AgentEvent, EventType


def _event(agent_id: str = "agent-1", run_id: str = "run-1") -> AgentEvent:
    return AgentEvent(
        event_type=EventType.RUN_STARTED,
        run_id=run_id,
        agent_id=agent_id,
        agent_version="v1",
        step_index=0,
        payload={"key": "value"},
    )


# ── BatchingEmitter ABC ─────────────────────────────────────────────────────────


class TestBatchingEmitterABC(unittest.TestCase):
    def test_cannot_instantiate_directly(self):
        with self.assertRaises(TypeError):
            BatchingEmitter()  # type: ignore[abstract]

    def test_subclass_without_ship_cannot_instantiate(self):
        class Incomplete(BatchingEmitter):
            pass

        with self.assertRaises(TypeError):
            Incomplete()  # type: ignore[abstract]


# ── HttpBatchingEmitter ──────────────────────────────────────────────────────────


class TestHttpBatchingEmitter(unittest.TestCase):
    def test_ship_success_returns_true(self):
        emitter = HttpBatchingEmitter("http://localhost:8001", api_key="dt_test")
        with patch("urllib.request.urlopen") as mock_urlopen:
            mock_urlopen.return_value.__enter__.return_value.status = 200
            result = emitter.ship([_event()])
        self.assertTrue(result)

    def test_ship_failure_returns_false_not_raise(self):
        emitter = HttpBatchingEmitter("http://localhost:8001")
        with patch("urllib.request.urlopen", side_effect=OSError("network down")):
            result = emitter.ship([_event()])
        self.assertFalse(result)

    def test_ship_sends_expected_headers_and_body(self):
        emitter = HttpBatchingEmitter("http://localhost:8001", api_key="dt_live_abc")
        with patch("urllib.request.urlopen") as mock_urlopen:
            mock_urlopen.return_value.__enter__.return_value.status = 200
            emitter.ship([_event(agent_id="agent-x")])

        req = mock_urlopen.call_args[0][0]
        self.assertEqual(req.full_url, "http://localhost:8001/v1/ingest")
        self.assertEqual(req.get_header("User-agent"), USER_AGENT)
        self.assertEqual(req.get_header("Authorization"), "Bearer dt_live_abc")
        self.assertEqual(req.get_header("X-dunetrace-agent"), "agent-x")
        body = json.loads(req.data)
        self.assertEqual(body["api_key"], "dt_live_abc")
        self.assertEqual(body["agent_id"], "agent-x")
        self.assertEqual(len(body["events"]), 1)

    def test_endpoint_trailing_slash_normalised(self):
        emitter = HttpBatchingEmitter("http://localhost:8001/")
        self.assertEqual(emitter._ingest_url, "http://localhost:8001/v1/ingest")

    def test_no_api_key_sends_no_authorization_header(self):
        emitter = HttpBatchingEmitter("http://localhost:8001")
        with patch("urllib.request.urlopen") as mock_urlopen:
            mock_urlopen.return_value.__enter__.return_value.status = 200
            emitter.ship([_event()])
        req = mock_urlopen.call_args[0][0]
        self.assertIsNone(req.get_header("Authorization"))


# ── NoopBatchingEmitter ──────────────────────────────────────────────────────────


class TestNoopBatchingEmitter(unittest.TestCase):
    def test_ship_always_returns_true(self):
        emitter = NoopBatchingEmitter()
        self.assertTrue(emitter.ship([_event(), _event()]))

    def test_ship_empty_batch_returns_true(self):
        self.assertTrue(NoopBatchingEmitter().ship([]))

    def test_ship_performs_no_network_call(self):
        emitter = NoopBatchingEmitter()
        with patch("urllib.request.urlopen") as mock_urlopen:
            emitter.ship([_event()])
        mock_urlopen.assert_not_called()


# ── ConsoleBatchingEmitter ───────────────────────────────────────────────────────


class TestConsoleBatchingEmitter(unittest.TestCase):
    def test_ship_prints_one_json_line_per_event(self):
        emitter = ConsoleBatchingEmitter()
        buf = io.StringIO()
        with redirect_stdout(buf):
            result = emitter.ship([_event(run_id="r1"), _event(run_id="r2")])
        self.assertTrue(result)
        lines = [l for l in buf.getvalue().splitlines() if l]
        self.assertEqual(len(lines), 2)
        parsed = [json.loads(l) for l in lines]
        self.assertEqual(parsed[0]["run_id"], "r1")
        self.assertEqual(parsed[1]["run_id"], "r2")

    def test_ship_empty_batch_prints_nothing(self):
        emitter = ConsoleBatchingEmitter()
        buf = io.StringIO()
        with redirect_stdout(buf):
            emitter.ship([])
        self.assertEqual(buf.getvalue(), "")


# ── FileBatchingEmitter ──────────────────────────────────────────────────────────


class TestFileBatchingEmitter(unittest.TestCase):
    def setUp(self):
        fd, self.path = tempfile.mkstemp(suffix=".jsonl")
        os.close(fd)

    def tearDown(self):
        if os.path.exists(self.path):
            os.unlink(self.path)

    def test_ship_appends_json_lines(self):
        emitter = FileBatchingEmitter(self.path)
        result = emitter.ship([_event(run_id="r1"), _event(run_id="r2")])
        self.assertTrue(result)
        with open(self.path) as f:
            lines = [l for l in f.read().splitlines() if l]
        self.assertEqual(len(lines), 2)
        self.assertEqual(json.loads(lines[0])["run_id"], "r1")

    def test_ship_appends_across_multiple_calls(self):
        emitter = FileBatchingEmitter(self.path)
        emitter.ship([_event(run_id="r1")])
        emitter.ship([_event(run_id="r2")])
        with open(self.path) as f:
            lines = [l for l in f.read().splitlines() if l]
        self.assertEqual(len(lines), 2)

    def test_ship_to_unwritable_path_returns_false_not_raise(self):
        emitter = FileBatchingEmitter("/nonexistent-dir-xyz/events.jsonl")
        result = emitter.ship([_event()])
        self.assertFalse(result)


# ── Dunetrace(emitter=...) wiring ────────────────────────────────────────────────


class TestDunetraceEmitterWiring(unittest.TestCase):
    def test_default_emitter_is_http(self):
        client = Dunetrace(api_key="dt_test")
        self.assertIsInstance(client._emitter, HttpBatchingEmitter)
        client.shutdown(timeout=1)

    def test_custom_emitter_is_used_instead_of_default(self):
        emitter = NoopBatchingEmitter()
        client = Dunetrace(emitter=emitter)
        self.assertIs(client._emitter, emitter)
        client.shutdown(timeout=1)

    def test_ship_delegates_to_custom_emitter(self):
        shipped = []

        class RecordingEmitter(BatchingEmitter):
            def ship(self, batch):
                shipped.extend(batch)
                return True

        client = Dunetrace(emitter=RecordingEmitter())
        result = client._ship([_event()])
        self.assertTrue(result)
        self.assertEqual(len(shipped), 1)
        client.shutdown(timeout=1)

    def test_noop_emitter_disables_http_shipping_end_to_end(self):
        """The documented way to run without a backend — no network call is ever
        made. With no endpoint there is nothing to fetch policies from either."""
        with patch.dict(os.environ, {"DUNETRACE_ENDPOINT": "", "DUNETRACE_DSN": ""}):
            client = Dunetrace(emitter=NoopBatchingEmitter())
        with patch("urllib.request.urlopen") as mock_urlopen:
            with client.run("agent-1") as run:
                run.tool_called("search", {"q": "x"})
            client.flush(block=True, timeout=2)
        mock_urlopen.assert_not_called()
        client.shutdown(timeout=1)


# ── endpoint resolution: no default, fail loudly ────────────────────────────


_NO_ENDPOINT_ENV = {"DUNETRACE_ENDPOINT": "", "DUNETRACE_DSN": ""}


class TestEndpointResolution(unittest.TestCase):
    """There is no default endpoint. The SDK used to fall back to
    http://localhost:8001, so a pip install with no backend running shipped
    into nothing and the agent ran on as if observed."""

    def test_unconfigured_client_raises_naming_the_fix(self):
        with patch.dict(os.environ, _NO_ENDPOINT_ENV):
            with self.assertRaises(MissingEndpointError) as cm:
                Dunetrace(api_key="dt_test")
        msg = str(cm.exception)
        # Every way out is named: the env var, the argument, how to start a
        # backend from a bare pip install, and how to run without one.
        self.assertIn("DUNETRACE_ENDPOINT=http://localhost:8001", msg)
        self.assertIn('Dunetrace(endpoint="http://localhost:8001")', msg)
        self.assertIn("git clone https://github.com/dunetrace/dunetrace", msg)
        self.assertIn("docker compose -f docker-compose.ghcr.yml up -d", msg)
        self.assertIn("emitter=NoopBatchingEmitter()", msg)

    def test_error_is_a_value_error(self):
        # Callers that already guard construction with `except ValueError`
        # keep working.
        self.assertTrue(issubclass(MissingEndpointError, ValueError))

    def test_explicit_empty_endpoint_raises_and_does_not_fall_through_to_env(self):
        with patch.dict(os.environ, {"DUNETRACE_ENDPOINT": "http://from-env:8001"}):
            for empty in ("", "   "):
                with self.assertRaises(MissingEndpointError):
                    Dunetrace(endpoint=empty, api_key="dt_test")

    def test_env_endpoint_used(self):
        with patch.dict(os.environ, {"DUNETRACE_ENDPOINT": "http://from-env:8001/"}):
            client = Dunetrace(api_key="dt_test")
        self.assertEqual(client._emitter._ingest_url, "http://from-env:8001/v1/ingest")
        client.shutdown(timeout=1)

    def test_explicit_endpoint_used_verbatim(self):
        client = Dunetrace(endpoint="http://example.com:9000", api_key="dt_test")
        self.assertEqual(client._emitter._ingest_url, "http://example.com:9000/v1/ingest")
        client.shutdown(timeout=1)

    def test_custom_emitter_needs_no_endpoint_and_remote_calls_go_quiet(self):
        """emitter= is the supported way to run without a backend. With no
        endpoint, the calls that would need one — remote policy and detector
        config fetches, deploy markers — make no request."""
        with patch.dict(os.environ, _NO_ENDPOINT_ENV):
            client = Dunetrace(emitter=NoopBatchingEmitter(), api_key="dt_test")
        try:
            self.assertEqual(client._ingest_url, "")
            with patch("urllib.request.urlopen") as mock_urlopen:
                with client.run("agent-x") as run:
                    run.final_answer()
                client._fetch_policies("agent-x")
                with self.assertLogs("dunetrace", level="WARNING") as logs:
                    client.mark_deploy("agent-x", version="v1")
                client.flush(block=True, timeout=2)
            mock_urlopen.assert_not_called()
            self.assertIn("no ingest endpoint configured", "\n".join(logs.output))
        finally:
            client.shutdown(timeout=1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
