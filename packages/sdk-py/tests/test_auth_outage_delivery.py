"""
Delivery across an ingest auth-store outage, over a real local HTTP server.

Ingest answers 503 + Retry-After when it could not check the API key, and 401
only when it checked and found no match. The first must keep the batch, with its
event ids, until the server recovers; the second must not. The server half is
services/ingest/tests/test_key_lookup_unavailable.py.

Run: python -m pytest tests/test_auth_outage_delivery.py -v
"""

from __future__ import annotations

import json
import os
import sqlite3
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer

from dunetrace.emitters import DurableRetryEmitter, HttpBatchingEmitter, ShipOutcome
from dunetrace.models import AgentEvent, EventType


def _batch(run_id: str) -> list:
    return [
        AgentEvent(
            event_type=EventType.RUN_STARTED,
            run_id=run_id,
            agent_id="agent-1",
            agent_version="v1",
            step_index=i,
        )
        for i in range(2)
    ]


class _Ingest:
    """Answers every POST with `status`; records the event ids of each one."""

    def __init__(self) -> None:
        self.status = 202
        self.requests: list = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                outer.requests.append((outer.status, [e["event_id"] for e in body["events"]]))
                self.send_response(outer.status)
                if outer.status == 503:
                    self.send_header("Retry-After", "5")
                self.send_header("Content-Length", "0")
                self.end_headers()

            def log_message(self, *args):
                pass

        self._server = HTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self._server.server_port}"
        threading.Thread(target=self._server.serve_forever, daemon=True).start()

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()


class TestAuthOutageDelivery(unittest.TestCase):
    def setUp(self):
        self.ingest = _Ingest()
        self.addCleanup(self.ingest.close)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.queue_path = os.path.join(tmp.name, "queue.db")

    def _durable(self) -> DurableRetryEmitter:
        inner = HttpBatchingEmitter(self.ingest.url, api_key="dt_synthetic")
        return DurableRetryEmitter(inner, queue_path=self.queue_path)

    def _queued(self) -> int:
        conn = sqlite3.connect(self.queue_path)
        try:
            return conn.execute("SELECT COUNT(*) FROM queue").fetchone()[0]
        finally:
            conn.close()

    def test_503_is_retryable_and_401_is_rejected(self):
        for status, expected in ((503, ShipOutcome.RETRYABLE), (401, ShipOutcome.REJECTED)):
            with self.subTest(status=status):
                self.ingest.status = status
                emitter = HttpBatchingEmitter(self.ingest.url, api_key="dt_synthetic")
                self.assertIs(emitter.ship(_batch("r")), expected)
                self.assertEqual(emitter.pending_events, 2 if status == 503 else 0)

    def test_batch_survives_a_503_and_a_restart_with_the_same_event_ids(self):
        batch = _batch("during-outage")
        ids = [e.event_id for e in batch]

        self.ingest.status = 503
        self._durable().ship(batch)
        self.assertEqual(self._queued(), 1)

        self.ingest.status = 202
        # A new emitter on the same file stands in for a restarted process.
        self.assertEqual(self._durable().retry_pending(), 1)
        self.assertEqual(self.ingest.requests, [(503, ids), (202, ids)])
        self.assertEqual(self._queued(), 0)

    def test_a_401_is_dropped_and_never_sent_again(self):
        self.ingest.status = 401
        self.assertIs(self._durable().ship(_batch("bad-key")), ShipOutcome.REJECTED)
        self.assertEqual(self._queued(), 0)

        self.ingest.status = 202
        self.assertEqual(self._durable().retry_pending(), 0)
        self.assertEqual(len(self.ingest.requests), 1)


if __name__ == "__main__":
    unittest.main()
