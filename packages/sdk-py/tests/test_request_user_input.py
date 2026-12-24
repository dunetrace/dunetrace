"""
A request's run carries what the user said, not "POST /chat".

HALLUCINATED_ACTION, TOOL_ARGUMENT_FABRICATION and every semantic evaluator read
``input_text``; with the request line there they judged the run without it.
"""

from __future__ import annotations

import asyncio
import io
import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from dunetrace import Dunetrace, DunetraceASGIMiddleware, DunetraceWSGIMiddleware
from dunetrace.context import _current_run
from dunetrace.implicit import last_user_text, resolve_run
from dunetrace.middleware import LazyRunASGIMiddleware, LazyRunWSGIMiddleware
from dunetrace.models import EventType

_CHAT = [
    {"role": "system", "content": "be nice"},
    {"role": "user", "content": "first"},
    {"role": "assistant", "content": "ok"},
    {"role": "user", "content": "refund order 42"},
]


def _message(scope, body):
    return json.loads(body)["message"]


class _Base(unittest.TestCase):
    def setUp(self):
        # Another test may have left a run active in this thread's context.
        self.addCleanup(_current_run.reset, _current_run.set(None))
        self.dt = Dunetrace(endpoint="http://127.0.0.1:9", api_key="k")
        self.events = []
        self.dt._emit = self.events.append
        self.addCleanup(self.dt.shutdown, timeout=1)

    def _input(self):
        started = [e for e in self.events if e.event_type is EventType.RUN_STARTED]
        self.assertEqual(len(started), 1)
        return started[0].payload["input_text"]


class TestLastUserText(unittest.TestCase):
    def test_shapes(self):
        block = SimpleNamespace(type="text", text="typed")
        for messages, expected in [
            (_CHAT, "refund order 42"),
            ([{"role": "user", "content": [{"type": "text", "text": "a"}, {"text": "b"}]}], "a\nb"),
            ([SimpleNamespace(role="user", content=[block])], "typed"),
            # Anthropic returns tool results as a user message: not what they said.
            (
                [
                    {"role": "user", "content": "ask"},
                    {"role": "user", "content": [{"type": "tool_result", "content": "42"}]},
                ],
                "ask",
            ),
            ([{"role": "system", "content": "x"}], ""),
            (None, ""),
            (object(), ""),
        ]:
            with self.subTest(messages=messages):
                self.assertEqual(last_user_text(messages), expected)


class TestLazyBoundary(_Base):
    def test_asgi_takes_it_from_the_first_llm_call(self):
        async def app(scope, receive, send):
            resolve_run(self.dt, "openai.chat.completions.create", _CHAT)
            resolve_run(self.dt, "openai.chat.completions.create", [])

        mw = LazyRunASGIMiddleware(app, dt=self.dt, agent_id="api")
        asyncio.run(mw({"type": "http", "method": "POST", "path": "/chat"}, None, None))
        self.assertEqual(self._input(), "refund order 42")

    def test_wsgi_takes_it_from_the_first_llm_call(self):
        def app(environ, start_response):
            resolve_run(self.dt, "openai.chat.completions.create", _CHAT)
            return []

        LazyRunWSGIMiddleware(app, dt=self.dt, agent_id="api")({"PATH_INFO": "/chat"}, None)
        self.assertEqual(self._input(), "refund order 42")

    def test_falls_back_to_the_request_line(self):
        async def app(scope, receive, send):
            resolve_run(self.dt, "bedrock.invoke_model")

        mw = LazyRunASGIMiddleware(app, dt=self.dt, agent_id="api")
        asyncio.run(mw({"type": "http", "method": "POST", "path": "/chat"}, None, None))
        self.assertEqual(self._input(), "POST /chat")


class TestExplicitMiddleware(_Base):
    def _asgi(self, chunks, user_input=_message):
        queue = [
            {"type": "http.request", "body": c, "more_body": i < len(chunks) - 1}
            for i, c in enumerate(chunks)
        ] + [{"type": "http.disconnect"}]
        seen = []

        async def receive():
            return queue.pop(0)

        async def app(scope, receive, send):
            while True:
                message = await receive()
                seen.append(message)
                if message["type"] == "http.disconnect":
                    return

        mw = DunetraceASGIMiddleware(app, dt=self.dt, agent_id="api", user_input=user_input)
        asyncio.run(mw({"type": "http", "method": "POST", "path": "/chat"}, receive, None))
        return seen

    def test_asgi_extracts_and_the_app_still_gets_the_whole_body(self):
        seen = self._asgi([b'{"message": ', b'"refund order 42"}'])
        self.assertEqual(self._input(), "refund order 42")
        self.assertEqual(
            b"".join(m.get("body", b"") for m in seen), b'{"message": "refund order 42"}'
        )
        self.assertEqual(seen[-1]["type"], "http.disconnect")

    def test_a_large_body_reaches_the_app_without_being_held(self):
        chunks = [b"x" * 600_000] * 4
        received = []
        with patch(
            "dunetrace.middleware._extract", side_effect=lambda f, r, b, d: received.append(b) or d
        ):
            seen = self._asgi(chunks)
        self.assertEqual(received, [b""])
        self.assertEqual(sum(len(m.get("body", b"")) for m in seen), 2_400_000)

    def test_a_large_wsgi_body_is_left_unread(self):
        stream = io.BytesIO(b"x" * 2_000_000)
        left = []
        mw = DunetraceWSGIMiddleware(
            lambda e, s: left.append(e["wsgi.input"].tell()) or [],
            dt=self.dt,
            agent_id="api",
            user_input=_message,
        )
        mw({"CONTENT_LENGTH": "2000000", "wsgi.input": stream}, None)
        self.assertEqual(left, [0])

    def test_an_extractor_that_raises_does_not_break_the_request(self):
        seen = self._asgi([b"not json"])
        self.assertEqual(self._input(), "POST /chat")
        self.assertEqual(seen[0]["body"], b"not json")

    def test_wsgi_extracts_and_the_app_still_gets_the_body(self):
        body = b'{"message": "refund order 42"}'
        seen = []

        def app(environ, start_response):
            seen.append(environ["wsgi.input"].read())
            return []

        mw = DunetraceWSGIMiddleware(app, dt=self.dt, agent_id="api", user_input=_message)
        mw({"CONTENT_LENGTH": str(len(body)), "wsgi.input": io.BytesIO(body)}, None)
        self.assertEqual(self._input(), "refund order 42")
        self.assertEqual(seen, [body])


if __name__ == "__main__":
    unittest.main()
