"""
Tests for DunetraceHermesPlugin.

These tests stub out hermes_cli so no hermes-agent package is required.
Run:
    cd packages/sdk-py
    python -m unittest tests.test_integrations.test_hermes -v
"""

from __future__ import annotations

import sys
import types
import time
import unittest
from unittest.mock import MagicMock, patch


# ---------------------------------------------------------------------------
# Stub hermes_cli so we can test without the hermes-agent package
# ---------------------------------------------------------------------------
def _stub_hermes_cli() -> None:
    if "hermes_cli" in sys.modules:
        return

    hermes_cli = types.ModuleType("hermes_cli")
    hermes_cli_plugins = types.ModuleType("hermes_cli.plugins")

    class _FakePluginManager:
        def __init__(self):
            self._hooks: dict = {}

    _mgr = _FakePluginManager()

    hermes_cli_plugins.get_plugin_manager = lambda: _mgr
    hermes_cli.plugins = hermes_cli_plugins

    sys.modules["hermes_cli"] = hermes_cli
    sys.modules["hermes_cli.plugins"] = hermes_cli_plugins


_stub_hermes_cli()

from dunetrace import Dunetrace  # noqa: E402
from dunetrace.integrations.hermes import DunetraceHermesPlugin  # noqa: E402
from dunetrace.models import EventType  # noqa: E402


def _make_plugin() -> tuple[DunetraceHermesPlugin, list]:
    """Return (plugin, emitted_events) where emitted_events accumulates every _emit call."""
    dt = Dunetrace(endpoint="http://127.0.0.1:9")
    emitted = []
    dt._emit = lambda event: emitted.append(event)

    plugin = DunetraceHermesPlugin(dt, agent_id="test-agent", model="gpt-4o")
    return plugin, emitted


class TestHermesTokenNoDuplication(unittest.TestCase):
    """Regression: prompt_tokens must not appear in llm.responded to prevent double-counting."""

    def _do_llm_round_trip(
        self,
        approx_input: int,
        actual_input: int,
        output_tokens: int,
    ) -> list:
        plugin, emitted = _make_plugin()
        tid = "session:task:abc"
        plugin._pre_llm_call(turn_id=tid, user_message="hi", model="gpt-4o")
        plugin._pre_api_request(
            turn_id=tid,
            api_request_id="req-1",
            api_call_count=1,
            model="gpt-4o",
            approx_input_tokens=approx_input,
        )
        plugin._post_api_request(
            turn_id=tid,
            api_request_id="req-1",
            api_duration=0.3,
            finish_reason="stop",
            usage={"input_tokens": actual_input, "output_tokens": output_tokens},
        )
        plugin._on_session_end(turn_id=tid, completed=True)
        return emitted

    def test_llm_responded_has_no_prompt_tokens(self):
        """llm.responded payload must NOT contain prompt_tokens."""
        events = self._do_llm_round_trip(250, 260, 80)
        responded = [e for e in events if e.event_type == EventType.LLM_RESPONDED]
        self.assertEqual(len(responded), 1)
        self.assertNotIn("prompt_tokens", responded[0].payload)

    def test_llm_called_has_prompt_tokens(self):
        """prompt_tokens must appear in llm.called (approx value)."""
        events = self._do_llm_round_trip(250, 260, 80)
        called = [e for e in events if e.event_type == EventType.LLM_CALLED]
        self.assertEqual(len(called), 1)
        self.assertEqual(called[0].payload.get("prompt_tokens"), 250)

    def test_completion_tokens_in_llm_responded(self):
        """completion_tokens must appear in llm.responded."""
        events = self._do_llm_round_trip(250, 260, 80)
        responded = [e for e in events if e.event_type == EventType.LLM_RESPONDED]
        self.assertEqual(responded[0].payload.get("completion_tokens"), 80)

    def test_zero_approx_tokens_still_no_duplication(self):
        """When approx_input_tokens=0, llm.called emits no prompt_tokens; llm.responded also none."""
        plugin, emitted = _make_plugin()
        tid = "s:t:x"
        plugin._pre_llm_call(turn_id=tid, user_message="hi")
        plugin._pre_api_request(
            turn_id=tid,
            api_request_id="r",
            api_call_count=1,
            approx_input_tokens=0,
        )
        plugin._post_api_request(
            turn_id=tid,
            api_request_id="r",
            api_duration=0.1,
            finish_reason="stop",
            usage={"input_tokens": 100, "output_tokens": 30},
        )
        plugin._on_session_end(turn_id=tid, completed=True)

        responded = [e for e in emitted if e.event_type == EventType.LLM_RESPONDED]
        self.assertNotIn("prompt_tokens", responded[0].payload)


class TestHermesEventSequence(unittest.TestCase):
    """Verify the hook→event mapping produces the expected event sequence."""

    def _run_happy(self) -> list:
        plugin, emitted = _make_plugin()
        tid = "s:t:happy"
        plugin._pre_llm_call(turn_id=tid, user_message="What is 2+2?", model="gpt-4o")
        plugin._pre_api_request(
            turn_id=tid,
            api_request_id="r1",
            api_call_count=1,
            model="gpt-4o",
            approx_input_tokens=150,
        )
        plugin._pre_tool_call(
            turn_id=tid, tool_name="calculator", args={"expr": "2+2"}, tool_call_id="tc1"
        )
        plugin._post_tool_call(
            turn_id=tid,
            tool_name="calculator",
            tool_call_id="tc1",
            duration_ms=50,
            status="ok",
            result="4",
        )
        plugin._post_api_request(
            turn_id=tid,
            api_request_id="r1",
            api_duration=0.4,
            finish_reason="stop",
            usage={"input_tokens": 155, "output_tokens": 60},
        )
        plugin._on_session_end(turn_id=tid, completed=True)
        return emitted

    def test_event_types_in_order(self):
        events = self._run_happy()
        types_seen = [e.event_type for e in events]
        self.assertEqual(
            types_seen,
            [
                EventType.RUN_STARTED,
                EventType.LLM_CALLED,
                EventType.TOOL_CALLED,
                EventType.TOOL_RESPONDED,
                EventType.LLM_RESPONDED,
                EventType.RUN_COMPLETED,
            ],
        )

    def test_all_events_share_run_id(self):
        events = self._run_happy()
        run_ids = {e.run_id for e in events}
        self.assertEqual(len(run_ids), 1)

    def test_run_started_has_input_text(self):
        events = self._run_happy()
        started = events[0]
        self.assertIn("input_text", started.payload)
        self.assertNotEqual(started.payload["input_text"], "")

    def test_tool_called_has_args(self):
        events = self._run_happy()
        tc = [e for e in events if e.event_type == EventType.TOOL_CALLED][0]
        self.assertIn("args", tc.payload)

    def test_tool_args_are_json_not_python_repr(self):
        import json as _json

        events = self._run_happy()
        tc = [e for e in events if e.event_type == EventType.TOOL_CALLED][0]
        self.assertEqual(_json.loads(tc.payload["args"]), {"expr": "2+2"})

    def test_tool_args_are_redacted(self):
        plugin, emitted = _make_plugin()
        plugin._pre_llm_call(turn_id="t")
        plugin._pre_tool_call(
            turn_id="t", tool_name="fetch", args={"url": "u", "api_key": "sk-123"}, tool_call_id="c"
        )
        self.assertNotIn("sk-123", emitted[-1].payload["args"])

    def test_tool_responded_success_true(self):
        events = self._run_happy()
        tr = [e for e in events if e.event_type == EventType.TOOL_RESPONDED][0]
        self.assertTrue(tr.payload["success"])

    def test_tool_failure_emits_error(self):
        plugin, emitted = _make_plugin()
        tid = "s:t:fail"
        plugin._pre_llm_call(turn_id=tid)
        plugin._pre_api_request(turn_id=tid, api_request_id="r", api_call_count=1)
        plugin._pre_tool_call(turn_id=tid, tool_name="fetch", args={}, tool_call_id="tc-f")
        plugin._post_tool_call(
            turn_id=tid,
            tool_name="fetch",
            tool_call_id="tc-f",
            duration_ms=20,
            status="error",
            error_message="timeout",
        )
        plugin._on_session_end(turn_id=tid, completed=False)

        tr = [e for e in emitted if e.event_type == EventType.TOOL_RESPONDED][0]
        self.assertFalse(tr.payload["success"])
        self.assertEqual(tr.payload["error"], "timeout")

    def test_tool_error_is_capped_like_the_policy_run(self):
        plugin, emitted = _make_plugin()
        plugin._client._max_field_chars = 7
        plugin._pre_llm_call(turn_id="t")
        run = plugin._turns["t"].policy_run
        plugin._pre_tool_call(turn_id="t", tool_name="fetch", args={}, tool_call_id="c")
        plugin._post_tool_call(
            turn_id="t",
            tool_name="fetch",
            tool_call_id="c",
            status="error",
            error_message="timeout X",
        )

        tr = [e for e in emitted if e.event_type == EventType.TOOL_RESPONDED][0]
        self.assertEqual(tr.payload["error"], "timeout")
        self.assertIs(tr.payload["error_truncated"], True)
        self.assertEqual(tr.payload["error_original_length"], 9)
        self.assertEqual(run.state.tool_calls[0].error, tr.payload["error"])

    def test_interrupted_run_emits_run_errored(self):
        plugin, emitted = _make_plugin()
        tid = "s:t:int"
        plugin._pre_llm_call(turn_id=tid)
        plugin._on_session_end(turn_id=tid, completed=False, interrupted=True)
        last = emitted[-1]
        self.assertEqual(last.event_type, EventType.RUN_ERRORED)
        self.assertTrue(last.payload.get("interrupted"))

    def test_completed_run_emits_run_completed(self):
        plugin, emitted = _make_plugin()
        tid = "s:t:ok"
        plugin._pre_llm_call(turn_id=tid)
        plugin._on_session_end(turn_id=tid, completed=True)
        last = emitted[-1]
        self.assertEqual(last.event_type, EventType.RUN_COMPLETED)


class TestHermesEdgeCases(unittest.TestCase):
    """Edge cases: empty turn_id, missing ctx, duplicate attach."""

    def test_empty_turn_id_no_crash(self):
        plugin, _ = _make_plugin()
        plugin._pre_api_request(turn_id="", api_request_id="x", api_call_count=1)
        plugin._post_tool_call(turn_id="", tool_name="t", tool_call_id="x", status="ok")
        plugin._on_session_end(turn_id="", completed=True)

    def test_hook_after_session_end_no_crash(self):
        """Hook fired after on_session_end pops the ctx — should be silently ignored."""
        plugin, emitted = _make_plugin()
        tid = "s:t:orphan"
        plugin._pre_llm_call(turn_id=tid)
        plugin._on_session_end(turn_id=tid, completed=True)
        before = len(emitted)
        plugin._pre_api_request(turn_id=tid, api_request_id="late", api_call_count=2)
        self.assertEqual(len(emitted), before)  # no new events emitted

    def test_attach_registers_six_hooks(self):
        from hermes_cli.plugins import get_plugin_manager

        mgr = get_plugin_manager()
        mgr._hooks.clear()
        plugin, _ = _make_plugin()
        plugin.attach()
        self.assertEqual(len(mgr._hooks), 6)

    def test_multiple_concurrent_turns_isolated(self):
        """Two concurrent turn_ids must not share state."""
        plugin, emitted = _make_plugin()
        tid1, tid2 = "s:1:a", "s:2:b"
        plugin._pre_llm_call(turn_id=tid1, user_message="q1")
        plugin._pre_llm_call(turn_id=tid2, user_message="q2")
        plugin._on_session_end(turn_id=tid1, completed=True)
        plugin._on_session_end(turn_id=tid2, completed=True)
        run_ids = [e.run_id for e in emitted]
        self.assertEqual(len(set(run_ids)), 2)


class TestHermesPolicies(unittest.TestCase):
    """Hermes refuses a tool only when the hook returns a block directive with a
    message; a raised exception, or None, does something else entirely."""

    TID = "s:t:p"

    def setUp(self):
        self.dt = Dunetrace(endpoint="http://127.0.0.1:9", api_key="k")
        self.addCleanup(self.dt.shutdown, timeout=1)
        self.events = []
        self.dt._emit = self.events.append
        self.plugin = DunetraceHermesPlugin(self.dt, agent_id="a", model="m")

    def _start(self):
        self.plugin._pre_llm_call(turn_id=self.TID, user_message="hi")

    def _pre(self, call_id="c1", tool="wire_money", args=None):
        return self.plugin._pre_tool_call(
            turn_id=self.TID, tool_name=tool, args=args or {"amount": 5000}, tool_call_id=call_id
        )

    def _post(self, call_id="c1", status="ok", tool="wire_money"):
        self.plugin._post_tool_call(
            turn_id=self.TID, tool_name=tool, tool_call_id=call_id, status=status, result="r"
        )

    def _count(self, kind):
        return sum(e.event_type is kind for e in self.events)

    def _stop_after(self, n):
        self.dt.add_policy(
            name="cap",
            condition={"trigger": "tool_call_count", "operator": "gte", "value": n},
            action={"type": "stop"},
        )

    def _gate(self, decision, mode="enforcing"):
        self.dt.add_policy(
            name="gate",
            condition={
                "trigger": "before_tool_call",
                "operator": "eq",
                "value": "wire_money",
                "match": {"args.amount": {"gt": 100}},
            },
            action={"type": "require_approval", "params": {"timeout_s": 1}},
            mode=mode,
        )
        self.dt._create_approval_request = lambda *a, **k: {"id": 1, "status": "pending"}
        self.dt._get_approval = lambda i: {"id": 1, "status": decision}

    def test_no_policy_lets_the_tool_run_and_reports_it_once(self):
        self._start()
        self.assertIsNone(self._pre())
        self._post()
        self.plugin._on_session_end(turn_id=self.TID, completed=True)
        self.assertEqual(self._count(EventType.TOOL_CALLED), 1)
        self.assertEqual(self._count(EventType.TOOL_RESPONDED), 1)
        self.assertEqual(self.events[-1].event_type, EventType.RUN_COMPLETED)

    def test_stop_blocks_this_tool_and_every_later_one(self):
        self._stop_after(2)
        self._start()
        self.assertIsNone(self._pre("c1"))
        self._post("c1")
        for call_id in ("c2", "c3"):
            directive = self._pre(call_id)
            self.assertEqual(directive["action"], "block")
            self.assertIn("cap", directive["message"])
            self._post(call_id, status="blocked")
        self.plugin._on_session_end(turn_id=self.TID, completed=True)
        self.assertEqual(self._count(EventType.TOOL_RESPONDED), 1)
        last = self.events[-1]
        self.assertEqual(last.event_type, EventType.RUN_ERRORED)
        self.assertEqual(last.payload["exit_reason"], "policy_violation")
        self.assertEqual(last.payload["policy_name"], "cap")

    def test_a_stop_ends_with_its_turn(self):
        self._stop_after(1)
        self._start()
        self.assertIsNotNone(self._pre())
        self.plugin._on_session_end(turn_id=self.TID, completed=True)
        self.TID = "s:t:next"
        self._start()
        self.assertIsNone(self.plugin._turns[self.TID].stopped_by)

    def test_a_stop_on_the_llm_response_blocks_the_next_tool(self):
        self.dt.add_policy(
            name="tokens",
            condition={"trigger": "step_count", "operator": "gte", "value": 1},
            action={"type": "stop"},
        )
        self._start()
        self.plugin._pre_api_request(turn_id=self.TID, api_request_id="r", model="m")
        self.plugin._post_api_request(turn_id=self.TID, api_request_id="r", usage={})
        self.assertEqual(self._pre()["action"], "block")
        self.assertEqual(self._count(EventType.TOOL_CALLED), 0)

    def test_denied_approval_blocks_only_that_call(self):
        self._gate("denied")
        self._start()
        self.assertEqual(self._pre()["action"], "block")
        self.assertIsNone(self._pre("c2", args={"amount": 5}))
        self.assertIsNone(self._pre("c3", tool="search"))
        self.assertEqual(self._count(EventType.APPROVAL_DENIED), 1)

    def test_granted_approval_lets_it_run(self):
        self._gate("granted")
        self._start()
        self.assertIsNone(self._pre())

    def test_a_stop_that_fires_during_the_wait_still_blocks(self):
        self._gate("granted")
        self._stop_after(2)
        granted = self.dt._get_approval

        def decide(approval_id):
            self._pre("c2", tool="search")  # the second call: fires the stop
            return granted(approval_id)

        self.dt._get_approval = decide
        self._start()
        self.assertEqual(self._pre()["action"], "block")

    def test_unreachable_approval_service_blocks(self):
        self._gate("granted")

        def down(*a, **k):
            raise OSError("connection refused")

        self.dt._create_approval_request = down
        self._start()
        self.assertEqual(self._pre()["action"], "block")

    def test_dry_run_reports_a_verdict_and_blocks_nothing(self):
        self._gate("denied", mode="dry_run")
        self._start()
        self.assertIsNone(self._pre())
        self.assertEqual(self._count(EventType.POLICY_EVALUATED), 1)

    def test_an_error_in_the_policy_check_does_not_block(self):
        self._stop_after(1)
        self._start()
        with patch.object(self.dt._policy_engine, "decide", side_effect=KeyError("bug")):
            self.assertIsNone(self._pre())

    def test_waiting_for_a_human_does_not_hold_up_other_tools(self):
        import threading

        self._gate("granted")
        asked, decide = threading.Event(), threading.Event()

        def wait(_):
            asked.set()
            decide.wait(5)
            return {"id": 1, "status": "granted"}

        self.dt._get_approval = wait
        self._start()
        gated = threading.Thread(target=self._pre)
        gated.start()
        self.assertTrue(asked.wait(5))
        other = threading.Thread(target=lambda: self._pre("c2", tool="search"))
        other.start()
        other.join(2)
        stuck = other.is_alive()
        decide.set()
        gated.join(5)
        self.assertFalse(stuck)


class TestRegister(unittest.TestCase):
    def _endpoints(self, **env):
        from dunetrace.integrations import hermes

        made = {}
        with (
            patch.dict("os.environ", env, clear=True),
            patch("dunetrace.Dunetrace", side_effect=lambda **k: made.update(k) or MagicMock()),
        ):
            hermes.register(MagicMock())
        return made["endpoint"]

    def test_endpoint(self):
        self.assertEqual(self._endpoints(), "http://localhost:8001")
        self.assertEqual(
            self._endpoints(DUNETRACE_ENDPOINT="http://in", DUNETRACE_API_URL="http://api"),
            "http://in",
        )
        self.assertEqual(self._endpoints(DUNETRACE_API_URL="http://in"), "http://in")
        self.assertIsNone(self._endpoints(DUNETRACE_DSN="https://k@in"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
