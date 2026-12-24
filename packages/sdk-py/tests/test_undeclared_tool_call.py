"""UNDECLARED_TOOL_CALL: the model called a tool that does not exist."""

from __future__ import annotations

import unittest

from dunetrace.detectors import UndeclaredToolCallDetector
from dunetrace.models import RunState, ToolCall


def _state(*calls, tools=("search_docs", "refund")):
    state = RunState(run_id="r", agent_id="a", agent_version="v", available_tools=list(tools))
    for i, (name, error, output) in enumerate(calls):
        state.tool_calls.append(
            ToolCall(
                tool_name=name,
                args="{}",
                step_index=i + 1,
                timestamp=0.0,
                success=error is None,
                error=error,
                output=output,
            )
        )
    return state


def _check(name, reply, **kw):
    return UndeclaredToolCallDetector().on_run_completion(_state((name, reply, None), **kw))


class TestReplies(unittest.TestCase):
    """What agent loops and frameworks answer when a tool is not there."""

    def test_a_no_such_tool_reply_fires(self):
        for name, reply in [
            ("foo", "Error: foo is not a valid tool, try one of [search_docs, refund]."),
            ("foo", "foo is not a valid tool, try another one."),
            ("foo", "Tool foo not found in agent support"),
            ("foo", "Tool 'foo' not found. Available tools: search_docs"),
            ("foo", "Unknown tool: foo"),
            ("foo", "Tool not found: foo"),
            ("foo", "Unknown tool foo, should be instead one of: search_docs"),
            ("foo", "Error: The tool 'foo' is not found."),
            ("foo", "Function foo not found."),
            ("foo", "Action 'foo' don't exist, these are the only available Actions:"),
            ("foo", 'No tool named "foo"'),
            ("foo", "ValueError: tool `foo` does not exist"),
            ("$DEVICE_ACTION", "Error: Tool '$DEVICE_ACTION' not found."),
            ("ns.foo-bar", "Unknown tool: ns.foo-bar"),
        ]:
            with self.subTest(reply=reply):
                self.assertIsNotNone(_check(name, reply))

    def test_a_real_tool_failing_does_not(self):
        """All undeclared here, so only the wording keeps these quiet."""
        for name, reply in [
            ("read_file", "Tool read_file failed: file not found"),
            ("read_file", "read_file: No such file or directory"),
            ("index", "index not found"),
            ("get_order", "get_order: order 4471 does not exist"),
            ("lookup", "Function parse_date not found in module utils (lookup)"),
            ("foo", "Unknown tool: foobar"),
            ("foo", "Tool foo is not available right now, retry later"),
            ("foo", "timeout"),
            ("foo", ""),
        ]:
            with self.subTest(reply=reply):
                self.assertIsNone(_check(name, reply))


class TestDeclaration(unittest.TestCase):
    def test_a_declared_tool_never_fires(self):
        """The framework losing a registered tool is not the model's invention."""
        for name, tools in [("foo", ["foo"]), ("web_search", ["Web Search"]), ("a.b", ["a-b"])]:
            with self.subTest(name=name):
                self.assertIsNone(_check(name, f"Tool '{name}' not found", tools=tools))

    def test_undeclared_but_working_does_not_fire(self):
        self.assertIsNone(
            UndeclaredToolCallDetector().on_run_completion(_state(("helper", None, "42")))
        )

    def test_no_declaration_still_fires_with_less_confidence(self):
        with_list = _check("foo", "Unknown tool: foo")
        without = _check("foo", "Unknown tool: foo", tools=())
        self.assertGreater(with_list.confidence, without.confidence)


class TestSignal(unittest.TestCase):
    def test_a_failure_handed_back_as_output_counts(self):
        signal = UndeclaredToolCallDetector().on_run_completion(
            _state(("foo", None, "Unknown tool: foo"))
        )
        self.assertIsNotNone(signal)

    def test_evidence_covers_every_call_once(self):
        signal = UndeclaredToolCallDetector().on_run_completion(
            _state(
                ("serch_docs", "Unknown tool: serch_docs", None),
                ("refund", None, "ok"),
                ("serch_docs", "Unknown tool: serch_docs", None),
                ("bar", "Unknown tool: bar", None),
            )
        )
        ev = signal.evidence
        self.assertEqual(ev["undeclared_tools"], ["serch_docs", "bar"])
        self.assertEqual((ev["call_count"], ev["first_step"], ev["last_step"]), (3, 1, 4))
        self.assertEqual(ev["closest_declared"], "search_docs")

    def test_min_calls(self):
        state = _state(("foo", "Unknown tool: foo", None))
        self.assertIsNone(UndeclaredToolCallDetector(MIN_CALLS=2).on_run_completion(state))


if __name__ == "__main__":
    unittest.main()
