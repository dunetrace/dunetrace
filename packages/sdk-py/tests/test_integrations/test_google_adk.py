"""
Tests for DunetracePlugin (Google ADK integration), with ADK stubbed out.

The plugin's callbacks are driven directly with lightweight stand-ins for ADK's
context objects, so these run without google-adk installed. The behaviour
against the real package is covered in framework_tests/test_google_adk_real.py.
"""

import asyncio
import unittest
from types import SimpleNamespace

import dunetrace.integrations.google_adk as adk_mod
from dunetrace import Dunetrace
from dunetrace.context import _current_run, _in_framework_call
from dunetrace.integrations.google_adk import DunetracePlugin
from dunetrace.models import EventType
from dunetrace.run_builder import build_run_state


# ── Stand-ins for ADK objects ─────────────────────────────────────────────────


def _content(text):
    return SimpleNamespace(parts=[SimpleNamespace(text=text, thought=False, function_call=None)])


def _inv(inv_id="inv-1", text="hello", aborted=False):
    return SimpleNamespace(invocation_id=inv_id, user_content=_content(text), is_aborted=aborted)


def _model_ctx(inv_id="inv-1"):
    """One per model call: ADK hands the same EventActions to its callbacks."""
    return SimpleNamespace(invocation_id=inv_id, actions=object())


def _request(model="gemini-test"):
    return SimpleNamespace(model=model)


def _response(text="hi", *, partial=False, prompt=5, completion=2, finish="STOP", calls=False):
    parts = [SimpleNamespace(text=text, thought=False, function_call=None)]
    if calls:
        parts.append(SimpleNamespace(text=None, thought=False, function_call=object()))
    return SimpleNamespace(
        content=SimpleNamespace(parts=parts),
        partial=partial,
        finish_reason=SimpleNamespace(value=finish) if finish else None,
        error_code=None,
        error_message=None,
        usage_metadata=SimpleNamespace(
            prompt_token_count=prompt, candidates_token_count=completion, thoughts_token_count=0
        ),
    )


def _tool(name="lookup"):
    return SimpleNamespace(name=name)


def _tool_ctx(call_id, inv_id="inv-1"):
    return SimpleNamespace(invocation_id=inv_id, function_call_id=call_id)


class _Base(unittest.TestCase):
    def setUp(self):
        self._was_available = adk_mod._ADK_AVAILABLE
        adk_mod._ADK_AVAILABLE = True
        self.events = []
        self.dt = Dunetrace(endpoint="http://127.0.0.1:9", api_key="k")
        self.dt._emit = self.events.append
        # No backend here; skip the per-run policy/detector-config fetch.
        self.dt._refresh_remote_config = lambda *a, **k: None
        self.plugin = DunetracePlugin(self.dt, agent_id="adk-agent", model="gemini-test")

    def tearDown(self):
        adk_mod._ADK_AVAILABLE = self._was_available
        self.dt.shutdown(timeout=1)

    def types(self, run_id=None):
        return [e.event_type for e in self.events if run_id is None or e.run_id == run_id]

    def of(self, event_type):
        return [e for e in self.events if e.event_type == event_type]

    def rebuilt(self, run_id):
        """The run as the server rebuilds it from the wire."""
        return build_run_state(
            [
                {
                    "event_type": e.event_type.value,
                    "run_id": e.run_id,
                    "agent_id": e.agent_id,
                    "agent_version": e.agent_version,
                    "step_index": e.step_index,
                    "timestamp": e.timestamp,
                    "payload": e.payload,
                }
                for e in self.events
                if e.run_id == run_id
            ]
        )

    def current_run(self):
        run = _current_run.get(None)
        return None if run is None or run._closed else run


def _run(coro):
    return asyncio.run(coro)


# ── Run lifecycle ─────────────────────────────────────────────────────────────


class TestRunLifecycle(_Base):
    def test_started_and_completed(self):
        async def scenario():
            p = self.plugin
            await p.before_run_callback(invocation_context=_inv(text="What is 2+2?"))
            self.assertIsNotNone(self.current_run())
            await p.after_run_callback(invocation_context=_inv())
            self.assertIsNone(self.current_run())

        _run(scenario())
        self.assertEqual(self.types(), [EventType.RUN_STARTED, EventType.RUN_COMPLETED])
        started, completed = self.events
        self.assertEqual(started.payload["input_text"], "What is 2+2?")
        self.assertEqual(started.payload["model"], "gemini-test")
        self.assertIsNone(started.parent_run_id)
        self.assertEqual(completed.payload["exit_reason"], "final_answer")
        self.assertEqual(self.plugin.last_run_id, started.run_id)

    def test_aborted_invocation_says_so(self):
        _run(self.plugin.before_run_callback(invocation_context=_inv()))
        _run(self.plugin.after_run_callback(invocation_context=_inv(aborted=True)))
        self.assertEqual(self.events[-1].payload["exit_reason"], "aborted")

    def test_run_error(self):
        async def scenario():
            await self.plugin.before_run_callback(invocation_context=_inv())
            await self.plugin.on_run_error_callback(
                invocation_context=_inv(), error=ValueError("boom")
            )

        _run(scenario())
        errored = self.of(EventType.RUN_ERRORED)[0]
        self.assertEqual(errored.payload["error_type"], "ValueError")
        self.assertEqual(errored.payload["error"], "boom")
        self.assertNotIn(EventType.RUN_COMPLETED, self.types())

    def test_unknown_invocation_is_ignored(self):
        async def scenario():
            ctx = _model_ctx("nope")
            await self.plugin.before_model_callback(callback_context=ctx, llm_request=_request())
            await self.plugin.after_model_callback(callback_context=ctx, llm_response=_response())
            await self.plugin.after_run_callback(invocation_context=_inv("nope"))

        _run(scenario())
        self.assertEqual(self.events, [])

    def test_requires_google_adk(self):
        adk_mod._ADK_AVAILABLE = False
        with self.assertRaises(ImportError):
            DunetracePlugin(self.dt, agent_id="x")

    def test_unfinished_run_does_not_block_the_next_in_the_same_task(self):
        """A cancelled invocation never gets after_run. The next one in the
        same task must still become the current run, and not as its child."""

        async def scenario():
            p = self.plugin
            await p.before_run_callback(invocation_context=_inv("first"))
            first = self.current_run()
            await p.before_run_callback(invocation_context=_inv("second"))
            second = self.current_run()
            self.assertIsNot(first, second)
            await p.after_run_callback(invocation_context=_inv("second"))
            # Not put back to the abandoned run.
            self.assertIsNone(self.current_run())
            return first, second

        first, second = _run(scenario())
        second_started = [e for e in self.of(EventType.RUN_STARTED) if e.run_id == second.run_id]
        self.assertIsNone(second_started[0].parent_run_id)
        self.assertNotIn(EventType.RUN_COMPLETED, self.types(first.run_id))

    def test_nested_invocation_in_another_task_is_a_child_run(self):
        """AgentTool runs its agent as a new invocation inside the tool's task."""

        async def scenario():
            p = self.plugin
            await p.before_run_callback(invocation_context=_inv("parent"))
            parent = self.current_run()

            async def tool_task():
                await p.before_run_callback(invocation_context=_inv("child"))
                child = self.current_run()
                await p.after_run_callback(invocation_context=_inv("child"))
                self.assertIs(self.current_run(), parent)  # restored for the rest of the tool
                return child

            child = await asyncio.create_task(tool_task())
            await p.after_run_callback(invocation_context=_inv("parent"))
            return parent, child

        parent, child = _run(scenario())
        child_started = [e for e in self.of(EventType.RUN_STARTED) if e.run_id == child.run_id][0]
        self.assertEqual(child_started.parent_run_id, parent.run_id)

    def test_nests_under_an_open_dt_run(self):
        async def scenario():
            with self.dt.run("outer") as outer:
                await self.plugin.before_run_callback(invocation_context=_inv())
                await self.plugin.after_run_callback(invocation_context=_inv())
                self.assertIs(self.current_run(), outer)
                return outer

        outer = _run(scenario())
        adk_started = [e for e in self.of(EventType.RUN_STARTED) if e.agent_id == "adk-agent"]
        self.assertEqual(adk_started[0].parent_run_id, outer.run_id)


class TestStaleRuns(_Base):
    def _age(self, invocation_id):
        self.plugin._runs[invocation_id].last_activity -= adk_mod._STALE_RUN_SECS + 1

    def test_idle_run_is_dropped_and_reads_as_no_run(self):
        async def scenario():
            await self.plugin.before_run_callback(invocation_context=_inv("old"))
            old = self.current_run()
            self._age("old")
            await self.plugin.before_run_callback(invocation_context=_inv("new"))
            return old

        old = _run(scenario())
        self.assertNotIn("old", self.plugin._runs)
        self.assertTrue(old._closed)
        # Dropped from memory only: no terminal event is invented for it.
        self.assertNotIn(EventType.RUN_COMPLETED, self.types(old.run_id))
        self.assertNotIn(EventType.RUN_ERRORED, self.types(old.run_id))

    def test_run_with_a_call_in_flight_is_kept(self):
        async def scenario():
            await self.plugin.before_run_callback(invocation_context=_inv("busy"))
            await self.plugin.before_tool_callback(
                tool=_tool(), tool_args={}, tool_context=_tool_ctx("t1", "busy")
            )
            self._age("busy")
            await self.plugin.before_run_callback(invocation_context=_inv("new"))

        _run(scenario())
        self.assertIn("busy", self.plugin._runs)


# ── Model calls ───────────────────────────────────────────────────────────────


class TestModelCalls(_Base):
    def test_call_and_response(self):
        async def scenario():
            p = self.plugin
            await p.before_run_callback(invocation_context=_inv())
            ctx = _model_ctx()
            await p.before_model_callback(callback_context=ctx, llm_request=_request("gemini-x"))
            await p.after_model_callback(
                callback_context=ctx, llm_response=_response("Paris", prompt=12, completion=3)
            )
            await p.after_run_callback(invocation_context=_inv())

        _run(scenario())
        called = self.of(EventType.LLM_CALLED)[0]
        responded = self.of(EventType.LLM_RESPONDED)[0]
        self.assertEqual(called.payload["model"], "gemini-x")
        self.assertEqual(responded.payload["output"], "Paris")
        self.assertEqual(responded.payload["prompt_tokens"], 12)
        self.assertEqual(responded.payload["completion_tokens"], 3)
        self.assertEqual(responded.payload["finish_reason"], "STOP")
        self.assertEqual(responded.payload["call_id"], called.payload["call_id"])

    def test_function_call_response_reports_tool_calls(self):
        async def scenario():
            await self.plugin.before_run_callback(invocation_context=_inv())
            ctx = _model_ctx()
            await self.plugin.before_model_callback(callback_context=ctx, llm_request=_request())
            await self.plugin.after_model_callback(
                callback_context=ctx, llm_response=_response("", calls=True)
            )

        _run(scenario())
        self.assertEqual(self.of(EventType.LLM_RESPONDED)[0].payload["finish_reason"], "tool_calls")

    def test_parallel_calls_keep_their_own_responses(self):
        """Two branches of a ParallelAgent, each in its own task as ADK runs
        them, answered in reverse order."""

        async def scenario():
            p = self.plugin
            await p.before_run_callback(invocation_context=_inv())
            a_started, b_done = asyncio.Event(), asyncio.Event()

            async def branch_a():
                ctx = _model_ctx()
                await p.before_model_callback(callback_context=ctx, llm_request=_request("model-a"))
                a_started.set()
                await b_done.wait()
                await p.after_model_callback(
                    callback_context=ctx, llm_response=_response("from a", completion=10)
                )

            async def branch_b():
                await a_started.wait()
                ctx = _model_ctx()
                await p.before_model_callback(callback_context=ctx, llm_request=_request("model-b"))
                await p.after_model_callback(
                    callback_context=ctx, llm_response=_response("from b", completion=20)
                )
                b_done.set()

            await asyncio.gather(branch_a(), branch_b())
            await p.after_run_callback(invocation_context=_inv())
            return self.plugin.last_run_id

        run_id = _run(scenario())
        state = self.rebuilt(run_id)
        by_model = {c.model: c for c in state.llm_calls}
        self.assertEqual(by_model["model-a"].output_text, "from a")
        self.assertEqual(by_model["model-a"].completion_tokens, 10)
        self.assertEqual(by_model["model-b"].output_text, "from b")
        self.assertEqual(by_model["model-b"].completion_tokens, 20)

    def test_stream_records_only_the_complete_response(self):
        async def scenario():
            p = self.plugin
            await p.before_run_callback(invocation_context=_inv())
            ctx = _model_ctx()
            await p.before_model_callback(callback_context=ctx, llm_request=_request())
            await p.after_model_callback(
                callback_context=ctx, llm_response=_response("Pa", partial=True)
            )
            await p.after_model_callback(callback_context=ctx, llm_response=_response("Paris"))

        _run(scenario())
        responses = self.of(EventType.LLM_RESPONDED)
        self.assertEqual(len(responses), 1)
        self.assertEqual(responses[0].payload["output"], "Paris")

    def test_model_error(self):
        async def scenario():
            await self.plugin.before_run_callback(invocation_context=_inv())
            ctx = _model_ctx()
            await self.plugin.before_model_callback(callback_context=ctx, llm_request=_request())
            await self.plugin.on_model_error_callback(
                callback_context=ctx, llm_request=_request(), error=RuntimeError("quota")
            )
            # ADK then runs after_model on a response an error callback supplied.
            await self.plugin.after_model_callback(callback_context=ctx, llm_response=_response())

        _run(scenario())
        responses = self.of(EventType.LLM_RESPONDED)
        self.assertEqual(len(responses), 1)
        self.assertEqual(responses[0].payload["finish_reason"], "error")
        self.assertEqual(responses[0].payload["error"], "RuntimeError: quota")

    def test_cancelled_model_call_is_not_a_failure(self):
        async def scenario():
            await self.plugin.before_run_callback(invocation_context=_inv())
            ctx = _model_ctx()
            await self.plugin.before_model_callback(callback_context=ctx, llm_request=_request())
            await self.plugin.on_model_error_callback(
                callback_context=ctx, llm_request=_request(), error=asyncio.CancelledError()
            )
            return self.plugin._runs["inv-1"]

        inv = _run(scenario())
        self.assertEqual(len(self.of(EventType.LLM_CALLED)), 1)
        self.assertEqual(self.of(EventType.LLM_RESPONDED), [])
        self.assertEqual(inv.run._error_count, 0)
        self.assertEqual(inv.model_calls, {})


class TestFrameworkFlag(_Base):
    """_in_framework_call is what stops auto.py recording the same model call."""

    async def _start(self):
        await self.plugin.before_run_callback(invocation_context=_inv())
        ctx = _model_ctx()
        await self.plugin.before_model_callback(callback_context=ctx, llm_request=_request())
        self.assertTrue(_in_framework_call.get(), "set for the model call")
        return ctx

    def test_cleared_by_the_response(self):
        async def scenario():
            ctx = await self._start()
            await self.plugin.after_model_callback(callback_context=ctx, llm_response=_response())
            self.assertFalse(_in_framework_call.get())

        _run(scenario())

    def test_cleared_by_the_first_streamed_fragment(self):
        async def scenario():
            ctx = await self._start()
            await self.plugin.after_model_callback(
                callback_context=ctx, llm_response=_response("P", partial=True)
            )
            self.assertFalse(_in_framework_call.get())
            await self.plugin.after_model_callback(callback_context=ctx, llm_response=_response())
            self.assertFalse(_in_framework_call.get())

        _run(scenario())

    def test_cleared_by_an_error(self):
        async def scenario():
            ctx = await self._start()
            await self.plugin.on_model_error_callback(
                callback_context=ctx, llm_request=_request(), error=RuntimeError("x")
            )
            self.assertFalse(_in_framework_call.get())

        _run(scenario())

    def test_cleared_by_cancellation(self):
        async def scenario():
            ctx = await self._start()
            await self.plugin.on_model_error_callback(
                callback_context=ctx, llm_request=_request(), error=asyncio.CancelledError()
            )
            self.assertFalse(_in_framework_call.get())

        _run(scenario())

    def test_short_circuited_call_is_cleared_by_the_next_tool(self):
        """Another callback answered the model call: ADK fires neither of ours.
        The tool context ADK copies from there must not inherit the flag."""

        async def scenario():
            await self._start()
            await self.plugin.before_tool_callback(
                tool=_tool(), tool_args={}, tool_context=_tool_ctx("t1")
            )
            self.assertFalse(_in_framework_call.get())
            return self.plugin._runs["inv-1"]

        inv = _run(scenario())
        self.assertEqual(inv.model_calls, {}, "the short-circuited call is not left in flight")

    def test_short_circuited_call_is_cleared_by_the_next_model_call(self):
        async def scenario():
            await self._start()
            ctx = _model_ctx()
            await self.plugin.before_model_callback(callback_context=ctx, llm_request=_request())
            self.assertTrue(_in_framework_call.get())
            await self.plugin.after_model_callback(callback_context=ctx, llm_response=_response())
            # Back to False, not to the True the first call left behind.
            self.assertFalse(_in_framework_call.get())

        _run(scenario())

    def test_short_circuited_call_is_cleared_at_run_end(self):
        """On ADK's non-node path the model callbacks run in the caller's
        context, so a leftover flag would outlive the run."""

        async def scenario():
            await self._start()
            await self.plugin.after_run_callback(invocation_context=_inv())
            self.assertFalse(_in_framework_call.get())

        _run(scenario())

    def test_cleared_at_run_error(self):
        async def scenario():
            await self._start()
            await self.plugin.on_run_error_callback(invocation_context=_inv(), error=ValueError())
            self.assertFalse(_in_framework_call.get())

        _run(scenario())

    def test_an_outer_true_is_preserved(self):
        async def scenario():
            _in_framework_call.set(True)
            ctx = await self._start()
            await self.plugin.after_model_callback(callback_context=ctx, llm_response=_response())
            self.assertTrue(_in_framework_call.get())

        _run(scenario())


# ── Tool calls ────────────────────────────────────────────────────────────────


class TestToolCalls(_Base):
    async def _start(self):
        await self.plugin.before_run_callback(invocation_context=_inv())

    async def _call(self, call_id, q):
        await self.plugin.before_tool_callback(
            tool=_tool(), tool_args={"q": q}, tool_context=_tool_ctx(call_id)
        )

    async def _done(self, call_id, q):
        await self.plugin.after_tool_callback(
            tool=_tool(), tool_args={"q": q}, tool_context=_tool_ctx(call_id), result={"r": q}
        )

    def _pairs(self, state):
        """args -> output for every tool call, as the run records them."""
        return {tc.args: tc.output for tc in state.tool_calls}

    def _check_pairs(self, run_id, expected):
        got = self._pairs(self.rebuilt(run_id))
        for q, out in expected.items():
            self.assertEqual(got.get(f'{{"q": "{q}"}}'), out, f"server-side pairing for {q}")

    def test_calls_that_do_not_overlap_are_reported_as_they_start(self):
        async def scenario():
            await self._start()
            await self._call("t1", "a")
            self.assertEqual(self.types()[-1], EventType.TOOL_CALLED)
            await self._done("t1", "a")
            await self._call("t2", "b")
            self.assertEqual(self.types()[-1], EventType.TOOL_CALLED)
            await self._done("t2", "b")

        _run(scenario())
        self.assertEqual(
            self.types()[1:],
            [EventType.TOOL_CALLED, EventType.TOOL_RESPONDED] * 2,
        )

    def test_different_tools_overlap_without_deferring(self):
        async def scenario():
            await self._start()
            await self.plugin.before_tool_callback(
                tool=_tool("a"), tool_args={}, tool_context=_tool_ctx("t1")
            )
            await self.plugin.before_tool_callback(
                tool=_tool("b"), tool_args={}, tool_context=_tool_ctx("t2")
            )

        _run(scenario())
        self.assertEqual(len(self.of(EventType.TOOL_CALLED)), 2)

    def test_overlapping_same_name_calls_finishing_out_of_order(self):
        async def scenario():
            await self._start()
            await self._call("t1", "a")
            await self._call("t2", "b")
            # The second call's tool.called waits: one open call per name.
            self.assertEqual(len(self.of(EventType.TOOL_CALLED)), 1)
            await self._done("t2", "b")
            await self._done("t1", "a")
            live = {tc.args: tc.output for tc in self.plugin._runs["inv-1"].run.state.tool_calls}
            await self.plugin.after_run_callback(invocation_context=_inv())
            return live

        live = _run(scenario())
        self.assertEqual(live['{"q": "a"}'], '{"r": "a"}')
        self.assertEqual(live['{"q": "b"}'], '{"r": "b"}')
        self._check_pairs(self.plugin.last_run_id, {"a": '{"r": "a"}', "b": '{"r": "b"}'})

    def test_waiting_call_reports_when_the_open_one_finishes(self):
        async def scenario():
            await self._start()
            await self._call("t1", "a")
            await self._call("t2", "b")
            await self._done("t1", "a")
            # b is still running, but its tool.called no longer has to wait.
            called = [e.payload["args"] for e in self.of(EventType.TOOL_CALLED)]
            self.assertEqual(called, ['{"q": "a"}', '{"q": "b"}'])
            await self._done("t2", "b")
            await self.plugin.after_run_callback(invocation_context=_inv())

        _run(scenario())
        self._check_pairs(self.plugin.last_run_id, {"a": '{"r": "a"}', "b": '{"r": "b"}'})

    def test_a_hung_call_does_not_hold_back_the_others(self):
        async def scenario():
            await self._start()
            await self._call("t1", "hang")
            await self._call("t2", "b")
            await self._call("t3", "c")
            await self._done("t3", "c")
            await self._done("t2", "b")
            # t1 never returns. Everything else is already on the wire.
            sent = [(e.event_type, e.payload.get("args")) for e in self.events]
            self.assertIn((EventType.TOOL_CALLED, '{"q": "hang"}'), sent)
            self.assertIn((EventType.TOOL_CALLED, '{"q": "b"}'), sent)
            self.assertIn((EventType.TOOL_CALLED, '{"q": "c"}'), sent)
            self.assertEqual(len(self.of(EventType.TOOL_RESPONDED)), 2)
            run_id = self.plugin._runs["inv-1"].run.run_id
            # Then the invocation is cancelled.
            await self.plugin.on_tool_error_callback(
                tool=_tool(),
                tool_args={},
                tool_context=_tool_ctx("t1"),
                error=asyncio.CancelledError(),
            )
            return run_id

        run_id = _run(scenario())
        state = self.rebuilt(run_id)
        pairs = self._pairs(state)
        self.assertEqual(pairs['{"q": "b"}'], '{"r": "b"}')
        self.assertEqual(pairs['{"q": "c"}'], '{"r": "c"}')
        self.assertIsNone(pairs['{"q": "hang"}'])

    def test_a_hung_waiting_call_still_gets_its_tool_called(self):
        async def scenario():
            await self._start()
            await self._call("t1", "a")
            await self._call("t2", "hang")
            await self._call("t3", "c")
            await self._done("t1", "a")
            await self._done("t3", "c")

        _run(scenario())
        called = [e.payload["args"] for e in self.of(EventType.TOOL_CALLED)]
        self.assertEqual(sorted(called), ['{"q": "a"}', '{"q": "c"}', '{"q": "hang"}'])

    def test_tool_error(self):
        async def scenario():
            await self._start()
            await self._call("t1", "a")
            await self.plugin.on_tool_error_callback(
                tool=_tool(), tool_args={}, tool_context=_tool_ctx("t1"), error=KeyError("k")
            )
            # A later plugin recovered the error; ADK then runs after_tool.
            await self._done("t1", "a")

        _run(scenario())
        responses = self.of(EventType.TOOL_RESPONDED)
        self.assertEqual(len(responses), 1)
        self.assertFalse(responses[0].payload["success"])
        self.assertEqual(responses[0].payload["error"], "KeyError: 'k'")

    def test_cancelled_tool_keeps_its_call_and_gets_no_response(self):
        async def scenario():
            await self._start()
            await self._call("t1", "a")
            await self._call("t2", "b")  # waiting behind t1
            for call_id in ("t2", "t1"):
                await self.plugin.on_tool_error_callback(
                    tool=_tool(),
                    tool_args={},
                    tool_context=_tool_ctx(call_id),
                    error=asyncio.CancelledError(),
                )
            return self.plugin._runs["inv-1"]

        inv = _run(scenario())
        self.assertEqual(len(self.of(EventType.TOOL_CALLED)), 2)
        self.assertEqual(self.of(EventType.TOOL_RESPONDED), [])
        self.assertEqual(inv.run._error_count, 0)
        self.assertEqual(inv.tool_calls, {})

    def test_open_call_at_run_end_is_reported(self):
        async def scenario():
            await self._start()
            await self._call("t1", "a")
            await self._call("t2", "b")
            await self.plugin.after_run_callback(invocation_context=_inv())

        _run(scenario())
        self.assertEqual(len(self.of(EventType.TOOL_CALLED)), 2)
        self.assertEqual(self.types()[-1], EventType.RUN_COMPLETED)


# ── Observe-only and failure isolation ────────────────────────────────────────


class TestObserveOnly(_Base):
    def test_stop_policy_neither_raises_nor_triggers(self):
        self.dt.add_policy(
            name="stop-on-first-tool",
            condition={"trigger": "tool_call_count", "operator": "gte", "value": 1},
            action={"type": "stop"},
        )
        self.dt.add_policy(
            name="log-every-tool",
            condition={"trigger": "tool_call_count", "operator": "gte", "value": 1},
            action={"type": "log"},
        )

        async def scenario():
            p = self.plugin
            await p.before_run_callback(invocation_context=_inv())
            await p.before_tool_callback(tool=_tool(), tool_args={}, tool_context=_tool_ctx("t1"))
            await p.after_tool_callback(
                tool=_tool(), tool_args={}, tool_context=_tool_ctx("t1"), result={}
            )
            ctx = _model_ctx()
            await p.before_model_callback(callback_context=ctx, llm_request=_request())
            await p.after_model_callback(callback_context=ctx, llm_response=_response())
            await p.after_run_callback(invocation_context=_inv())

        _run(scenario())
        self.assertNotIn(EventType.POLICY_TRIGGERED, self.types())
        self.assertEqual(self.types()[-1], EventType.RUN_COMPLETED)

    def test_approval_policy_requests_nothing(self):
        self.dt.add_policy(
            name="gate",
            condition={"trigger": "before_tool_call", "operator": "eq", "value": "wire_money"},
            action={"type": "require_approval", "params": {"timeout_s": 1}},
        )
        requested = []
        self.dt._create_approval_request = lambda *a, **k: requested.append(a) or {"id": 1}

        async def scenario():
            await self.plugin.before_run_callback(invocation_context=_inv())
            await self.plugin.before_tool_callback(
                tool=_tool("wire_money"), tool_args={"amount": 5}, tool_context=_tool_ctx("t1")
            )
            run = self.current_run()
            # Also covers a @dt.tool called from inside an ADK tool.
            await run._enforce_tool_approval_async("wire_money", {})
            run._enforce_tool_approval_sync("wire_money", {})

        _run(scenario())
        self.assertEqual(requested, [])
        self.assertEqual(len(self.of(EventType.TOOL_CALLED)), 1)


class TestNeverRaises(_Base):
    def test_emit_failures_are_swallowed(self):
        def broken(_event):
            raise RuntimeError("emitter down")

        self.dt._emit = broken

        async def scenario():
            p = self.plugin
            ctx = _model_ctx()
            tctx = _tool_ctx("t1")
            results = [
                await p.before_run_callback(invocation_context=_inv()),
                await p.before_model_callback(callback_context=ctx, llm_request=_request()),
                await p.after_model_callback(callback_context=ctx, llm_response=_response()),
                await p.on_model_error_callback(
                    callback_context=ctx, llm_request=_request(), error=RuntimeError()
                ),
                await p.before_tool_callback(tool=_tool(), tool_args={}, tool_context=tctx),
                await p.after_tool_callback(
                    tool=_tool(), tool_args={}, tool_context=tctx, result={}
                ),
                await p.on_tool_error_callback(
                    tool=_tool(), tool_args={}, tool_context=tctx, error=RuntimeError()
                ),
                await p.after_run_callback(invocation_context=_inv()),
                await p.on_run_error_callback(invocation_context=_inv(), error=RuntimeError()),
            ]
            self.assertEqual(results, [None] * len(results))
            self.assertFalse(_in_framework_call.get())

        with self.assertLogs("dunetrace.google_adk", level="WARNING"):
            _run(scenario())

    def test_malformed_arguments_are_swallowed(self):
        async def scenario():
            p = self.plugin
            await p.before_run_callback(invocation_context=_inv())
            await p.before_model_callback(callback_context=_model_ctx(), llm_request=None)
            await p.after_model_callback(callback_context=_model_ctx(), llm_response=None)
            await p.before_tool_callback(tool=None, tool_args=None, tool_context=_tool_ctx("t"))
            await p.after_tool_callback(
                tool=None, tool_args=None, tool_context=_tool_ctx("t"), result=object()
            )
            await p.before_run_callback(invocation_context=None)
            await p.after_run_callback(invocation_context=_inv())

        _run(scenario())
        self.assertEqual(self.types()[-1], EventType.RUN_COMPLETED)


if __name__ == "__main__":
    unittest.main()
