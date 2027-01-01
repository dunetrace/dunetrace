"""DunetracePlugin against the installed google-adk, with a scripted model.

No network and no API keys: models are a BaseLlm subclass, or ADK's real
LiteLlm over a mocked HTTP transport. The LiteLLM check runs in a subprocess,
because it turns on process-global auto-instrumentation.
"""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
from typing import Any, AsyncGenerator, Callable, List, Optional

if __name__ != "__main__":
    from conftest import require

    require("google.adk")

from google.adk.agents import LlmAgent, ParallelAgent, SequentialAgent  # noqa: E402
from google.adk.agents.run_config import RunConfig, StreamingMode  # noqa: E402
from google.adk.apps import App  # noqa: E402
from google.adk.models.base_llm import BaseLlm  # noqa: E402
from google.adk.models.llm_request import LlmRequest  # noqa: E402
from google.adk.models.llm_response import LlmResponse  # noqa: E402
from google.adk.runners import InMemoryRunner  # noqa: E402
from google.adk.tools.agent_tool import AgentTool  # noqa: E402
from google.genai import types  # noqa: E402

from dunetrace import Dunetrace  # noqa: E402
from dunetrace.context import _current_run, _in_framework_call  # noqa: E402
from dunetrace.integrations.google_adk import DunetracePlugin  # noqa: E402
from dunetrace.run_builder import build_run_state  # noqa: E402


# ── A scripted model ──────────────────────────────────────────────────────────


def _text(text: str) -> types.Content:
    return types.Content(role="model", parts=[types.Part(text=text)])


def _calls(*calls: "tuple[str, dict]") -> types.Content:
    return types.Content(
        role="model",
        parts=[
            types.Part(function_call=types.FunctionCall(name=name, args=args, id=f"call-{i}"))
            for i, (name, args) in enumerate(calls)
        ],
    )


class Scripted(BaseLlm):
    """Answers turn N with ``script[N]``: a Content, an exception to raise, or
    ``"hang"``. Records whether auto-instrumentation was switched off for it."""

    model: str = "scripted"
    script: List[Any] = []
    turn: int = 0
    flag_seen: List[bool] = []

    async def generate_content_async(
        self, llm_request: LlmRequest, stream: bool = False
    ) -> AsyncGenerator[LlmResponse, None]:
        self.flag_seen.append(_in_framework_call.get())
        step = self.script[min(self.turn, len(self.script) - 1)]
        self.turn += 1
        if step == "hang":
            await asyncio.Event().wait()
        if isinstance(step, Exception):
            raise step
        usage = types.GenerateContentResponseUsageMetadata(
            prompt_token_count=10, candidates_token_count=2
        )
        if stream:
            first = step.parts[0].text if step.parts and step.parts[0].text else None
            if first:
                yield LlmResponse(content=_text(first[:1]), partial=True)
        yield LlmResponse(content=step, usage_metadata=usage, finish_reason=types.FinishReason.STOP)


# ── Harness ───────────────────────────────────────────────────────────────────


class Harness:
    def __init__(self) -> None:
        self.events: list = []
        self.dt = Dunetrace(endpoint="http://127.0.0.1:9", api_key="k")
        self.dt._emit = self.events.append
        self.dt._refresh_remote_config = lambda *a, **k: None
        self.plugin = DunetracePlugin(self.dt, agent_id="adk", model="scripted")

    def runner(self, agent) -> InMemoryRunner:
        return InMemoryRunner(app=App(name="t", root_agent=agent, plugins=[self.plugin]))

    async def run(self, agent, text="hi", stream=False, runner=None) -> None:
        runner = runner or self.runner(agent)
        session = await runner.session_service.create_session(app_name="t", user_id="u")
        config = RunConfig(streaming_mode=StreamingMode.SSE if stream else StreamingMode.NONE)
        async for _ in runner.run_async(
            user_id="u",
            session_id=session.id,
            run_config=config,
            new_message=types.Content(role="user", parts=[types.Part(text=text)]),
        ):
            pass

    def kinds(self, run_id: Optional[str] = None) -> List[str]:
        return [e.event_type.value for e in self.events if run_id in (None, e.run_id)]

    def of(self, kind: str) -> list:
        return [e for e in self.events if e.event_type.value == kind]

    def run_ids(self) -> List[str]:
        return [e.run_id for e in self.of("run.started")]

    def rebuilt(self, run_id: str):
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


def _go(coro):
    return asyncio.run(coro)


def _tool(name: str, behaviour: Callable[[str], Any], seen: Optional[list] = None):
    async def tool(q: str) -> dict:
        """A tool."""
        if seen is not None:
            seen.append(_in_framework_call.get())
        return await behaviour(q)

    tool.__name__ = name
    return tool


async def _lookup(q: str) -> dict:
    # The first call finishes last, so same-name calls overlap and finish out of order.
    await asyncio.sleep({"a": 0.08, "b": 0.01, "c": 0.03}.get(q, 0))
    if q == "hang":
        await asyncio.Event().wait()
    if q == "boom":
        raise RuntimeError("tool broke")
    return {"answer": q.upper()}


# ── Tests ─────────────────────────────────────────────────────────────────────


def test_run_with_overlapping_same_name_tools():
    h = Harness()
    tool_flags: list = []
    model = Scripted(script=[_calls(("lookup", {"q": "a"}), ("lookup", {"q": "b"})), _text("done")])
    agent = LlmAgent(name="a", model=model, tools=[_tool("lookup", _lookup, tool_flags)])
    _go(h.run(agent, "look up a and b"))

    (run_id,) = h.run_ids()
    assert h.of("run.started")[0].payload["input_text"] == "look up a and b"
    assert h.kinds()[-1] == "run.completed"
    assert h.of("run.completed")[0].payload["exit_reason"] == "final_answer"
    state = h.rebuilt(run_id)
    assert {tc.args: tc.output for tc in state.tool_calls} == {
        '{"q": "a"}': '{"answer": "A"}',
        '{"q": "b"}': '{"answer": "B"}',
    }
    assert [c.finish_reason for c in state.llm_calls] == ["tool_calls", "STOP"]
    assert state.llm_calls[1].output_text == "done"
    assert state.llm_calls[0].prompt_tokens == 10
    # Off for the model call, on again for the tools and after the run.
    assert model.flag_seen == [True, True]
    assert tool_flags == [False, False]
    assert _in_framework_call.get() is False
    assert _current_run.get() is None or _current_run.get()._closed


def test_streaming_records_one_response():
    h = Harness()
    model = Scripted(script=[_text("hello world")])
    _go(h.run(LlmAgent(name="a", model=model), stream=True))
    responses = h.of("llm.responded")
    assert len(responses) == 1
    assert responses[0].payload["output"] == "hello world"


def test_parallel_agents_pair_their_own_model_calls():
    h = Harness()
    left = LlmAgent(name="left", model=Scripted(model="left-model", script=[_text("from left")]))
    right = LlmAgent(
        name="right", model=Scripted(model="right-model", script=[_text("from right")])
    )
    _go(h.run(ParallelAgent(name="par", sub_agents=[left, right])))
    (run_id,) = h.run_ids()
    by_model = {c.model: c.output_text for c in h.rebuilt(run_id).llm_calls}
    assert by_model == {"left-model": "from left", "right-model": "from right"}


def test_agent_tool_runs_as_a_child_run():
    h = Harness()
    helper = LlmAgent(name="helper", model=Scripted(script=[_text("helped")]))
    root = LlmAgent(
        name="root",
        model=Scripted(script=[_calls(("helper", {"request": "x"})), _text("done")]),
        tools=[AgentTool(agent=helper)],
    )
    _go(h.run(root))
    started = h.of("run.started")
    assert len(started) == 2
    parent, child = started
    assert parent.parent_run_id is None
    assert child.parent_run_id == parent.run_id
    assert h.kinds(child.run_id)[-1] == "run.completed"
    assert h.kinds(parent.run_id)[-1] == "run.completed"


def test_model_error_on_the_callers_context_path():
    """SequentialAgent roots take ADK's non-node path, where model callbacks
    run in the caller's own context: the flag must not outlive the failure."""
    h = Harness()
    model = Scripted(script=[RuntimeError("model down")])
    root = SequentialAgent(name="seq", sub_agents=[LlmAgent(name="a", model=model)])

    async def scenario():
        try:
            await h.run(root)
        except Exception:
            pass
        return _in_framework_call.get()

    assert _go(scenario()) is False
    assert model.flag_seen == [True]
    failed = h.of("llm.responded")[0]
    assert failed.payload["finish_reason"] == "error"
    assert "model down" in failed.payload["error"]
    assert h.kinds()[-1] == "run.errored"


def test_tool_error_is_recorded():
    h = Harness()
    model = Scripted(script=[_calls(("lookup", {"q": "boom"})), _text("done")])
    agent = LlmAgent(name="a", model=model, tools=[_tool("lookup", _lookup)])

    async def scenario():
        try:
            await h.run(agent)
        except Exception:
            pass

    _go(scenario())
    response = h.of("tool.responded")[0]
    assert response.payload["success"] is False
    assert "tool broke" in response.payload["error"]


def test_short_circuited_model_call_does_not_leave_the_flag_set():
    """An agent before_model_callback answers the call itself, so ADK fires
    neither after_model nor on_model_error for it."""
    h = Harness()
    model = Scripted(script=[_text("never used")])
    tool_flags: list = []
    answers = [_calls(("lookup", {"q": "a"})), _text("cached answer")]

    def cache(callback_context, llm_request):
        return LlmResponse(content=answers.pop(0))

    child = LlmAgent(
        name="a",
        model=model,
        tools=[_tool("lookup", _lookup, tool_flags)],
        before_model_callback=cache,
    )

    async def scenario():
        await h.run(SequentialAgent(name="seq", sub_agents=[child]))
        return _in_framework_call.get()

    assert _go(scenario()) is False, "leaked into the caller's context"
    assert model.flag_seen == [], "the model was never called"
    assert tool_flags == [False], "leaked into the tool"
    assert len(h.of("llm.called")) == 2
    assert h.of("llm.responded") == []
    assert h.kinds()[-1] == "run.completed"


def test_cancellation_hung_tool_and_the_next_run_in_the_same_task():
    h = Harness()
    script = [
        _calls(("lookup", {"q": "hang"}), ("lookup", {"q": "b"}), ("lookup", {"q": "c"})),
        _text("done"),
    ]
    agent = LlmAgent(name="a", model=Scripted(script=script), tools=[_tool("lookup", _lookup)])
    runner = h.runner(agent)

    async def scenario():
        try:
            async with asyncio.timeout(1.0):
                await h.run(agent, runner=runner)
        except TimeoutError:
            pass
        flag_after_cancel = _in_framework_call.get()
        first = list(h.run_ids())
        # First one in a new task, which inherits the cancelled run from this
        # context; then one in the same task.
        agent.model.script = [_text("new task answer")]
        agent.model.turn = 0
        await asyncio.create_task(h.run(agent, runner=runner))
        agent.model.script = [_text("second answer")]
        agent.model.turn = 0
        await h.run(agent, runner=runner)
        leftover = _current_run.get()
        return flag_after_cancel, first, leftover

    flag_after_cancel, first, leftover = _go(scenario())
    assert flag_after_cancel is False
    first_id = first[0]
    kinds = h.kinds(first_id)
    # No terminal event: ADK reports external cancellation to no run callback.
    assert "run.completed" not in kinds and "run.errored" not in kinds
    # The hung call keeps its tool.called and gets no response; the other two
    # were reported in full while it hung.
    pairs = {tc.args: tc.output for tc in h.rebuilt(first_id).tool_calls}
    assert pairs == {
        '{"q": "hang"}': None,
        '{"q": "b"}': '{"answer": "B"}',
        '{"q": "c"}': '{"answer": "C"}',
    }
    second = [r for r in h.run_ids() if r != first_id]
    assert len(second) == 2
    for run_id in second:
        started = [e for e in h.of("run.started") if e.run_id == run_id][0]
        assert started.parent_run_id is None
        assert h.kinds(run_id)[-1] == "run.completed"
    assert leftover is None or leftover._closed


def test_cancelled_model_call_on_the_callers_context_path():
    h = Harness()
    model = Scripted(script=["hang"])
    root = SequentialAgent(name="seq", sub_agents=[LlmAgent(name="a", model=model)])

    async def scenario():
        try:
            async with asyncio.timeout(0.5):
                await h.run(root)
        except TimeoutError:
            pass
        return _in_framework_call.get()

    assert _go(scenario()) is False
    assert model.flag_seen == [True]
    assert len(h.of("llm.called")) == 1
    assert h.of("llm.responded") == [], "cancellation is not a model failure"


def test_stop_and_approval_policies_are_not_enforced():
    h = Harness()
    h.dt.add_policy(
        name="stop",
        condition={"trigger": "tool_call_count", "operator": "gte", "value": 1},
        action={"type": "stop"},
    )
    h.dt.add_policy(
        name="gate",
        condition={"trigger": "before_tool_call", "operator": "eq", "value": "lookup"},
        action={"type": "require_approval", "params": {"timeout_s": 1}},
    )
    requested: list = []
    h.dt._create_approval_request = lambda *a, **k: requested.append(a) or {"id": 1}
    ran: list = []

    async def lookup(q: str) -> dict:
        ran.append(q)
        return {"answer": q}

    model = Scripted(script=[_calls(("lookup", {"q": "a"})), _text("done")])
    _go(h.run(LlmAgent(name="a", model=model, tools=[_tool("lookup", lookup)])))
    assert ran == ["a"]
    assert requested == []
    assert "policy.triggered" not in h.kinds()
    assert h.kinds()[-1] == "run.completed"


# ── LiteLLM over mocked HTTP, with auto-instrumentation on ────────────────────


def test_litellm_calls_are_recorded_once_with_auto_instrument():
    require("litellm")
    proc = subprocess.run(
        [sys.executable, __file__, "litellm"],
        capture_output=True,
        text=True,
        timeout=300,
        env={**os.environ, "LITELLM_LOCAL_MODEL_COST_MAP": "True", "PYTHONIOENCODING": "utf-8"},
    )
    assert proc.returncode == 0, proc.stderr[-4000:]
    result = json.loads(proc.stdout.strip().splitlines()[-1])

    # auto.py really is live in that process: without the plugin, the same
    # LiteLLM request is recorded as a tool call named after the host.
    assert result["control"] == ["tool.called:api.openai.com", "tool.responded:api.openai.com"]
    for route in ("openai", "anthropic"):
        events = result[route]
        assert events.count("llm.called") == 1, (route, events)
        assert events.count("llm.responded") == 1, (route, events)
        assert not [e for e in events if e.startswith("tool.")], (route, events)
        assert result[f"{route}_runs"] == 1, "no second (implicit) run"
    assert result["http"] == [
        "POST https://api.openai.com/v1/chat/completions",
        "POST https://api.anthropic.com/v1/messages",
        "POST https://api.openai.com/v1/chat/completions",
    ]


def _litellm_main() -> None:
    """Run in a subprocess by the test above; prints one JSON line."""
    import httpx
    import litellm
    from google.adk.models.lite_llm import LiteLlm
    from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler
    from openai import AsyncOpenAI

    seen: list = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(f"{request.method} {request.url}")
        if request.url.host == "api.openai.com":
            return httpx.Response(
                200,
                json={
                    "id": "c1",
                    "object": "chat.completion",
                    "created": 1,
                    "model": "gpt-4o-mini",
                    "choices": [
                        {
                            "index": 0,
                            "finish_reason": "stop",
                            "message": {"role": "assistant", "content": "Paris"},
                        }
                    ],
                    "usage": {"prompt_tokens": 9, "completion_tokens": 1, "total_tokens": 10},
                },
            )
        return httpx.Response(
            200,
            json={
                "id": "m1",
                "type": "message",
                "role": "assistant",
                "model": "claude-sonnet-4-5",
                "content": [{"type": "text", "text": "Paris"}],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 9, "output_tokens": 1},
            },
        )

    def http() -> httpx.AsyncClient:
        return httpx.AsyncClient(transport=httpx.MockTransport(handler))

    h = Harness()
    h.dt.auto_instrument()
    result: dict = {}

    async def route(name: str, model) -> None:
        h.events.clear()
        await h.run(LlmAgent(name="a", model=model))
        result[name] = [
            e.event_type.value for e in h.events if not e.event_type.value.startswith("run.")
        ]
        result[f"{name}_runs"] = len(set(e.run_id for e in h.events))

    async def main() -> None:
        await route(
            "openai",
            LiteLlm(
                model="openai/gpt-4o-mini",
                api_key="sk-test",
                client=AsyncOpenAI(api_key="sk-test", http_client=http()),
            ),
        )
        await route(
            "anthropic",
            LiteLlm(
                model="anthropic/claude-sonnet-4-5",
                api_key="sk-ant-test",
                client=AsyncHTTPHandler(client=http()),
            ),
        )
        h.events.clear()
        with h.dt.run("control"):
            await litellm.acompletion(
                model="openai/gpt-4o-mini",
                api_key="sk-test",
                messages=[{"role": "user", "content": "hi"}],
                client=AsyncOpenAI(api_key="sk-test", http_client=http()),
            )
        result["control"] = [
            f"{e.event_type.value}:{e.payload['tool_name']}"
            for e in h.events
            if e.event_type.value.startswith("tool.")
        ]

    asyncio.run(main())
    result["http"] = seen
    h.dt.shutdown(timeout=1)
    print(json.dumps(result))


if __name__ == "__main__" and sys.argv[1:] == ["litellm"]:
    _litellm_main()
