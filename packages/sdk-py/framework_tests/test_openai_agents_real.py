"""DunetraceTracingProcessor and @dt.tool against the installed openai-agents."""

from __future__ import annotations

import asyncio

from conftest import require

require("agents")

from agents import Agent, Runner, function_tool, set_trace_processors  # noqa: E402
from agents.items import ModelResponse  # noqa: E402
from agents.models.interface import Model  # noqa: E402
from agents.usage import Usage  # noqa: E402
from openai.types.responses import (  # noqa: E402
    ResponseFunctionToolCall,
    ResponseOutputMessage,
    ResponseOutputText,
)

from dunetrace.integrations.openai_agents import DunetraceTracingProcessor  # noqa: E402


class _Scripted(Model):
    """Calls wire_money twice in one turn, so two tools run at once, then answers."""

    def __init__(self) -> None:
        self.calls = 0

    async def get_response(self, *args, **kwargs):
        self.calls += 1
        if self.calls == 1:
            output = [
                ResponseFunctionToolCall(
                    arguments=f'{{"amount": {n}}}',
                    call_id=f"c{n}",
                    name="wire_money",
                    type="function_call",
                )
                for n in (1, 2)
            ]
        else:
            text = ResponseOutputText(text="done", type="output_text", annotations=[])
            output = [
                ResponseOutputMessage(
                    id="m", role="assistant", status="completed", type="message", content=[text]
                )
            ]
        return ModelResponse(output=output, usage=Usage(), response_id=None)

    def stream_response(self, *args, **kwargs):
        raise NotImplementedError


def _run(h, gated: bool) -> None:
    def wire_money(amount: int) -> str:
        """Wire money."""
        h.executed.append(amount)
        return f"wired {amount}"

    set_trace_processors([DunetraceTracingProcessor(h.dt, agent_id="a")])
    tool = function_tool(h.dt.tool(wire_money) if gated else wire_money)
    asyncio.run(Runner.run(Agent(name="a", model=_Scripted(), tools=[tool]), "q"))


def _assert_reported_once_each(h) -> None:
    called = [e.payload["args"] for e in h.events if e.event_type.value == "tool.called"]
    assert sorted(called) == ['{"amount": 1}', '{"amount": 2}']
    assert h.count("tool.responded") == 2


def test_a_plain_tool_is_reported_with_its_output(harness):
    h = harness()
    _run(h, gated=False)
    _assert_reported_once_each(h)
    outputs = {e.payload.get("output") for e in h.events if e.event_type.value == "tool.responded"}
    assert outputs == {"wired 1", "wired 2"}


def test_a_gated_tool_is_reported_once_not_twice(harness):
    h = harness("granted")
    h.gate()
    _run(h, gated=True)
    assert sorted(h.executed) == [1, 2]
    _assert_reported_once_each(h)


def test_a_denied_approval_stops_the_tool(harness):
    h = harness("denied")
    h.gate()
    _run(h, gated=True)
    assert h.executed == []
    assert h.count("approval.denied") == 2
