"""DunetraceCrewCallback against the installed crewai.

CrewAI swallows what a hook raises, which a stub does not: that is how a denied
approval came to run the tool anyway.
"""

from __future__ import annotations

import pytest
from conftest import require

require("crewai")

from crewai import Agent, BaseLLM, Crew, Task  # noqa: E402
from crewai.tools import tool  # noqa: E402

from dunetrace.integrations.crewai import DunetraceCrewCallback  # noqa: E402
from dunetrace.policies import PolicyViolation  # noqa: E402


class _Scripted(BaseLLM):
    """Calls wire_money once, then answers. ``native`` picks CrewAI's executor:
    function calling, or the Thought/Action text loop."""

    native: bool = True
    calls: int = 0

    def supports_function_calling(self) -> bool:
        return self.native

    def call(self, messages, tools=None, *args, **kwargs):
        self.calls += 1
        if self.calls > 1:
            return "Thought: I now know the final answer\nFinal Answer: finished"
        if self.native and tools:
            function = {"name": "wire_money", "arguments": '{"amount": 5000}'}
            return [{"id": "c1", "type": "function", "function": function}]
        return 'Thought: go\nAction: wire_money\nAction Input: {"amount": 5000}'


@pytest.fixture(params=[True, False], ids=["native", "react"])
def kickoff(request):
    def run(h):
        @tool("wire_money")
        def wire_money(amount: int) -> str:
            "Wire money."
            h.executed.append(amount)
            return "wired"

        agent = Agent(
            role="r",
            goal="g",
            backstory="b",
            tools=[wire_money],
            llm=_Scripted(model="scripted", native=request.param),
        )
        crew = Crew(agents=[agent], tasks=[Task(description="d", expected_output="e", agent=agent)])
        callback = DunetraceCrewCallback(h.dt, agent_id="a")
        callback.install()
        try:
            with h.dt.run("a"):
                crew.kickoff()
        finally:
            callback.uninstall()

    return run


def test_without_a_policy_the_tool_runs_and_is_recorded(harness, kickoff):
    h = harness()
    kickoff(h)
    assert h.executed == [5000]
    assert (h.count("tool.called"), h.count("tool.responded")) == (1, 1)
    assert h.count("run.completed") == 1


def test_a_denied_approval_stops_the_tool(harness, kickoff):
    h = harness("denied")
    h.gate()
    kickoff(h)
    assert h.executed == []
    assert h.count("approval.denied") == 1


def test_a_granted_approval_runs_it(harness, kickoff):
    h = harness("granted")
    h.gate()
    kickoff(h)
    assert h.executed == [5000]


def test_a_dry_run_changes_nothing(harness, kickoff):
    h = harness("denied")
    h.gate(mode="dry_run")
    kickoff(h)
    assert h.executed == [5000]
    assert h.count("policy.evaluated") == 1


def test_a_stop_ends_the_run(harness, kickoff):
    h = harness()
    h.stop_on_first_tool()
    with pytest.raises(PolicyViolation):
        kickoff(h)
    assert h.executed == []
    assert h.count("run.errored") == 1
