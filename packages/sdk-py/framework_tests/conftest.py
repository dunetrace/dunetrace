"""Policies against the real frameworks, with a scripted model.

Kept out of ``tests/``: those modules put stub ``crewai`` and ``agents`` packages
in ``sys.modules``, and a process gets one or the other.
"""

from __future__ import annotations

import importlib.util
import os

import pytest

os.environ.update(
    CREWAI_DISABLE_TELEMETRY="true",
    CREWAI_TRACING_ENABLED="false",
    OTEL_SDK_DISABLED="true",
    OPENAI_API_KEY="unused",
)
for _name in [k for k in os.environ if k.startswith("DUNETRACE_") and "REQUIRE" not in k]:
    del os.environ[_name]


def require(module: str) -> None:
    """Skip the calling module when a framework is missing, unless CI says it
    must be there."""
    try:
        spec = importlib.util.find_spec(module)
    except ModuleNotFoundError as exc:
        # A dotted name imports its parent first: "google.adk" with no
        # "google" package installed is absent. A parent that fails on some
        # other import is broken, and that error is the one to report.
        if not exc.name or not f"{module}.".startswith(f"{exc.name}."):
            raise
        spec = None
    if spec is not None:
        return
    if os.environ.get("DUNETRACE_REQUIRE_FRAMEWORKS"):
        raise RuntimeError(f"{module} is not installed")
    pytest.skip(f"{module} is not installed", allow_module_level=True)


class Harness:
    """A client whose events are kept and whose approvals are already decided."""

    def __init__(self, decision: str) -> None:
        from dunetrace import Dunetrace

        self.events: list = []
        self.executed: list = []
        self.dt = Dunetrace(endpoint="http://127.0.0.1:9", api_key="k")
        self.dt._emit = self.events.append
        self.dt._create_approval_request = lambda *a, **k: {"id": 1, "status": "pending"}
        self.dt._get_approval = lambda _id: {"id": 1, "status": decision}

    def gate(self, mode: str = "enforcing") -> None:
        self.dt.add_policy(
            name="gate",
            condition={"trigger": "before_tool_call", "operator": "eq", "value": "wire_money"},
            action={"type": "require_approval", "params": {"timeout_s": 1}},
            mode=mode,
        )

    def stop_on_first_tool(self) -> None:
        self.dt.add_policy(
            name="stop",
            condition={"trigger": "tool_call_count", "operator": "gte", "value": 1},
            action={"type": "stop"},
        )

    def count(self, event_type: str) -> int:
        return sum(e.event_type.value == event_type for e in self.events)


@pytest.fixture
def harness():
    made = []

    def make(decision: str = "denied") -> Harness:
        made.append(Harness(decision))
        return made[-1]

    yield make
    for h in made:
        h.dt.shutdown(timeout=1)
