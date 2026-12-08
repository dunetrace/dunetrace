"""
Which policy acts on a tick, and which policies are in force at all.

Three ways a guardrail used to switch itself off without a sound:

* a matching ``log`` policy took the tick from every enforcing policy at or
  below its priority, for the rest of the run;
* an unknown action type registered cleanly and then did the same;
* a wildcard policy changed or deleted on the server kept its old copy in force
  for one agent while another agent's stale bucket held it.
"""

from __future__ import annotations

import time
import unittest

from dunetrace import Dunetrace, PolicyViolation
from dunetrace.emitters import NoopBatchingEmitter
from dunetrace.policies import Policy, PolicyConfigError, PolicyEngine


def _client() -> Dunetrace:
    return Dunetrace(emitter=NoopBatchingEmitter())


def _tool_calls_before_stop(dt: Dunetrace, calls: int = 30) -> int:
    with dt.run("a") as run:
        try:
            for i in range(calls):
                run.tool_called("search", {"q": i})
                run.tool_responded("search", success=True)
        except PolicyViolation:
            pass
        count = len(run.state.tool_calls)
    return count


class TestLogPoliciesNeverMaskEnforcement(unittest.TestCase):
    def test_equal_priority_log_policy_does_not_mask_a_stop(self):
        dt = _client()
        dt.add_policy(
            "log-over-5",
            {"trigger": "tool_call_count", "operator": "gt", "value": 5},
            {"type": "log"},
        )
        dt.add_policy(
            "stop-over-10",
            {"trigger": "tool_call_count", "operator": "gt", "value": 10},
            {"type": "stop"},
        )
        self.assertEqual(_tool_calls_before_stop(dt), 11)
        dt.shutdown(timeout=1)

    def test_degraded_remote_policy_does_not_mask_the_customers_own_stop(self):
        # No policy secret, so this remote stop is downgraded to log. It used
        # to silence the in-process stop below it, which is never downgraded.
        dt = _client()
        dt._policy_engine.load(
            [
                {
                    "id": 7,
                    "agent_id": "*",
                    "name": "remote-cap",
                    "priority": 50,
                    "enabled": True,
                    "condition": {"trigger": "tool_call_count", "operator": "gt", "value": 3},
                    "action": {"type": "stop"},
                }
            ],
            agent_id="a",
        )
        dt.add_policy(
            "local-hard-cap",
            {"trigger": "tool_call_count", "operator": "gt", "value": 10},
            {"type": "stop"},
        )
        self.assertEqual(_tool_calls_before_stop(dt), 11)
        dt.shutdown(timeout=1)

    def test_log_policy_still_fires_on_the_tick_the_stop_wins(self):
        dt = _client()
        dt.add_policy(
            "audit",
            {"trigger": "tool_call_count", "operator": "gt", "value": 0},
            {"type": "log"},
            priority=1,
        )
        dt.add_policy(
            "cap",
            {"trigger": "tool_call_count", "operator": "gt", "value": 2},
            {"type": "stop"},
            priority=2,
        )
        with dt.run("a") as run:
            with self.assertRaises(PolicyViolation):
                for i in range(5):
                    run.tool_called("search", {"q": i})
            fired = [
                e.payload["policy_name"]
                for e in run.state.events
                if e.event_type.value == "policy.triggered"
            ]
        # audit fires on every tick, including the third, where cap stops the run.
        self.assertEqual(fired, ["audit", "audit", "audit", "cap"])
        dt.shutdown(timeout=1)


class TestUnknownActionTypesAreRefused(unittest.TestCase):
    def test_add_policy_rejects_a_typo(self):
        dt = _client()
        with self.assertRaises(PolicyConfigError) as ctx:
            dt.add_policy(
                "typo",
                {"trigger": "tool_call_count", "operator": "gt", "value": 2},
                {"type": "stopp"},
            )
        self.assertIn("'stop'", str(ctx.exception))  # the did-you-mean hint
        dt.shutdown(timeout=1)

    def test_remote_policy_with_unknown_action_is_not_installed(self):
        engine = PolicyEngine()
        engine.load(
            [
                {
                    "id": 1,
                    "agent_id": "*",
                    "name": "from-the-future",
                    "enabled": True,
                    "condition": {"trigger": "tool_call_count", "operator": "gt", "value": 2},
                    "action": {"type": "teleport"},
                }
            ],
            agent_id="a",
        )
        self.assertEqual(len(engine), 0)

    def test_missing_type_still_means_log(self):
        p = Policy(
            name="p", condition={"trigger": "step_count", "operator": "gt", "value": 1}, action={}
        )
        self.assertEqual(p.action.get("type", "log"), "log")


def _wildcard(value, **over):
    d = {
        "id": 1,
        "agent_id": "*",
        "name": "cap",
        "enabled": True,
        "condition": {"trigger": "tool_call_count", "operator": "gt", "value": value},
        "action": {"type": "log"},
    }
    d.update(over)
    return d


class TestWildcardPoliciesFollowTheFreshestFetch(unittest.TestCase):
    def _values(self, engine):
        return [(p.id, p.condition["value"]) for p in engine._policies]

    def test_a_changed_threshold_reaches_every_agent(self):
        engine = PolicyEngine()
        engine.load([_wildcard(5)], agent_id="agent-a")
        engine.load([_wildcard(50)], agent_id="agent-b")
        self.assertEqual(self._values(engine), [(1, 50)])

    def test_a_deleted_policy_stops_enforcing(self):
        engine = PolicyEngine()
        engine.load([_wildcard(5)], agent_id="agent-a")
        engine.load([], agent_id="agent-b")
        self.assertEqual(self._values(engine), [])

    def test_agent_specific_policies_survive_another_agents_fetch(self):
        engine = PolicyEngine()
        own = _wildcard(5, id=2, agent_id="agent-a", name="a-only")
        engine.load([own, _wildcard(7)], agent_id="agent-a")
        engine.load([_wildcard(7)], agent_id="agent-b")
        self.assertEqual(sorted(self._values(engine)), [(1, 7), (2, 5)])

    def test_an_older_cached_bundle_does_not_override_a_fresh_one(self):
        engine = PolicyEngine()
        engine.load([_wildcard(50)], agent_id="agent-a")  # fresh, now
        engine.load([_wildcard(5)], agent_id="agent-c", loaded_at=time.time() - 3600)  # disk cache
        self.assertEqual(self._values(engine), [(1, 50)])


if __name__ == "__main__":
    unittest.main(verbosity=2)
