"""
Every run asks the server for its agent's policies, whoever built it.

Only ``dt.run()`` used to, so a policy created in the dashboard never reached an
agent instrumented with the OpenAI Agents processor, a standalone LangChain
callback or the Hermes plugin.
"""

from __future__ import annotations

import unittest
from unittest.mock import patch

from dunetrace import Dunetrace
from dunetrace.integrations.hermes import DunetraceHermesPlugin
from dunetrace.run_context import RunContext


class TestPolicyFetch(unittest.TestCase):
    def setUp(self):
        self.dt = Dunetrace(endpoint="http://127.0.0.1:9", api_key="k")
        self.dt._emit = lambda event: None
        self.addCleanup(self.dt.shutdown, timeout=1)
        # Started, not run: what is under test is that a run asks.
        thread = patch("dunetrace.client.Thread").start()
        self.addCleanup(patch.stopall)
        self.fetched = lambda: [c.kwargs["args"][0] for c in thread.call_args_list]

    def test_a_run_an_integration_builds(self):
        RunContext(self.dt, "a", "v", [], "")
        self.assertEqual(self.fetched(), ["a"])

    def test_dt_run_asks_once(self):
        with self.dt.run("a"):
            pass
        self.assertEqual(self.fetched(), ["a"])

    def test_a_hermes_turn(self):
        plugin = DunetraceHermesPlugin(self.dt, agent_id="h")
        plugin._pre_llm_call(turn_id="t", user_message="hi")
        self.assertEqual(self.fetched(), ["h"])

    def test_a_client_without_the_method_still_runs(self):
        RunContext(object(), "a", "v", [], "")


if __name__ == "__main__":
    unittest.main()
