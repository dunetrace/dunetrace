"""
LlmCall.output_text — typed access to raw LLM output text, plus the
DUNETRACE_OMIT_LLM_OUTPUT_TEXT bandwidth opt-out.

Run: python -m unittest tests.test_llm_output_text -v
"""

from __future__ import annotations

import os
import unittest

from dunetrace import Dunetrace
from dunetrace.models import EventType


def _client():
    c = Dunetrace(api_key="k")
    c._ship = lambda batch: None
    return c


def _last_llm_responded(run):
    return [e for e in run.state.events if e.event_type == EventType.LLM_RESPONDED][-1]


class TestLlmOutputText(unittest.TestCase):
    def tearDown(self):
        os.environ.pop("DUNETRACE_OMIT_LLM_OUTPUT_TEXT", None)

    def test_output_text_populated_on_struct(self):
        c = _client()
        with c.run("a") as run:
            run.llm_called("gpt-4o")
            run.llm_responded(output="the answer is 42", output_length=16)
            self.assertEqual(run.state.llm_calls[-1].output_text, "the answer is 42")
        c.shutdown(timeout=1)

    def test_output_text_none_when_no_output_passed(self):
        c = _client()
        with c.run("a") as run:
            run.llm_called("gpt-4o")
            run.llm_responded(output_length=0)  # no output=
            self.assertIsNone(run.state.llm_calls[-1].output_text)
        c.shutdown(timeout=1)

    def test_output_transmitted_by_default(self):
        c = _client()
        with c.run("a") as run:
            run.llm_called("gpt-4o")
            run.llm_responded(output="hello", output_length=5)
            payload = _last_llm_responded(run).payload
        c.shutdown(timeout=1)
        self.assertEqual(payload.get("output"), "hello")
        self.assertEqual(payload.get("output_length"), 5)

    def test_opt_out_omits_output_from_payload_but_keeps_struct(self):
        os.environ["DUNETRACE_OMIT_LLM_OUTPUT_TEXT"] = "1"
        c = _client()
        with c.run("a") as run:
            run.llm_called("gpt-4o")
            run.llm_responded(output="sensitive text", output_length=14)
            payload = _last_llm_responded(run).payload
            struct_text = run.state.llm_calls[-1].output_text
        c.shutdown(timeout=1)
        # Wire omits the text (bandwidth), but output_length still travels…
        self.assertNotIn("output", payload)
        self.assertEqual(payload.get("output_length"), 14)
        # …and the in-process struct keeps full fidelity for local detectors.
        self.assertEqual(struct_text, "sensitive text")


class TestOutputLengthDefaultsToTheText(unittest.TestCase):
    """output_length used to default to 0 even when output= was passed, so a
    manual caller reporting a real answer fired EMPTY_LLM_RESPONSE (and
    FIRST_STEP_FAILURE on step one). The TypeScript SDK already derived it."""

    def _respond(self, **kwargs):
        c = _client()
        with c.run("a") as run:
            run.llm_called("gpt-4o")
            run.llm_responded(**kwargs)
            payload = _last_llm_responded(run).payload
            struct = run.state.llm_calls[-1].output_length
        c.shutdown(timeout=1)
        return payload.get("output_length"), struct

    def test_length_comes_from_the_text(self):
        self.assertEqual(self._respond(output="hello there"), (11, 11))

    def test_explicit_length_wins(self):
        # e.g. text truncated by the caller, real size known
        self.assertEqual(self._respond(output="hel", output_length=5000), (5000, 5000))

    def test_no_text_is_zero(self):
        self.assertEqual(self._respond(), (0, 0))
        self.assertEqual(self._respond(output=None), (0, 0))

    def test_a_real_answer_does_not_fire_empty_response(self):
        from dunetrace.detectors import EmptyLlmResponseDetector, FirstStepFailureDetector

        c = _client()
        with c.run("a") as run:
            run.llm_called("gpt-4o")
            run.llm_responded(output="You said: book a table.", completion_tokens=7)
            state = run.state
        c.shutdown(timeout=1)
        self.assertIsNone(EmptyLlmResponseDetector().on_run_completion(state))
        self.assertIsNone(FirstStepFailureDetector().on_run_completion(state))


if __name__ == "__main__":
    unittest.main(verbosity=2)
