"""
The parse-time screen for catastrophic-backtracking patterns
(dunetrace/policies/regex_safety.py). The core SDK matches with stdlib ``re``,
which has no timeout, so this screen is what keeps a policy's ``matches``
condition from hanging the customer's agent.
"""

from __future__ import annotations

import re
import time
import unittest

from dunetrace.policies.regex_safety import backtracking_risk

# Each of these takes seconds or longer on stdlib re against a short
# non-matching input.
_CATASTROPHIC = [
    r"(a+)+$",
    r"(a*)*$",
    r"(\w+\s?)*$",
    r"^(a+)+b",
    r"((ab)*)+$",
    r"(x+x+)+y",
    r"(a|aa)+$",
    r"(x\w*|xy)+$",
    r"(\d|\d\d)+x",
    r"(?>(a+)+)$",
]

# Ordinary patterns, including repeated alternations whose branches are told
# apart by what follows them.
_FINE = [
    r"^ord_\d+$",
    r"[a-z]+@[a-z]+\.com",
    r"(foo|bar)+",
    r"(ab?)+",
    r"(\d{3}-)+\d{4}",
    r"(\w|-)+",
    r"(a+){2}",
    r"(?>a+)+",
    r"a++",
    r"(a|ab)*c",
    r"(ab|a)+$",
    r"(\w|\d)+$",
    r"(?i)(a|A)+x",
    r"^(GET|POST|PUT) /api/",
    r"(https?://)?[\w.-]+",
]


class TestBacktrackingRisk(unittest.TestCase):
    def test_catastrophic_shapes_are_flagged(self):
        for pattern in _CATASTROPHIC:
            with self.subTest(pattern=pattern):
                self.assertIsNotNone(backtracking_risk(pattern))

    def test_ordinary_patterns_pass(self):
        for pattern in _FINE:
            with self.subTest(pattern=pattern):
                self.assertIsNone(backtracking_risk(pattern))

    def test_patterns_that_pass_are_fast_on_stdlib_re(self):
        # The screen's whole claim, checked against the engine it protects.
        hostile = ["a" * 28 + "!", "1" * 28 + "!", "ab" * 14 + "!", " " * 28 + "!"]
        for pattern in _FINE:
            compiled = re.compile(pattern)
            for subject in hostile:
                start = time.perf_counter()
                compiled.search(subject)
                self.assertLess(time.perf_counter() - start, 0.05, f"{pattern!r} on {subject!r}")

    def test_invalid_pattern_is_left_to_the_compile_check(self):
        self.assertIsNone(backtracking_risk("(unclosed"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
