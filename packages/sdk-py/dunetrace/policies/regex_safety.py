"""
Static screen for regex patterns that can backtrack catastrophically.

A policy's ``matches`` operator runs inside the customer's agent process, on
every tool call the policy gates. The core SDK is stdlib-only, so the matching
engine there is ``re``, which has no timeout: a pattern like ``(a+)+$`` against
fifty ``a`` characters and a ``!`` does not return. The ``regex`` package's
per-call timeout is used when it happens to be installed, but that is a second
layer. This screen is the first one, and it does not depend on the environment,
so the API (at write time) and every agent (at load) refuse the same patterns.

Two shapes cover the classic exponential cases:

* **Nested unbounded quantifiers** (star height above 1): an unbounded repeat
  (``*``, ``+``, ``{n,}``) inside another, as in ``(a+)+``, ``(a*)*`` or
  ``(\\w+\\s?)*``. ``?`` and fixed counts such as ``{3}`` do not count.
* **Repeated alternation whose branches can match the same next character**,
  as in ``(a|aa)+``. What follows a branch counts: ``(ab|a)+$`` is fine, since
  one branch continues with ``b`` and the other with the next ``a``. So is
  ``(foo|bar)+``. (Python's parser already rewrites ``(\\w|\\d)`` into one
  character class, which is why that shape needs no rule of its own.)

It is deliberately conservative: when it cannot tell, it reports a risk. A
rejected pattern can always be rewritten (``(a+)+`` is ``a+``), whereas an
accepted bad one hangs an agent.
"""

from __future__ import annotations

import re
from typing import List, Optional, Tuple

# Python >= 3.11 (the SDK's floor) ships these as re._parser / re._constants.
from re import _constants as _c  # type: ignore[attr-defined]
from re import _parser as _p  # type: ignore[attr-defined]

__all__ = ["backtracking_risk"]

_ANY = None  # sentinel first-set: "could be any character"
_Intervals = List[Tuple[int, int]]

_REPEATS = {_c.MAX_REPEAT, _c.MIN_REPEAT}
# Possessive repeats and atomic groups never backtrack into themselves.
_ATOMIC = {getattr(_c, "POSSESSIVE_REPEAT", None), getattr(_c, "ATOMIC_GROUP", None)} - {None}

_DIGIT: _Intervals = [(0x30, 0x39)]
_WORD: _Intervals = [(0x30, 0x39), (0x41, 0x5A), (0x5F, 0x5F), (0x61, 0x7A)]
_SPACE: _Intervals = [(0x09, 0x0D), (0x20, 0x20)]
_CATEGORIES = {
    _c.CATEGORY_DIGIT: _DIGIT,
    _c.CATEGORY_WORD: _WORD,
    _c.CATEGORY_SPACE: _SPACE,
}


def backtracking_risk(pattern: str) -> Optional[str]:
    """A sentence describing why ``pattern`` can backtrack catastrophically,
    or None when it has neither risky shape. A pattern that does not compile
    returns None: reporting that is the compile check's job."""
    try:
        tree = _p.parse(pattern)
        flags = re.compile(pattern).flags
    except Exception:
        return None
    return _scan(list(tree), bool(flags & re.IGNORECASE), 0, [], False)


_NESTED = (
    "it nests one unbounded quantifier (*, + or {n,}) inside another, as in (a+)+, "
    "which can take exponential time on a non-matching input. Drop the inner or the "
    "outer quantifier: (a+)+ is a+"
)
_AMBIGUOUS = (
    "it repeats an alternation whose branches can match the same next character, as "
    "in (a|aa)+, which can take exponential time on a non-matching input. Make the "
    "branches start differently, or match the union with one character class"
)


def _unbounded(hi: int) -> bool:
    return hi == _c.MAXREPEAT


def _scan(items, ignorecase: bool, depth: int, follow, repeating: bool) -> Optional[str]:
    """Walk one sequence. ``depth`` counts the unbounded repeats enclosing it,
    ``follow`` is the first-set of whatever can come after the sequence, and
    ``repeating`` says whether it sits inside a repeat that can iterate."""
    for i, (op, av) in enumerate(items):
        after = _with_follow(items[i + 1 :], follow, ignorecase)
        if op in _REPEATS:
            lo, hi, body = av
            inner_depth = depth + (1 if _unbounded(hi) else 0)
            if inner_depth > 1:
                return _NESTED
            body = list(body)
            if hi > 1:
                # One iteration can be followed by another or by what follows
                # the repeat.
                body_first, _ = _first_seq(body, ignorecase)
                reason = _scan(body, ignorecase, inner_depth, _union(body_first, after), True)
            else:
                reason = _scan(body, ignorecase, inner_depth, after, repeating)
        elif op in _ATOMIC:
            # Never backtracked into from outside, so outer quantifiers do not
            # count against what is inside. Its own internals still do.
            body = list(av[-1] if op is not getattr(_c, "ATOMIC_GROUP", None) else av)
            reason = _scan(body, ignorecase, 0, [], False)
        elif op is _c.SUBPATTERN:
            reason = _scan(list(av[-1]), ignorecase, depth, after, repeating)
        elif op is _c.BRANCH:
            branches = [list(b) for b in av[1]]
            reason = None
            if repeating:
                firsts = [_with_follow(b, after, ignorecase) for b in branches]
                if any(
                    _overlap(firsts[x], firsts[y])
                    for x in range(len(firsts))
                    for y in range(x + 1, len(firsts))
                ):
                    reason = _AMBIGUOUS
            for branch in branches:
                reason = reason or _scan(branch, ignorecase, depth, after, repeating)
        elif op in (_c.ASSERT, _c.ASSERT_NOT):
            reason = _scan(list(av[1]), ignorecase, depth, [], False)
        elif op is _c.GROUPREF_EXISTS:
            reason = None
            for branch in av[1:]:
                if branch is not None:
                    reason = reason or _scan(list(branch), ignorecase, depth, after, repeating)
        else:
            reason = None
        if reason:
            return reason
    return None


# ── First sets ────────────────────────────────────────────────────────────────
# The characters a match can begin with, as code-point intervals, or _ANY when
# that cannot be bounded cheaply. Each function also says whether the construct
# can match the empty string ("nullable"), in which case what follows it counts.


def _with_follow(items, follow, ignorecase: bool):
    first, nullable = _first_seq(items, ignorecase)
    return _union(first, follow) if nullable else first


def _first_seq(items, ignorecase: bool):
    acc: Optional[_Intervals] = []
    for op, av in items:
        first, nullable = _first_item(op, av, ignorecase)
        acc = _union(acc, first)
        if not nullable:
            return acc, False
    return acc, True


def _first_item(op, av, ignorecase: bool):
    if op is _c.LITERAL:
        return _fold([(av, av)], ignorecase), False
    if op is _c.IN:
        return _in_set(av, ignorecase), False
    if op in (_c.ANY, _c.NOT_LITERAL):
        return _ANY, False
    if op in (_c.AT, _c.ASSERT, _c.ASSERT_NOT):
        return [], True  # consume nothing
    if op is _c.SUBPATTERN:
        return _first_seq(list(av[-1]), ignorecase)
    if op is getattr(_c, "ATOMIC_GROUP", None):
        return _first_seq(list(av), ignorecase)
    if op is _c.BRANCH:
        acc: Optional[_Intervals] = []
        any_nullable = False
        for branch in av[1]:
            first, nullable = _first_seq(list(branch), ignorecase)
            acc = _union(acc, first)
            any_nullable = any_nullable or nullable
        return acc, any_nullable
    if op in _REPEATS or op is getattr(_c, "POSSESSIVE_REPEAT", None):
        lo, _hi, body = av
        first, nullable = _first_seq(list(body), ignorecase)
        return first, lo == 0 or nullable
    return _ANY, True  # group references and anything unrecognised


def _union(a: Optional[_Intervals], b: Optional[_Intervals]) -> Optional[_Intervals]:
    if a is _ANY or b is _ANY:
        return _ANY
    return a + b


def _in_set(items, ignorecase: bool) -> Optional[_Intervals]:
    out: _Intervals = []
    for op, av in items:
        if op is _c.LITERAL:
            out.append((av, av))
        elif op is _c.RANGE:
            out.append(av)
        elif op is _c.CATEGORY and av in _CATEGORIES:
            out.extend(_CATEGORIES[av])
        else:
            return _ANY  # NEGATE, negated categories, ...
    return _fold(out, ignorecase)


def _fold(intervals: _Intervals, ignorecase: bool) -> _Intervals:
    if not ignorecase:
        return intervals
    letters = [(0x41, 0x5A), (0x61, 0x7A)]
    if any(_overlap(intervals, [span]) for span in letters):
        return intervals + letters  # conservative: any letter, either case
    return intervals


def _overlap(a: Optional[_Intervals], b: Optional[_Intervals]) -> bool:
    if a is _ANY or b is _ANY:
        return True
    return any(lo1 <= hi2 and lo2 <= hi1 for lo1, hi1 in a for lo2, hi2 in b)
