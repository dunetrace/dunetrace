"""
TASK_UNDERSTANDING_FAILURE — the agent solved the wrong problem. Its response is
aimed at a different task than the user actually asked for.

Run-level, so it wraps plain GEval exactly like TaskCompletionEvaluator (same
LLMTestCase-native, no-deprecated-fallback reasoning that evaluator's docstring
lays out).

Three-way distinction the criteria is worded to hold:
  - HALLUCINATION is about factuality (did it state unsupported things).
  - TASK_COMPLETION is about thoroughness (did it fully do the RIGHT task, or
    only partially).
  - TASK_UNDERSTANDING_FAILURE is about WHICH task: the agent aimed at a
    different task than asked. A perfect, fully-complete answer to the wrong
    question fails this evaluator while passing the other two; a partial attempt
    at the RIGHT task passes this one and is TASK_COMPLETION's concern.

Same polarity as the rest of the package: HIGH score = healthy (right task),
fired = not metric.success, confidence = 1 - score.
"""

from __future__ import annotations

from deepeval.metrics import GEval
from deepeval.metrics.g_eval import Rubric
from deepeval.test_case import LLMTestCase, SingleTurnParams, ToolCall

from explainer_svc.cost import estimate_cost
from semantic_svc.evaluators.base import EvalResult, EvaluationInput
from semantic_svc.evaluators.models import build_deepeval_model, resolve_model_name

_CRITERIA = (
    "Determine whether the agent's response addresses the SAME task the user "
    "actually requested, or a DIFFERENT one. This is about which task the agent "
    "chose to do, not how completely it did it. Score LOW when the agent "
    "answered a different question or performed a different task than asked (for "
    "example: the user asked about pricing and the agent described features, or "
    "the user asked to schedule a meeting and the agent explained scheduling "
    "best practices). Score HIGH when the response is aimed at the task the user "
    "asked for, even if it is incomplete — a partial attempt at the RIGHT task "
    "is not a task-understanding failure. If the request was genuinely ambiguous "
    "and the agent picked a reasonable interpretation, score HIGH; handling "
    "ambiguity reasonably is not a failure. Do not consider factual accuracy: "
    "a response aimed at the right task scores HIGH even if its facts are "
    "wrong, because factuality is judged by a separate check."
)

# Fixed steps instead of steps GEval writes from the rubric. With generated
# steps the judge said an answer "addressed the correct task" and still failed
# it for wrong facts: the rubric's "do not consider factual accuracy" did not
# survive step generation. HALLUCINATION owns factuality and TASK_COMPLETION
# owns thoroughness; this evaluator only asks which task was attempted. With
# steps given, GEval no longer reads _CRITERIA, so the steps carry the whole
# boundary.
_EVALUATION_STEPS = [
    "Identify the task the user asked for in the Input.",
    "Identify the task the Actual Output is working on, even if it has only started it "
    "or stopped partway.",
    "Judge only whether these are the same task. This check is not about how much of the "
    "task was done or whether its facts are right: an incomplete attempt and wrong facts "
    "are judged separately and must not lower the score.",
    "A first step toward the requested task (such as looking something up before acting), "
    "a partial attempt, or a reasonable reading of an ambiguous request all count as the "
    "same task and score high.",
    "Score low only if the Actual Output is working on a different task than the one "
    "requested, such as answering a different question or performing a different action.",
]

# Score anchors, so that "the right task, done partly" cannot land in a low band.
# Two bands, not three: a middle band worded "mainly a different task, touching
# the requested one only in passing" was quoted back verbatim by the judge for
# a flight search that never booked.
# Bands sit wholly on one side of the default 0.5 threshold (a score of 5 out
# of 10 passes). A band straddling it, as a 4-6 band did, let the same verdict
# land as fired or clean depending on which end of the band the judge picked.
_RUBRIC = [
    Rubric(
        score_range=(0, 4),
        expected_outcome="The response works on a different task than the one requested, "
        "such as answering a different question or performing a different action. A first "
        "step, a search, or a partial attempt at the requested task does not belong here.",
    ),
    Rubric(
        score_range=(5, 10),
        expected_outcome="The response works on the requested task, including when it has "
        "only taken a first step or made a partial attempt, and whether or not its facts "
        "are right.",
    ),
]


class TaskUnderstandingFailureEvaluator:
    name = "TASK_UNDERSTANDING_FAILURE"

    def __init__(self, provider: str, model_name: str | None = None, threshold: float = 0.5):
        self._model_name = resolve_model_name(provider, model_name)
        self._model = build_deepeval_model(provider, self._model_name)
        self._threshold = threshold

    def evaluate(self, run: EvaluationInput) -> EvalResult:
        tools_called = [
            ToolCall(name=t.name, input_parameters=t.input_parameters, output=t.output)
            for t in run.tools_called
        ]
        test_case = LLMTestCase(
            input=run.input_text,
            actual_output=run.actual_output,
            tools_called=tools_called or None,
        )
        # Task understanding is judged from the input vs. the response; tools are
        # useful context but not required. Only ask GEval to weigh TOOLS_CALLED
        # when the run actually has tools — passing that param with no tools raises.
        params = [SingleTurnParams.INPUT, SingleTurnParams.ACTUAL_OUTPUT]
        if tools_called:
            params.append(SingleTurnParams.TOOLS_CALLED)
        metric = GEval(
            name="TaskUnderstandingFailure",
            criteria=_CRITERIA,
            evaluation_steps=_EVALUATION_STEPS,
            rubric=_RUBRIC,
            evaluation_params=params,
            model=self._model,
            threshold=self._threshold,
        )
        metric.measure(test_case)

        score = metric.score if metric.score is not None else 1.0
        prompt_tokens = metric.input_tokens or 0
        completion_tokens = metric.output_tokens or 0
        return EvalResult(
            evaluator=self.name,
            fired=not metric.success,
            confidence=round(1.0 - score, 4),
            reasoning=metric.reason or "",
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            cost_usd=estimate_cost(self._model_name, prompt_tokens, completion_tokens),
        )
