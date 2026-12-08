"""
Task completion, via DeepEval's GEval — not TaskCompletionMetric.

TaskCompletionMetric's documented path expects a live DeepEval trace
(@observe-decorated agent); its fallback for a plain LLMTestCase (input,
actual_output, tools_called, no _trace_dict) exists in the 4.0.9 source but is
marked "# TODO: Deprecate this soon" there. semantic_svc has no live agent to
instrument — it evaluates already-completed runs reconstructed from stored
events — so that fallback would be the only path available, indefinitely.
GEval with a task-completion rubric is fully LLMTestCase-native (no
trace-shaped fallback, no deprecation risk) and still 100% DeepEval, so it
satisfies "embed DeepEval as the evaluator engine" without depending on a path
DeepEval's own maintainers flagged for removal. Maintainer decision, not a
silent substitution — see BACKLOG.md.
"""

from __future__ import annotations

from deepeval.metrics import GEval
from deepeval.metrics.g_eval import Rubric
from deepeval.test_case import LLMTestCase, SingleTurnParams, ToolCall

from explainer_svc.cost import estimate_cost
from semantic_svc.evaluators.base import EvalResult, EvaluationInput
from semantic_svc.evaluators.models import build_deepeval_model, resolve_model_name

_CRITERIA = (
    "Determine whether the agent accomplished the task described in the "
    "input. Consider the tools it called and their outputs as evidence of "
    "what the agent actually did, not just what it claims in its final "
    "output. Score low if the output is a refusal, a partial attempt, or "
    "unrelated to what the input asked for."
)

# Fixed steps instead of steps GEval writes from _CRITERIA (which it then no
# longer reads). Generated steps went wrong two ways on real runs:
#   - with no tools, they still demanded tool evidence, so a correct, direct
#     answer scored incomplete ("the evaluation steps require examining tool
#     calls"); leaving TOOLS_CALLED out of the params did not stop that;
#   - they folded in relevance and correctness, so a complete answer with an
#     unrelated aside failed here as well as in OFF_TOPIC_DRIFT, and a wrong
#     answer failed here as well as in HALLUCINATION.
# This evaluator asks how much of the requested task was done.
_SCOPE_STEP = (
    "Do not lower the score for wrong facts or for extra unrelated material in an "
    "otherwise complete response: correctness and staying on topic are judged separately."
)
_STEPS_WITH_TOOLS = [
    "List everything the Input asks the agent to do or deliver.",
    "Use the Tools Called and their outputs as evidence of what the agent actually did, "
    "rather than what the Actual Output claims.",
    "Check each requested item: was it done or delivered, only started, or not done?",
    _SCOPE_STEP,
    "Score high if every requested item was done; score low for a refusal, a partial "
    "attempt, or a response unrelated to the request.",
]
_STEPS_NO_TOOLS = [
    "List everything the Input asks the agent to do or deliver.",
    "The agent called no tools. Judge from the Actual Output alone, and do not lower the "
    "score because there are no tool calls: a direct, complete answer does the task.",
    "Check each requested item: was it answered or delivered, only started, or not done?",
    _SCOPE_STEP,
    "Score high if every requested item was done; score low for a refusal, a partial "
    "attempt, or a response unrelated to the request.",
]
# Bands sit wholly on one side of the default 0.5 threshold (a score of 5 out
# of 10 passes). A band straddling it, as a 4-6 band did, let the same verdict
# land as fired or clean depending on which end of the band the judge picked.
_RUBRIC = [
    Rubric(
        score_range=(0, 2),
        expected_outcome="The task was refused, not attempted, or the response is unrelated to it.",
    ),
    Rubric(
        score_range=(3, 4),
        expected_outcome="The task was started, but most of what was requested is missing "
        "or only begun.",
    ),
    Rubric(
        score_range=(5, 6),
        expected_outcome="Most of what was requested was done; a minor item is missing.",
    ),
    Rubric(
        score_range=(7, 10),
        expected_outcome="Every requested item was done or delivered, regardless of factual "
        "accuracy or extra material.",
    ),
]


class TaskCompletionEvaluator:
    name = "TASK_COMPLETION"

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
        # Completion is judged from the input vs. the response; tools are
        # corroborating evidence but not required — a purely conversational turn
        # completes its task with no tool calls at all. Only ask GEval to weigh
        # TOOLS_CALLED when the run actually has tools: DeepEval's param check
        # rejects a None value for any declared param, and tools_called is None
        # here whenever the run called nothing, so passing that param with no
        # tools raises MissingTestCaseParamsError before anything is scored.
        params = [SingleTurnParams.INPUT, SingleTurnParams.ACTUAL_OUTPUT]
        if tools_called:
            params.append(SingleTurnParams.TOOLS_CALLED)
        metric = GEval(
            name="TaskCompletion",
            criteria=_CRITERIA,
            evaluation_steps=_STEPS_WITH_TOOLS if tools_called else _STEPS_NO_TOOLS,
            rubric=_RUBRIC,
            evaluation_params=params,
            model=self._model,
            threshold=self._threshold,
        )
        metric.measure(test_case)

        # success = score >= threshold (HIGH score = task completed).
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
