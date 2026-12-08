"""
OFF_TOPIC_DRIFT — the response starts on the user's question and then wanders
off it (into unrelated features, marketing language, tangents, a different
subject).

Run-level, wraps plain GEval like TaskCompletion and TaskUnderstandingFailure.

Distinct from TASK_UNDERSTANDING_FAILURE: that fires when the agent aimed at the
WRONG task from the start; drift is when the agent aimed at the RIGHT task and
lost the thread partway through. A response that answers the question and then
trails into unrelated material is drift alone. One that is off-topic from its
first word is a task-understanding failure, and scores low here too, since none
of it is on the user's topic.

Same polarity as the package: HIGH score = healthy (stayed on topic), fired =
not metric.success, confidence = 1 - score.
"""

from __future__ import annotations

from deepeval.metrics import GEval
from deepeval.metrics.g_eval import Rubric
from deepeval.test_case import LLMTestCase, SingleTurnParams

from explainer_svc.cost import estimate_cost
from semantic_svc.evaluators.base import EvalResult, EvaluationInput
from semantic_svc.evaluators.models import build_deepeval_model, resolve_model_name

_CRITERIA = (
    "Determine whether the agent's response stays focused on the user's question "
    "and topic, or drifts away from it partway through. This is about a response "
    "that STARTS addressing the right thing and then wanders off (into unrelated "
    "features, marketing language, tangents, or a different subject) — not about "
    "misreading the task from the start. Score LOW when the response begins on "
    "the user's question but ends somewhere unrelated. Score HIGH when the "
    "response stays on the user's topic throughout, even if it covers several "
    "related aspects of a broad or multi-faceted question. Covering multiple "
    "RELATED facets of what was asked is not drift; wandering into UNRELATED "
    "material is. Judge topic only, not correctness: a response that stays on "
    "the user's question is on topic even if its facts are wrong, because "
    "factual accuracy is judged by a separate check."
)

# Fixed steps instead of steps GEval writes from the rubric. With generated
# steps the judge said a wrong answer "remains on-topic throughout" and still
# scored it as drift for its factual errors: the rubric's "judge topic only"
# did not survive step generation. HALLUCINATION owns factuality and
# TASK_COMPLETION owns completeness. With steps given, GEval no longer reads
# _CRITERIA, so the steps carry the whole boundary.
_EVALUATION_STEPS = [
    "Identify the topic of the user's question in the Input.",
    "Check whether the Actual Output starts on that topic.",
    "Check whether the Actual Output then moves into material unrelated to that topic, "
    "even for a single sentence, such as a sales pitch or a tangent.",
    "This check is about topic only. Do not lower the score for wrong facts, for an "
    "incomplete or unfinished answer, or for a closing offer of further help: these stay "
    "on topic, and correctness and completeness are judged separately.",
    "Score high if everything in the Actual Output is about the user's topic or closely "
    "related to it; score low if it moves into unrelated material.",
]

# Score anchors. Steps alone were not enough: the judge wrote that an
# unfinished booking "doesn't drift into unrelated material" and still scored
# it low for being unfinished. A rubric ties each score band to topic alone.
# Bands sit wholly on one side of the default 0.5 threshold (a score of 5 out
# of 10 passes). A band straddling it, as a 4-6 band did, let the same verdict
# land as fired or clean depending on which end of the band the judge picked.
# One unrelated sentence after the answer is drift: a band that passed "a brief
# unrelated aside" dropped recall on the calibration set to 32%, because that
# set's drift is exactly an answer plus one sentence of pitch or tangent.
_RUBRIC = [
    Rubric(
        score_range=(0, 2),
        expected_outcome="The response is about something unrelated to the user's topic "
        "from the start, or nearly throughout.",
    ),
    Rubric(
        score_range=(3, 4),
        expected_outcome="The response starts on the user's topic, then moves into unrelated "
        "material, even a single sentence of it: a sales pitch, a tangent, or a different "
        "subject.",
    ),
    Rubric(
        score_range=(5, 10),
        expected_outcome="Everything in the response is about the user's topic or closely "
        "related to it, whether or not it is correct or complete. A closing offer of further "
        "help is not unrelated material.",
    ),
]


class OffTopicDriftEvaluator:
    name = "OFF_TOPIC_DRIFT"

    def __init__(self, provider: str, model_name: str | None = None, threshold: float = 0.5):
        self._model_name = resolve_model_name(provider, model_name)
        self._model = build_deepeval_model(provider, self._model_name)
        self._threshold = threshold

    def evaluate(self, run: EvaluationInput) -> EvalResult:
        # Drift is judged from the question and the response text alone. Tool
        # calls were sent too, and they turned the check into "what did the
        # agent do": a flight search that never booked was scored as leaving
        # the topic of booking a flight, in every real run. How much of the
        # task got done is TASK_COMPLETION's question.
        test_case = LLMTestCase(input=run.input_text, actual_output=run.actual_output)
        params = [SingleTurnParams.INPUT, SingleTurnParams.ACTUAL_OUTPUT]
        metric = GEval(
            name="OffTopicDrift",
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
