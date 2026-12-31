"""Calibration corpus for COST_BUDGET_EXCEEDED.

The detector compares an estimate with a limit, so what can go wrong is the
estimate. Each run here is labelled from what it really costs, with the dollar
amount worked out by hand rather than by the code under test:

- ``listed``: models in dunetrace.pricing, billed at list price. The estimate
  should match the bill, so the false-positive and recall gates apply here.
- ``estimate gap``: runs whose bill differs from list price, or whose model the
  price table does not know. These are expected to be wrong and are reported
  separately, because no limit can fix them.

    PYTHONPATH=packages/sdk-py python scripts/calibrate_cost_budget_exceeded.py \
        --report scripts/calibration/cost_budget_exceeded_calibration.md

Exit status is non-zero when the listed runs break the gates in
docs/contributing/adding-a-detector.md (false-positive rate < 15%, recall >= 50%)
or an estimate for a listed run is off by more than a tenth of a cent.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, NamedTuple, Tuple

from dunetrace.detectors import CostBudgetExceededDetector
from dunetrace.models import LlmCall, RunState
from dunetrace.policies import compute_run_cost

FP_GATE = 0.15
RECALL_GATE = 0.50
ESTIMATE_TOLERANCE_USD = 0.001


class Run(NamedTuple):
    label: str
    # (model, prompt tokens, completion tokens) per LLM call
    calls: List[Tuple[str, int, int]]
    bill_usd: float  # worked out by hand


LISTED = [
    # Over $0.50.
    Run("long research run, gpt-4o, 12 calls", [("gpt-4o", 24_000, 1_500)] * 12, 0.90),
    Run("one huge document, claude-sonnet-4-5", [("claude-sonnet-4-5", 180_000, 4_000)], 0.60),
    Run("dated model id, claude-opus-4-1", [("claude-opus-4-1-20250805", 30_000, 3_000)], 0.675),
    Run("short gpt-4 run with long answers", [("gpt-4", 2_000, 3_000)] * 3, 0.72),
    Run("reasoning model, o3-pro", [("o3-pro", 8_000, 5_000)], 0.56),
    Run(
        "cheap router, expensive writer",
        [("gpt-4o-mini", 20_000, 500)] * 5 + [("claude-opus-4-1", 20_000, 4_000)],
        0.6165,
    ),
    Run("just over the limit", [("gpt-4o", 100_000, 25_100)], 0.501),
    # At or under $0.50.
    Run("ordinary support run, gpt-4o, 4 calls", [("gpt-4o", 1_500, 150)] * 4, 0.021),
    Run("chat turn, claude-haiku-4-5", [("claude-haiku-4-5", 3_000, 400)], 0.005),
    Run("many tokens on a cheap model", [("gpt-4o-mini", 90_000, 2_000)] * 10, 0.147),
    Run("long run on gpt-5-nano, 60 calls", [("gpt-5-nano", 10_000, 500)] * 60, 0.042),
    Run("medium research run, gpt-4o", [("gpt-4o", 20_000, 1_000)] * 6, 0.36),
    Run("one opus answer", [("claude-opus-4-5", 15_000, 2_000)], 0.125),
    Run("embeddings only", [("mistral-embed", 1_000_000, 0)], 0.10),
    Run("just under the limit", [("gpt-4o", 100_000, 24_900)], 0.499),
    Run("exactly the limit", [("gpt-4o", 200_000, 0)], 0.50),
]

ESTIMATE_GAP = [
    # Anthropic bills a cached prompt read at a tenth of the input price.
    # 10 calls × (20k cached × $0.30/M + 500 out × $15/M) = $0.135
    Run("cached prompt, billed at a tenth", [("claude-sonnet-4-5", 20_000, 500)] * 10, 0.135),
    # Batch APIs bill half of list: $0.90 / 2
    Run("batch API, billed at half", [("gpt-4o", 24_000, 1_500)] * 12, 0.45),
    Run("self-hosted model, no token bill", [("in-house-llm", 300_000, 80_000)], 0.0),
    # A hypothetical unlisted model at $15/M in, $75/M out:
    # 30k × $15/M + 3k × $75/M = $0.675
    Run("expensive model not in the table", [("new-frontier-model", 30_000, 3_000)], 0.675),
]


def _state(run: Run) -> RunState:
    state = RunState(run_id="cal", agent_id="cal", agent_version="v", exit_reason="final_answer")
    state.current_step = len(run.calls)
    state.llm_calls = [
        LlmCall(
            model=model,
            prompt_tokens=prompt,
            completion_tokens=completion,
            finish_reason="stop",
            latency_ms=0,
            step_index=i,
            timestamp=float(i),
        )
        for i, (model, prompt, completion) in enumerate(run.calls, 1)
    ]
    return state


def _rate(num: int, den: int) -> str:
    return f"{num / den:.1%}" if den else "n/a"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()

    detector = CostBudgetExceededDetector()
    limit = detector.MAX_COST_USD
    rows = []
    counts = {"TP": 0, "FP": 0, "FN": 0, "TN": 0}
    mismatches = []
    for group, runs in (("listed", LISTED), ("estimate gap", ESTIMATE_GAP)):
        for run in runs:
            state = _state(run)
            estimate = compute_run_cost(state.llm_calls)
            fired = detector.on_run_completion(state) is not None
            over = run.bill_usd > limit
            outcome = ("T" if fired == over else "F") + ("P" if fired else "N")
            if group == "listed":
                counts[outcome] += 1
                if abs(estimate - run.bill_usd) > ESTIMATE_TOLERANCE_USD:
                    mismatches.append(run.label)
            rows.append(
                f"| {group} | {run.label} | ${run.bill_usd:.4f} | ${estimate:.4f} "
                f"| {'yes' if fired else 'no'} | {outcome} |"
            )
            print(rows[-1])

    tp, fp, fn, tn = (counts[k] for k in ("TP", "FP", "FN", "TN"))
    fp_rate = fp / (fp + tn) if fp + tn else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    ok = fp_rate < FP_GATE and recall >= RECALL_GATE and not mismatches
    summary = (
        f"Listed runs: TP {tp}, FP {fp}, FN {fn}, TN {tn}; recall {_rate(tp, tp + fn)}, "
        f"false-positive rate {_rate(fp, fp + tn)}."
    )
    print(summary, "PASS" if ok else "FAIL", mismatches or "")

    if args.report:
        table = "\n".join(rows)
        args.report.write_text(
            "# COST_BUDGET_EXCEEDED: calibration corpus\n\n"
            "Generated by `PYTHONPATH=packages/sdk-py python "
            "scripts/calibrate_cost_budget_exceeded.py --report "
            "scripts/calibration/cost_budget_exceeded_calibration.md`. Offline and "
            "deterministic.\n\n"
            f"Limit: ${limit:.2f}. Runs are labelled from what they really cost, worked out by "
            "hand.\n\n"
            f"{summary}\n\n"
            f"Gates (docs/contributing/adding-a-detector.md): false-positive rate < {FP_GATE:.0%}, "
            f"recall >= {RECALL_GATE:.0%}. Result: **{'pass' if ok else 'fail'}**.\n\n"
            "| Group | Run | Real cost | Estimate | Fired | Outcome |\n"
            "|---|---|---|---|---|---|\n"
            f"{table}\n\n"
            "## What this does and does not show\n\n"
            "For a listed model at list price the check is arithmetic, so a clean result there "
            "says the pricing and the comparison are right and nothing more.\n\n"
            "The estimate-gap runs are the real limits, and they are kept out of the gate because "
            "no limit fixes them. Caching, batching and self-hosting make the estimate too high, "
            "so the detector can fire on a run that was cheap. An expensive model missing from "
            "`dunetrace/pricing.py` is priced at the default rate, so the detector can miss a run "
            "that was not.\n\n"
            "None of this says how often $0.50 is the right limit for real agents. That needs "
            "real traffic, which is why the detector ships in shadow mode.\n",
            encoding="utf-8",
        )
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
