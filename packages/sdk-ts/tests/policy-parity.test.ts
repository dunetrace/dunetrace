/** The TypeScript policy logic against answers generated from the Python SDK.
 *  Regenerate with `python scripts/gen_ts_policies.py`. */

import { readFileSync } from "node:fs";
import { join } from "node:path";
import { describe, expect, it } from "vitest";

import { PolicyConfigError, Policy, parsePolicyBundle, policyCanonical, signatureProblem } from "../src/policies.js";
import { evaluateExpression, parseMatchBlock } from "../src/policy-expressions.js";
import { compilePolicyRegex } from "../src/policy-regex.js";
import { estimateCost } from "../src/pricing.js";

const fixture = JSON.parse(readFileSync(join(__dirname, "fixtures/policy-parity.json"), "utf8"));

/** Report every disagreement at once: `[input, python, typescript]`. */
function disagreements<T>(cases: T[], python: (c: T) => unknown, typescript: (c: T) => unknown): unknown[] {
  return cases
    .map(c => [c, python(c), typescript(c)])
    .filter(([, p, t]) => JSON.stringify(p) !== JSON.stringify(t));
}

function orError(fn: () => unknown): unknown {
  try {
    return fn();
  } catch (err) {
    if (err instanceof PolicyConfigError) return "error";
    throw err;
  }
}

describe("agrees with the Python SDK on", () => {
  it("which patterns are allowed, and what they match", () => {
    expect(fixture.regexes.length).toBeGreaterThan(40);
    expect(disagreements(
      fixture.regexes,
      (c: any) => (c.ok ? c.hits : "refused"),
      (c: any) => {
        let re: RegExp;
        try { re = compilePolicyRegex(c.pattern); } catch { return "refused"; }
        return fixture.regexSubjects.map((s: string) => re.test(s));
      },
    )).toEqual([]);
  });

  it("expression conditions", () => {
    expect(fixture.expressions.length).toBeGreaterThan(2000);
    expect(disagreements(
      fixture.expressions,
      ([, answer]: any) => answer,
      ([block]: any) => orError(() => evaluateExpression(parseMatchBlock(block), fixture.context)),
    )).toEqual([]);
  });

  it("which policies are accepted, and when they fire", () => {
    const metrics = {
      tool_call_count: 5, step_count: 0, cost_usd: 0.25, error_count: 1, finish_reason: "length", llm_latency_ms: null,
    };
    expect(disagreements(
      fixture.policies,
      (c: any) => c.fires,
      (c: any) => orError(() =>
        new Policy({ name: "p", condition: c.condition, action: c.action })
          .evaluate(metrics, { run: { step_count: 0 } }).fired),
    )).toEqual([]);
  });

  it("the text a signature covers, and the signature", () => {
    for (const { wire, canonical } of fixture.signed) {
      const raw = parsePolicyBundle(wire).raw as Record<string, unknown>;
      const { sig_version, mode } = JSON.parse(wire);
      expect(policyCanonical(raw, sig_version, mode ?? "enforcing")).toBe(canonical);
      expect(signatureProblem(raw, "s3cret")).toBeNull();
      expect(signatureProblem(raw, "other")).toMatch(/does not match/);
    }
  });

  it("prices", () => {
    for (const [model, cost] of fixture.prices) expect(estimateCost(model, 1000, 500), model).toBeCloseTo(cost, 12);
  });
});
