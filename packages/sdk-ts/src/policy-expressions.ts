/**
 * Expression conditions: a policy's `condition.match` block.
 *
 * Same grammar and same answers as the Python SDK's `policies/expressions.py`
 * and `evaluator.py`, including its value coercions, because one policy guards
 * agents in both. tests/policy-parity.test.ts checks that.
 */

import { compilePolicyRegex } from "./policy-regex.js";

/** Registration refused: the policy could never fire, or its match block is malformed. */
export class PolicyConfigError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "PolicyConfigError";
  }
}

export interface EvaluationContext {
  args?:  Record<string, unknown>;
  run?:   Record<string, unknown>;
  event?: Record<string, unknown>;
}

export interface ComparisonTrace {
  field_path: string;
  operator:   string;
  expected:   unknown;
  actual:     unknown;
  result:     boolean;
  present:    boolean;
}

interface Comparison {
  kind: "cmp";
  fieldPath: string;
  path: string[];
  op: string;
  value: unknown;
  regex?: RegExp;
}

export type Expression = Comparison | { kind: "and" | "or"; children: Expression[] };

const MAX_DEPTH = 3;
const PREFIXES = ["args", "run", "agent", "org", "event"];
const OPERATORS = [
  "eq", "ne", "gt", "gte", "lt", "lte", "in", "not_in", "contains",
  "starts_with", "ends_with", "matches", "exists", "not_exists",
];

const MISSING = Symbol("missing");

export function isPlainMapping(v: unknown): v is Record<string, unknown> {
  return typeof v === "object" && v !== null && !Array.isArray(v);
}

// ── Parsing ───────────────────────────────────────────────────────────────────

export function parseMatchBlock(raw: unknown, policyName = "", depth = 1): Expression {
  const where = policyName ? ` in policy "${policyName}"` : "";
  if (depth > MAX_DEPTH) {
    throw new PolicyConfigError(`Condition nesting exceeds the maximum depth of ${MAX_DEPTH}${where}.`);
  }
  if (!isPlainMapping(raw)) throw new PolicyConfigError(`A condition block must be an object${where}.`);
  const children: Expression[] = [];
  for (const [key, val] of Object.entries(raw)) {
    if (key === "and" || key === "or") {
      if (!Array.isArray(val) || val.length === 0) {
        throw new PolicyConfigError(`"${key}" must be a non-empty list of condition blocks${where}.`);
      }
      children.push({ kind: key, children: val.map(b => parseMatchBlock(b, policyName, depth + 1)) });
    } else {
      children.push(...parseField(key, val, where));
    }
  }
  if (children.length === 0) {
    throw new PolicyConfigError(`Empty condition block${where}: it would match unconditionally.`);
  }
  return children.length === 1 ? children[0] : { kind: "and", children };
}

function parseField(fieldPath: string, comp: unknown, where: string): Comparison[] {
  const path = fieldPath.split(".");
  if (path.length < 2 || path.includes("")) {
    throw new PolicyConfigError(`Field path "${fieldPath}" must be dotted like "args.amount"${where}.`);
  }
  if (!PREFIXES.includes(path[0])) {
    throw new PolicyConfigError(
      `Unknown field path prefix "${path[0]}"${where}. Allowed: ${PREFIXES.join(", ")}.`,
    );
  }
  if (!isPlainMapping(comp) || Object.keys(comp).length === 0) {
    throw new PolicyConfigError(`Field "${fieldPath}" must map to operators like { gt: 10 }${where}.`);
  }
  return Object.entries(comp).map(([opRaw, value]) => {
    const op = opRaw === "neq" ? "ne" : opRaw;
    const bad = (needs: string): never => {
      throw new PolicyConfigError(`Operator "${op}" on "${fieldPath}" requires ${needs}${where}.`);
    };
    if (!OPERATORS.includes(op)) {
      throw new PolicyConfigError(
        `Unknown operator "${opRaw}" for field "${fieldPath}"${where}. Valid: ${OPERATORS.join(", ")}.`,
      );
    }
    if ((op === "in" || op === "not_in") && !Array.isArray(value)) bad("a list");
    if (["starts_with", "ends_with", "matches"].includes(op) && typeof value !== "string") bad("a string");
    const node: Comparison = { kind: "cmp", fieldPath, path, op, value };
    if (op === "matches") {
      try {
        node.regex = compilePolicyRegex(value as string);
      } catch (err) {
        throw new PolicyConfigError(
          `Regex ${JSON.stringify(value)} for "matches" on "${fieldPath}"${where}: ${(err as Error).message}.`,
        );
      }
    }
    return node;
  });
}

export function fieldPrefixes(expr: Expression): Set<string> {
  if (expr.kind === "cmp") return new Set([expr.path[0]]);
  return new Set(expr.children.flatMap(c => [...fieldPrefixes(c)]));
}

// ── Evaluation ────────────────────────────────────────────────────────────────

/** With a `trace`, every comparison is evaluated so the record is complete. */
export function evaluateExpression(
  expr: Expression, ctx: EvaluationContext, trace?: ComparisonTrace[],
): boolean {
  if (expr.kind === "cmp") return compare(expr, ctx, trace);
  if (trace) {
    const results = expr.children.map(c => evaluateExpression(c, ctx, trace));
    return expr.kind === "and" ? results.every(Boolean) : results.some(Boolean);
  }
  return expr.kind === "and"
    ? expr.children.every(c => evaluateExpression(c, ctx))
    : expr.children.some(c => evaluateExpression(c, ctx));
}

function compare(node: Comparison, ctx: EvaluationContext, trace?: ComparisonTrace[]): boolean {
  let actual: unknown = ctx;
  for (const seg of node.path) {
    // An undefined value is absent: JSON, and so the server, never sees it.
    actual = isPlainMapping(actual) && Object.prototype.hasOwnProperty.call(actual, seg)
      ? actual[seg] ?? (actual[seg] === null ? null : MISSING)
      : MISSING;
  }
  const present = actual !== MISSING;
  const result = node.op === "exists" ? present
    : node.op === "not_exists" ? !present
    : present && apply(node, actual);
  trace?.push({
    field_path: node.fieldPath,
    operator:   node.op,
    expected:   node.op === "exists" || node.op === "not_exists" ? null : node.value,
    actual:     present ? actual : "<absent>",
    result,
    present,
  });
  return result;
}

function apply(node: Comparison, a: unknown): boolean {
  const b = node.value;
  switch (node.op) {
    case "eq": return valuesEqual(a, b);
    case "ne": return !valuesEqual(a, b);
    case "gt":
    case "gte":
    case "lt":
    case "lte": {
      const [x, y] = coercePair(a, b);
      return ordered(node.op, x, y);
    }
    case "in": return (b as unknown[]).some(item => valuesEqual(a, item));
    case "not_in": return !(b as unknown[]).some(item => valuesEqual(a, item));
    case "contains":
      if (typeof a === "string") return typeof b === "string" && a.includes(b);
      return Array.isArray(a) && a.some(item => valuesEqual(item, b));
    case "starts_with": return typeof a === "string" && a.startsWith(b as string);
    case "ends_with": return typeof a === "string" && a.endsWith(b as string);
    case "matches": return typeof a === "string" && node.regex!.test(a);
    default: return false;
  }
}

function isNumber(v: unknown): v is number | bigint {
  return typeof v === "number" || typeof v === "bigint";
}

/** What Python's float() makes of a string, or null. Number() differs: it reads
 *  "" as 0 and accepts "0x10". */
function numericString(v: unknown): number | null {
  if (typeof v !== "string") return null;
  const s = v.trim().replace(/(\d)_(?=\d)/g, "$1").toLowerCase();
  if (/^[+-]?(\d+\.?\d*|\.\d+)(e[+-]?\d+)?$/.test(s)) return Number(s);
  const inf = /^([+-]?)inf(inity)?$/.exec(s);
  if (inf) return inf[1] === "-" ? -Infinity : Infinity;
  return /^[+-]?nan$/.test(s) ? NaN : null;
}

/** A number against a numeric string compares as numbers. */
function coercePair(a: unknown, b: unknown): [unknown, unknown] {
  if (isNumber(a) && !isNumber(b)) return [a, numericString(b) ?? b];
  if (isNumber(b) && !isNumber(a)) return [numericString(a) ?? a, b];
  return [a, b];
}

function valuesEqual(a: unknown, b: unknown): boolean {
  if (typeof a === "boolean" || typeof b === "boolean") return a === b;
  if (pythonEquals(a, b)) return true;
  const [x, y] = coercePair(a, b);
  return isNumber(x) && isNumber(y) && x == y; // eslint-disable-line eqeqeq
}

/** Python's ==: numbers by value, True == 1, containers by content. */
export function pythonEquals(a: unknown, b: unknown): boolean {
  if (a == null || b == null) return a == b; // eslint-disable-line eqeqeq
  const scalar = (v: unknown): boolean => isNumber(v) || typeof v === "boolean";
  if (scalar(a) && scalar(b)) return a == b; // eslint-disable-line eqeqeq
  if (Array.isArray(a) && Array.isArray(b)) {
    return a.length === b.length && a.every((v, i) => pythonEquals(v, b[i]));
  }
  if (isPlainMapping(a) && isPlainMapping(b)) {
    const keys = Object.keys(a);
    return keys.length === Object.keys(b).length &&
      keys.every(k => Object.prototype.hasOwnProperty.call(b, k) && pythonEquals(a[k], b[k]));
  }
  return a === b;
}

/** Python's ordering: two numbers (a boolean counts as one) or two strings.
 *  Anything else is a TypeError there and false here; JavaScript would coerce. */
export function ordered(op: string, a: unknown, b: unknown): boolean {
  const comparable = (typeof a === "string" && typeof b === "string") ||
    ([a, b].every(v => isNumber(v) || typeof v === "boolean"));
  if (!comparable) return false;
  const [x, y] = [a as number, b as number];
  return op === "gt" ? x > y : op === "gte" ? x >= y : op === "lt" ? x < y : x <= y;
}
