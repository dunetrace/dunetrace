/**
 * Runtime policies: condition → action, checked in the agent's process while a
 * run executes. A port of the Python SDK's `dunetrace/policies`, so a policy
 * written once behaves the same in both; tests/policy-parity.test.ts checks it.
 *
 * Not ported: the `signal` trigger. It needs the in-process detectors, which
 * only the Python SDK has, so a policy using it is refused here with a message.
 */

import { createHmac, timingSafeEqual } from "node:crypto";

import {
  PolicyConfigError,
  evaluateExpression,
  fieldPrefixes,
  isPlainMapping,
  ordered,
  parseMatchBlock,
  pythonEquals,
  type ComparisonTrace,
  type EvaluationContext,
  type Expression,
} from "./policy-expressions.js";

export { PolicyConfigError };

export type PolicyTrigger =
  | "tool_call_count" | "step_count" | "cost_usd" | "error_count"
  | "finish_reason" | "llm_latency_ms" | "before_tool_call" | "expression";

export interface PolicyCondition {
  trigger:   PolicyTrigger;
  /** Default "gt". */
  operator?: "gt" | "gte" | "lt" | "lte" | "eq" | "neq" | "contains";
  value?:    unknown;
  /** Expression block, e.g. `{ "args.amount": { gt: 10000 } }`. ANDed with the trigger. */
  match?:    Record<string, unknown>;
}

export type PolicyActionType =
  | "log" | "stop" | "switch_model" | "inject_prompt" | "stop_current_tts"
  | "escalate_to_human" | "inject_recovery_prompt" | "slow_response_pace" | "require_approval";

export interface PolicyAction {
  type:    PolicyActionType;
  params?: Record<string, unknown>;
}

export type PolicyMode = "enforcing" | "dry_run";

export interface PolicyOptions {
  name:      string;
  condition: PolicyCondition;
  action:    PolicyAction;
  /** `"*"` (default) applies to every agent. */
  agentId?:  string;
  /** Lower numbers win. Default 100. */
  priority?: number;
  enabled?:  boolean;
  /** `"dry_run"` records what the policy would have done and does nothing. */
  mode?:     PolicyMode;
}

export type Metrics = Partial<Record<PolicyTrigger, unknown>>;

/** A `stop` policy fired. */
export class PolicyViolation extends Error {
  constructor(readonly policyName: string, readonly action: PolicyAction, message: string) {
    super(message);
    this.name = "PolicyViolation";
  }
}

/** A gated tool call was not approved: a human denied it, nobody decided in time,
 *  or the approval could not be requested. The tool did not run. */
export class ApprovalDenied extends Error {
  constructor(
    readonly toolName: string,
    readonly status: "denied" | "timeout" | "error" | string,
    readonly approvalId: number,
    /** What the human wrote. Feed it into the next step to act on a correction. */
    readonly note: string | null = null,
    readonly decidedBy: string | null = null,
    message = "",
  ) {
    super(message ||
      `Approval for tool '${toolName}' was not granted (status: ${status}${note ? `; note: ${note}` : ""})`);
    this.name = "ApprovalDenied";
  }
}

/** The two errors a policy raises on purpose. Instrumentation swallows its own
 *  failures, never these: swallowing one lets the blocked tool run. */
export function isPolicyError(err: unknown): err is PolicyViolation | ApprovalDenied {
  return err instanceof PolicyViolation || err instanceof ApprovalDenied;
}

const TRIGGERS: readonly string[] = [
  "tool_call_count", "step_count", "cost_usd", "error_count",
  "finish_reason", "llm_latency_ms", "before_tool_call", "expression",
];
const OPERATORS: readonly string[] = ["gt", "gte", "lt", "lte", "eq", "neq", "contains"];
const ACTIONS: readonly string[] = [
  "log", "stop", "switch_model", "inject_prompt", "stop_current_tts",
  "escalate_to_human", "inject_recovery_prompt", "slow_response_pace", "require_approval",
];
const SYMBOLS: Record<string, string> = {
  ">": "gt", ">=": "gte", "<": "lt", "<=": "lte", "==": "eq", "=": "eq", "!=": "neq", "<>": "neq",
};

/** Actions a remote policy may take only when its signature verified: the ones
 *  that change what the agent does. Without a secret they are recorded instead. */
const ENFORCING_ACTIONS: readonly string[] = [
  "stop", "require_approval", "escalate_to_human", "stop_current_tts",
  "switch_model", "inject_prompt", "inject_recovery_prompt",
];

export class Policy {
  readonly name:      string;
  readonly condition: PolicyCondition;
  readonly action:    PolicyAction;
  readonly agentId:   string;
  readonly priority:  number;
  readonly mode:      PolicyMode;
  /** Set false to switch a local policy off without removing it. */
  enabled: boolean;
  /** The server's id; null for a policy added in code. */
  readonly id: number | null;
  /** The action asked for, when it was reduced to `log` for want of a signature. */
  readonly downgradedFrom: string | null;
  private readonly _match: Expression | null;

  constructor(opts: PolicyOptions, remote: { id?: number | null; downgradedFrom?: string } = {}) {
    this.name           = opts.name;
    this.condition      = opts.condition;
    this.action         = opts.action;
    this.agentId        = opts.agentId ?? "*";
    this.priority       = opts.priority ?? 100;
    this.enabled        = opts.enabled ?? true;
    this.mode           = opts.mode ?? "enforcing";
    this.id             = remote.id ?? null;
    this.downgradedFrom = remote.downgradedFrom ?? null;
    this._match         = this._validate();
  }

  get isDryRun(): boolean { return this.mode === "dry_run"; }

  /** Identifies the policy when deduplicating triggers within a run. */
  get key(): string { return this.id !== null ? String(this.id) : this.name; }

  /** Refuse anything that could never fire, or would fire always: it would look
   *  like a working guardrail and prevent nothing. */
  private _validate(): Expression | null {
    const fail = (why: string): never => {
      throw new PolicyConfigError(`Policy "${this.name}": ${why}`);
    };
    if (this.mode !== "enforcing" && this.mode !== "dry_run") {
      fail(`invalid mode "${String(this.mode)}". Valid: enforcing, dry_run.`);
    }
    if (!isPlainMapping(this.action)) fail('action must be an object like { type: "stop" }.');
    const action = (this.action as Partial<PolicyAction>).type ?? "log";
    if (!ACTIONS.includes(action)) fail(`unknown action type "${action}". Valid: ${ACTIONS.join(", ")}.`);
    if (!isPlainMapping(this.condition)) fail("condition must be an object.");
    const { trigger, operator = "gt", match } = this.condition;
    if ((trigger as string) === "signal") {
      fail(
        'the "signal" trigger needs in-process detectors, which only the Python SDK has, so this ' +
        "policy can never fire here. Use a metric trigger such as tool_call_count, error_count or cost_usd.",
      );
    }
    if (!TRIGGERS.includes(trigger)) fail(`unknown trigger "${trigger}". Valid: ${TRIGGERS.join(", ")}.`);
    if (trigger !== "expression" && !OPERATORS.includes(operator)) {
      const hint = SYMBOLS[operator] ? ` Did you mean "${SYMBOLS[operator]}"?` : "";
      fail(`unknown operator "${operator}". Valid: ${OPERATORS.join(", ")}.${hint}`);
    }
    const expr = match == null ? null : parseMatchBlock(match, this.name);
    const prefixes = expr ? fieldPrefixes(expr) : new Set<string>();
    if (prefixes.has("agent") || prefixes.has("org")) {
      fail("agent.* and org.* are not available at runtime, so this policy can never fire.");
    }
    if (prefixes.has("args") && trigger !== "before_tool_call") {
      fail('args.* is only available with the "before_tool_call" trigger, so this policy can never fire.');
    }
    // A downgraded policy is inert on purpose, and labelled as such.
    if (this.downgradedFrom === null && (trigger === "before_tool_call") !== (action === "require_approval")) {
      fail('the "before_tool_call" trigger and the "require_approval" action only work together.');
    }
    return expr;
  }

  /** With a `trace`, every comparison is recorded. */
  evaluate(
    metrics: Metrics, ctx: EvaluationContext, trace?: ComparisonTrace[],
  ): { triggerMatched: boolean; fired: boolean } {
    const triggerMatched = this._triggerMatches(metrics);
    if (!triggerMatched && !trace) return { triggerMatched, fired: false };
    const matched = this._match === null || evaluateExpression(this._match, ctx, trace);
    return { triggerMatched, fired: triggerMatched && matched };
  }

  private _triggerMatches(metrics: Metrics): boolean {
    const { trigger, operator = "gt", value } = this.condition;
    if (trigger === "expression") return this._match !== null;
    const current = metrics[trigger];
    if (current == null) return false;
    if (operator === "eq" || operator === "contains") return pythonEquals(current, value);
    if (operator === "neq") return !pythonEquals(current, value);
    return ordered(operator, current, value);
  }
}

// ── Signatures ────────────────────────────────────────────────────────────────

/** A number as the server wrote it. `10.0` and `10` sign differently. */
class RawNumber {
  constructor(readonly source: string) {}
}

/** Parse a policy bundle twice over: as plain data, and keeping number spelling
 *  so the text the server signed can be rebuilt. */
export function parsePolicyBundle(text: string): { plain: unknown; raw: unknown } {
  type Reviver = (key: string, value: unknown, context: { source: string }) => unknown;
  const keep: Reviver = (_key, value, context) =>
    typeof value === "number" ? new RawNumber(context.source) : value;
  return {
    plain: JSON.parse(text),
    raw:   JSON.parse(text, keep as (key: string, value: unknown) => unknown),
  };
}

/** Python's `json.dumps(value, sort_keys=True)`. */
function pythonJson(v: unknown): string {
  if (v instanceof RawNumber) return v.source;
  if (typeof v === "string") {
    return JSON.stringify(v).replace(/[\u007f-\uffff]/g, c =>
      `\\u${c.charCodeAt(0).toString(16).padStart(4, "0")}`);
  }
  if (Array.isArray(v)) return `[${v.map(pythonJson).join(", ")}]`;
  if (isPlainMapping(v)) {
    const keys = Object.keys(v).sort((a, b) => Buffer.compare(Buffer.from(a), Buffer.from(b)));
    return `{${keys.map(k => `${pythonJson(k)}: ${pythonJson(v[k])}`).join(", ")}}`;
  }
  return JSON.stringify(v) ?? "null";
}

function pythonStr(v: unknown): string {
  if (v instanceof RawNumber) return v.source;
  if (typeof v === "boolean") return v ? "True" : "False";
  return v == null ? "None" : String(v);
}

/** The exact text the server signs. Must match `_policy_canonical` in Python. */
export function policyCanonical(p: Record<string, unknown>, version: number, mode: string): string {
  const fields = [
    pythonStr(p.id ?? ""), pythonStr(p.agent_id ?? ""), pythonStr(p.name ?? ""),
    pythonJson(p.condition ?? {}), pythonJson(p.action ?? {}),
    pythonStr(p.enabled ?? true), pythonStr(p.priority ?? 100),
  ];
  if (version >= 3) fields.push(mode);
  if (version >= 2) fields.unshift(`v${version}`);
  return fields.join("\0");
}

/** Null when the signature is good, else what is wrong with it. */
export function signatureProblem(raw: Record<string, unknown>, secret: string): string | null {
  if (typeof raw.signature !== "string" || !raw.signature) return "it is not signed";
  const version = Number(pythonStr(raw.sig_version ?? 1)) || 1;
  const mode = typeof raw.mode === "string" && raw.mode ? raw.mode : "enforcing";
  if (mode !== "enforcing" && version < 3) return "its signature does not cover its mode";
  const expected = createHmac("sha256", secret).update(policyCanonical(raw, version, mode)).digest();
  const actual = Buffer.from(raw.signature, "hex");
  return actual.length === expected.length && timingSafeEqual(actual, expected)
    ? null
    : "its signature does not match";
}

// ── Engine ────────────────────────────────────────────────────────────────────

export type PolicyObserver = (
  policy: Policy, triggerMatched: boolean, trace: ComparisonTrace[], fired: boolean,
) => void;

const FETCH_TTL_MS = 60_000;

/** Every policy a client holds, local and remote. Shared by all its runs. */
export class PolicyEngine {
  private _local: Policy[] = [];
  /** Remote policies by the agent they were fetched for: one agent's refresh must
   *  not drop another's. */
  private _remote = new Map<string, { policies: Policy[]; at: number }>();
  private _failures = new Map<string, { at: number; streak: number }>();
  private _inFlight = new Set<string>();
  private _warned = new Set<string>();
  private _all: Policy[] = [];

  get size(): number { return this._all.length; }
  get hasDryRun(): boolean { return this._all.some(p => p.isDryRun); }

  add(policy: Policy): void {
    this._local.push(policy);
    this._rebuild();
  }

  private _applicable(agentId: string): Policy[] {
    return this._all.filter(p => p.enabled && (p.agentId === "*" || p.agentId === agentId));
  }

  /**
   * What one check asks the run to do: every matching `log` policy, and the
   * highest-priority matching policy that acts and has not fired yet. The two do
   * not compete, or a log policy could mask a stop. A dry-run policy is in
   * neither; it only reaches the observer.
   */
  decide(
    agentId: string, metrics: Metrics, ctx: EvaluationContext,
    fired: ReadonlySet<string>, observer: PolicyObserver | null,
  ): { enforce: Policy | null; logs: Policy[] } {
    let enforce: Policy | null = null;
    const logs: Policy[] = [];
    for (const policy of this._applicable(agentId)) {
      if (policy.condition.trigger === "before_tool_call") continue; // the approval gate's
      const matched = observe(policy, metrics, ctx, observer);
      if (!matched || policy.isDryRun || fired.has(policy.key)) continue;
      if ((policy.action.type ?? "log") === "log") logs.push(policy);
      else enforce = enforce ?? policy;
    }
    return { enforce, logs };
  }

  /** The `require_approval` policy gating this call, or null. Not deduplicated:
   *  every call to a guarded tool needs its own approval. */
  findApproval(
    agentId: string, toolName: string, ctx: EvaluationContext, observer: PolicyObserver | null,
  ): Policy | null {
    let winner: Policy | null = null;
    for (const policy of this._applicable(agentId)) {
      if (policy.condition.trigger !== "before_tool_call" || policy.action.type !== "require_approval") continue;
      const matched = observe(policy, { before_tool_call: toolName }, ctx, observer);
      if (matched && !policy.isDryRun) winner = winner ?? policy;
    }
    return winner;
  }

  // ── Remote policies ─────────────────────────────────────────────────────────

  needsFetch(agentId: string): boolean {
    if (this._inFlight.has(agentId)) return false;
    const failure = this._failures.get(agentId);
    if (failure) return Date.now() - failure.at >= retryDelayMs(failure.streak);
    const bucket = this._remote.get(agentId);
    return !bucket || Date.now() - bucket.at > FETCH_TTL_MS;
  }

  /**
   * Fetch one agent's policies with `get`, which returns the response body.
   * Never rejects. A failure keeps the last bundle in force and retries after
   * 2, 4, 8, then 15 seconds.
   */
  async refresh(agentId: string, secret: string, get: () => Promise<string>): Promise<void> {
    if (!this.needsFetch(agentId)) return;
    this._inFlight.add(agentId);
    try {
      this.load(await get(), secret, agentId);
      this._failures.delete(agentId);
    } catch (err) {
      const streak = (this._failures.get(agentId)?.streak ?? 0) + 1;
      this._failures.set(agentId, { at: Date.now(), streak });
      if (streak === 1) {
        console.warn(
          `[dunetrace] could not fetch policies for agent "${agentId}" ` +
          `(${err instanceof Error ? err.message : String(err)}); retrying. ` +
          (this._remote.has(agentId)
            ? "The last ones fetched stay in force."
            : "No dashboard policies are in force for this agent."),
        );
      }
    } finally {
      this._inFlight.delete(agentId);
    }
  }

  /** Replace the policies fetched for one agent. */
  load(body: string, secret: string, agentId: string): void {
    const { plain, raw } = parsePolicyBundle(body);
    const list = (v: unknown): Record<string, unknown>[] => {
      const policies = isPlainMapping(v) ? v.policies : undefined;
      if (!Array.isArray(policies)) throw new Error("the policy response has no policies list");
      return policies as Record<string, unknown>[];
    };
    const raws = list(raw);
    const policies: Policy[] = [];
    list(plain).forEach((p, i) => {
      const policy = this._admit(p, raws[i], secret);
      if (policy) policies.push(policy);
    });
    this._remote.set(agentId, { policies, at: Date.now() });
    this._rebuild();
  }

  /** One policy off the wire, or null when it must not be installed. */
  private _admit(p: Record<string, unknown>, raw: Record<string, unknown>, secret: string): Policy | null {
    const label = `Policy "${String(p?.name)}" (id ${String(p?.id)})`;
    if (!isPlainMapping(p)) return null;
    if (secret) {
      const problem = signatureProblem(raw, secret);
      if (problem) {
        this._warnOnce(`${label} was not installed: ${problem}. Save it again so the server signs it.`);
        return null;
      }
    }
    let action = (isPlainMapping(p.action) ? p.action : {}) as unknown as PolicyAction;
    let downgradedFrom: string | undefined;
    // A dry-run policy changes nothing, so there is nothing to protect against.
    if (!secret && p.mode !== "dry_run" && ENFORCING_ACTIONS.includes(action.type)) {
      downgradedFrom = action.type;
      action = { type: "log" };
    }
    try {
      const policy = new Policy({
        name:      String(p.name ?? ""),
        condition: p.condition as PolicyCondition,
        action,
        agentId:   typeof p.agent_id === "string" ? p.agent_id : "*",
        priority:  Number(p.priority ?? 100),
        enabled:   p.enabled !== false,
        mode:      (p.mode || "enforcing") as PolicyMode,
      }, { id: typeof p.id === "number" ? p.id : null, downgradedFrom });
      if (downgradedFrom) {
        this._warnOnce(
          `${label} asks for "${downgradedFrom}", but no policy secret is configured, so its origin cannot be ` +
          "verified. It will only be recorded. Set DUNETRACE_POLICY_SECRET here and POLICY_SIGNING_SECRET on " +
          "the server to enforce dashboard policies.",
        );
      }
      return policy;
    } catch (err) {
      this._warnOnce(`${label} was not installed. ${(err as Error).message}`);
      return null;
    }
  }

  /** Refreshes repeat every minute; the message should not. */
  private _warnOnce(message: string): void {
    if (this._warned.has(message)) return;
    this._warned.add(message);
    console.warn(`[dunetrace] ${message}`);
  }

  /** Whether the dashboard's policies may differ from the ones in force. */
  bundleStatus(agentId: string): { stale: boolean; ageS: number | null } {
    const bucket = this._remote.get(agentId);
    if (!bucket) return { stale: true, ageS: null };
    const age = Date.now() - bucket.at;
    return { stale: age > FETCH_TTL_MS, ageS: Math.round(age) / 1000 };
  }

  /**
   * Each agent's fetch returns every wildcard policy, so the freshest bucket has
   * the server's current view of all of them. Older copies are dropped: merging
   * them kept a deleted policy in force until its bucket was next refreshed.
   */
  private _rebuild(): void {
    const seen = new Set<number>();
    const remote = [...this._remote.values()]
      .sort((a, b) => b.at - a.at)
      .flatMap(({ policies }, i) => policies.filter(p => i === 0 || p.agentId !== "*"))
      .filter(p => p.id === null || (!seen.has(p.id) && seen.add(p.id)));
    this._all = [...this._local, ...remote].sort((a, b) => a.priority - b.priority);
  }
}

function retryDelayMs(streak: number): number {
  return Math.min(15_000, 2_000 * 2 ** (streak - 1));
}

function observe(
  policy: Policy, metrics: Metrics, ctx: EvaluationContext, observer: PolicyObserver | null,
): boolean {
  if (!observer) return policy.evaluate(metrics, ctx).fired;
  const trace: ComparisonTrace[] = [];
  const { triggerMatched, fired } = policy.evaluate(metrics, ctx, trace);
  observer(policy, triggerMatched, trace, fired);
  return fired;
}

/** Up to 100 evaluation records a minute per policy, then one in ten. */
export class EvaluationRateLimiter {
  private _state = new Map<string, { start: number; seen: number }>();

  admit(key: string): { admit: boolean; sampled: boolean } {
    const now = Date.now();
    let s = this._state.get(key);
    if (!s || now - s.start >= 60_000) this._state.set(key, s = { start: now, seen: 0 });
    s.seen += 1;
    const sampled = s.seen > 100;
    return { admit: !sampled || (s.seen - 100) % 10 === 0, sampled };
  }
}
