/** Policies and approvals, driven through the client the way an agent uses it. */

import { createHmac } from "node:crypto";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import {
  ApprovalDenied, Dunetrace, PolicyViolation, autoInstrument, wrapOpenAIClient,
  type ClientOptions, type PolicyOptions,
} from "../src/index.js";
import { _resetAutoInstrumentState } from "../src/auto.js";
import { parsePolicyBundle, policyCanonical } from "../src/policies.js";
import { DunetraceOtelReceiver } from "../src/integrations/otel-receiver.js";
import type { AgentEvent } from "../src/models.js";

const INGEST = "http://ingest.test";
const API = "http://api.test";

let events: AgentEvent[];
let requests: { method: string; path: string; body: any; auth: string | null }[];
/** Answers by "METHOD /path"; a function may vary by call. */
let answers: Record<string, unknown | ((n: number) => unknown)>;
let warnings: string[];
const clients: Dunetrace[] = [];
const realFetch = globalThis.fetch;

beforeEach(() => {
  events = [];
  requests = [];
  answers = {
    "GET /v1/policies": { policies: [] },
    "POST /v1/approvals": { id: 1, status: "pending" },
    "GET /v1/approvals/1": { id: 1, status: "granted" },
  };
  warnings = [];
  vi.spyOn(console, "warn").mockImplementation((m: string) => { warnings.push(m); });
  globalThis.fetch = (async (input: string, init: RequestInit = {}) => {
    const url = new URL(input);
    const key = `${init.method ?? "GET"} ${url.pathname}`;
    const n = requests.filter(r => `${r.method} ${r.path}` === key).length;
    requests.push({
      method: init.method ?? "GET", path: url.pathname,
      body: init.body ? JSON.parse(String(init.body)) : null,
      auth: new Headers(init.headers).get("authorization"),
    });
    const answer = typeof answers[key] === "function" ? (answers[key] as (n: number) => unknown)(n) : answers[key];
    if (answer === undefined) return new Response("no", { status: 500 });
    if (typeof answer === "number") return new Response("no", { status: answer });
    return new Response(typeof answer === "string" ? answer : JSON.stringify(answer));
  }) as unknown as typeof fetch;
});

afterEach(async () => {
  await Promise.all(clients.splice(0).map(c => c.shutdown(10)));
  globalThis.fetch = realFetch;
  _resetAutoInstrumentState();
  vi.useRealTimers();
  vi.restoreAllMocks();
});

function client(opts: ClientOptions = {}): Dunetrace {
  const dt = new Dunetrace({
    endpoint: INGEST, apiUrl: API, apiKey: "k", emitter: { ship: async () => {} } as never, ...opts,
  });
  const emit = dt._emit.bind(dt);
  dt._emit = (e) => { events.push(e); emit(e); };
  clients.push(dt);
  return dt;
}

const STOP_AT_2: PolicyOptions = {
  name: "cap", condition: { trigger: "tool_call_count", operator: "gte", value: 2 }, action: { type: "stop" },
};
const GATE: PolicyOptions = {
  name: "gate", condition: { trigger: "before_tool_call", operator: "eq", value: "wire" },
  action: { type: "require_approval", params: { timeout_s: 0.01 } },
};
const types = (): string[] => events.map(e => e.event_type);
const only = (type: string): AgentEvent[] => events.filter(e => e.event_type === type);
const caught = async (p: Promise<unknown>): Promise<any> => p.then(() => null, e => e);

describe("stop", () => {
  it("stops the tool it fires on, and marks the run", async () => {
    const dt = client();
    dt.addPolicy(STOP_AT_2);
    const ran: number[] = [];
    const work = dt.tool(async (n: number) => { ran.push(n); }, "work");
    const err = await caught(dt.run("a", {}, async () => { for (let i = 1; i < 9; i++) await work(i); }));
    expect(err).toBeInstanceOf(PolicyViolation);
    expect(err.policyName).toBe("cap");
    expect(ran).toEqual([1]);
    expect(only("policy.triggered")[0].payload).toMatchObject({
      policy_name: "cap", action_type: "stop", trigger: "tool_call_count", value: 2,
    });
    expect(only("run.errored")[0].payload).toMatchObject({
      error_type: "PolicyViolation", exit_reason: "policy_violation", policy_name: "cap",
    });
    expect(types()).not.toContain("run.completed");
  });

  it("also stops synchronous tools, and counts a rejected promise as an error", async () => {
    const dt = client();
    dt.addPolicy({ name: "errs", condition: { trigger: "error_count", operator: "gte", value: 1 }, action: { type: "stop" } });
    // Not an AsyncFunction, so its failure is only known once the promise settles.
    const flaky = dt.tool(() => Promise.reject(new Error("down")), "flaky");
    const next = dt.tool(() => "ran", "next");
    const err = await caught(dt.run("a", {}, async () => {
      await flaky().catch(() => {});
      return next();
    }));
    expect(err).toBeInstanceOf(PolicyViolation);
    expect(only("tool.responded").map(e => e.payload["success"])).toEqual([false]);
  });

  const openai = () => {
    const create = vi.fn(async () => ({
      choices: [{ message: { content: "hi" }, finish_reason: "stop" }],
      usage: { prompt_tokens: 1_000_000, completion_tokens: 0 },
    }));
    return { create, sdk: wrapOpenAIClient({ chat: { completions: { create } } }) };
  };
  const COST: PolicyOptions = {
    name: "budget", condition: { trigger: "cost_usd", operator: "gte", value: 2.5 }, action: { type: "stop" },
  };

  it("fired by an LLM response, blocks the next call", async () => {
    const dt = client();
    dt.addPolicy(COST);
    const { create, sdk } = openai();
    const err = await caught(dt.run("a", {}, async () => {
      for (let i = 0; i < 5; i++) await (sdk.chat.completions.create as any)({ model: "gpt-4o" });
    }));
    expect(err).toBeInstanceOf(PolicyViolation);
    expect(create).toHaveBeenCalledTimes(1);
  });

  it("counts a streamed call's input tokens towards the budget", async () => {
    const dt = client();
    dt.addPolicy(COST);
    const create = vi.fn(async () => (async function* () {
      yield { choices: [{ delta: { content: "hi" }, finish_reason: "stop" }] };
      yield { choices: [], usage: { prompt_tokens: 1_000_000, completion_tokens: 1 } };
    })());
    const sdk = wrapOpenAIClient({ chat: { completions: { create } } });
    const err = await caught(dt.run("a", {}, async () => {
      for await (const _ of await (sdk.chat.completions.create as any)({ model: "gpt-4o", stream: true })) { /* drain */ }
    }));
    expect(err).toBeInstanceOf(PolicyViolation);
  });

  it("fired by the last LLM response, still fails the run", async () => {
    const dt = client();
    dt.addPolicy(COST);
    const { sdk } = openai();
    const err = await caught(dt.run("a", {}, () => (sdk.chat.completions.create as any)({ model: "gpt-4o" })));
    expect(err).toBeInstanceOf(PolicyViolation);
    expect(types().at(-1)).toBe("run.errored");
  });

  it("is not hidden by an error raised after it, and can be handled", async () => {
    const dt = client();
    dt.addPolicy(COST);
    const { sdk } = openai();
    const create = sdk.chat.completions.create as any;
    const err = await caught(dt.run("a", {}, async () => { await create({ model: "gpt-4o" }); throw new Error("parse"); }));
    expect(err).toBeInstanceOf(PolicyViolation);
    expect(err.cause.message).toBe("parse");
    const answer = await dt.run("a", {}, async () => {
      await create({ model: "gpt-4o" });
      return create({ model: "gpt-4o" }).catch((e: unknown) => e instanceof PolicyViolation && "fallback");
    });
    expect(answer).toBe("fallback");
  });

  it("stops an outgoing request, but never Dunetrace's own", async () => {
    const dt = client();
    dt.addPolicy(STOP_AT_2);
    autoInstrument({ http: true, openai: false, anthropic: false, mistral: false } as never);
    answers["GET /x"] = {};
    const err = await caught(dt.run("a", {}, async () => { for (let i = 0; i < 5; i++) await fetch("http://site.test/x"); }));
    expect(err).toBeInstanceOf(PolicyViolation);
    expect(requests.filter(r => r.path === "/x")).toHaveLength(1);
    expect(only("tool.called").map(e => e.payload["tool_name"])).toEqual(["site.test", "site.test"]);
  });
});

describe("other actions", () => {
  it("set what the agent reads, once each, and log every time", async () => {
    const dt = client();
    const when = { trigger: "tool_call_count", operator: "gte", value: 1 } as const;
    dt.addPolicy({ name: "log", condition: when, action: { type: "log" }, priority: 1 });
    dt.addPolicy({ name: "m", condition: when, action: { type: "switch_model", params: { model: "small" } } });
    dt.addPolicy({ name: "p", condition: when, action: { type: "inject_prompt", params: { prompt: "focus" } } });
    dt.addPolicy({ name: "h", condition: when, action: { type: "escalate_to_human", params: { reason: "lost" } } });
    await dt.run("a", {}, async (run) => {
      run.toolCalled("t");
      expect([run.modelOverride, run.escalateToHuman]).toEqual(["small", false]);
      run.toolResponded("t", true);
      run.toolCalled("t");
      expect(run.popPromptAddition()).toBe("focus");
      expect([run.escalateToHuman, run.escalationReason]).toEqual([true, "lost"]);
      expect(run.popPromptAddition()).toBeNull();
    });
    expect(only("policy.triggered").map(e => e.payload["policy_name"])).toEqual(["log", "m", "log", "p", "log", "h"]);
    expect(warnings).toEqual([]);
  });

  it("warns when an injected prompt was never read", async () => {
    const dt = client();
    dt.addPolicy({
      name: "p", condition: { trigger: "step_count", value: 0 },
      action: { type: "inject_prompt", params: { prompt: "x" } },
    });
    await dt.run("a", {}, async run => run.toolCalled("t"));
    expect(warnings.join()).toMatch(/popPromptAddition/);
  });

  it("apply only to the agent they name, and never to runs the SDK guessed or replayed", async () => {
    const dt = client({ defaultAgentId: "guessed" });
    dt.addPolicy({ ...STOP_AT_2, agentId: "b", condition: { trigger: "step_count", value: 0 } });
    await dt.run("a", {}, async run => run.toolCalled("t"));
    dt.addPolicy({ ...STOP_AT_2, condition: { trigger: "step_count", value: 0 } });
    dt._openImplicitRun("x")!.toolCalled("t");
    const span = {
      name: "tool", kind: 0, status: { code: 0 }, startTime: [1, 0], endTime: [2, 0], duration: [1, 0],
      attributes: { "gen_ai.operation.name": "execute_tool", "gen_ai.tool.name": "t" },
      spanContext: () => ({ traceId: "t1", spanId: "s1" }), events: [], links: [],
    };
    await new Promise<void>(done => new DunetraceOtelReceiver(dt, "otel").export([span] as never, () => done()));
    expect(only("run.errored")).toEqual([]);
    expect(only("run.completed").map(e => e.agent_id)).toEqual(["a", "guessed", "otel"]);
  });
});

describe("require_approval", () => {
  const wire = (dt: Dunetrace, ran: unknown[]) =>
    dt.tool(async ({ amount }: { amount: number; api_key?: string }) => { ran.push(amount); return "ok"; }, "wire");

  it("runs the tool once a human grants it", async () => {
    const dt = client();
    dt.addPolicy(GATE);
    const ran: unknown[] = [];
    await dt.run("a", {}, () => wire(dt, ran)({ amount: 5, api_key: "sk-secret" }));
    expect(ran).toEqual([5]);
    const [post] = requests.filter(r => r.method === "POST");
    expect(post.auth).toBe("Bearer k");
    expect(post.body).toMatchObject({ agent_id: "a", tool_name: "wire", timeout_seconds: 0.01 });
    expect(post.body.tool_args).toContain('"amount"');
    expect(post.body.tool_args).not.toContain("sk-secret");
    expect(types()).toEqual([
      "run.started", "tool.called", "approval.requested", "approval.granted", "tool.responded", "run.completed",
    ]);
  });

  it("blocks the tool on a denial, and passes on the note", async () => {
    const dt = client();
    dt.addPolicy(GATE);
    answers["GET /v1/approvals/1"] = { id: 1, status: "denied", note: " wrong account ", decided_by: "sam" };
    const ran: unknown[] = [];
    const err = await caught(dt.run("a", {}, () => wire(dt, ran)({ amount: 5 })));
    expect(err).toBeInstanceOf(ApprovalDenied);
    expect(err).toMatchObject({ status: "denied", note: "wrong account", decidedBy: "sam", toolName: "wire", approvalId: 1 });
    expect(ran).toEqual([]);
    expect(only("approval.denied")[0].payload).toMatchObject({ note: "wrong account", decided_by: "sam" });
  });

  it.each([
    ["nobody answers", {}, "timeout"],
    ["the server is unreachable", { "POST /v1/approvals": 503 }, "error"],
    ["the reads fail", { "GET /v1/approvals/1": 500, "POST /v1/approvals/1/timeout": 500 }, "timeout"],
    ["the answer is not understood", { "GET /v1/approvals/1": { status: "maybe" } }, "maybe"],
  ])("blocks the tool when %s", async (_why, change, status) => {
    vi.useFakeTimers({ toFake: ["setTimeout", "Date"] });
    const dt = client();
    dt.addPolicy(GATE);
    Object.assign(answers, { "GET /v1/approvals/1": { status: "pending" }, "POST /v1/approvals/1/timeout": {} }, change);
    const ran: unknown[] = [];
    const pending = caught(dt.run("a", {}, () => wire(dt, ran)({ amount: 5 })));
    await vi.advanceTimersByTimeAsync(10_000);
    expect(await pending).toMatchObject({ name: "ApprovalDenied", status });
    expect(ran).toEqual([]);
  });

  it("honours a decision that lands as the wait ends", async () => {
    vi.useFakeTimers({ toFake: ["setTimeout", "Date"] });
    const dt = client();
    dt.addPolicy(GATE);
    answers["GET /v1/approvals/1"] = (n: number) => ({ status: n < 2 ? "pending" : "granted" });
    answers["POST /v1/approvals/1/timeout"] = 409;
    const ran: unknown[] = [];
    const pending = dt.run("a", {}, () => wire(dt, ran)({ amount: 5 }));
    await vi.advanceTimersByTimeAsync(10_000);
    await pending;
    expect(ran).toEqual([5]);
  });

  it("gates on argument values, however the tool takes them", async () => {
    const dt = client();
    dt.addPolicy({ ...GATE, condition: { ...GATE.condition, match: { "args.amount": { gt: 100 } } } });
    answers["GET /v1/approvals/1"] = { status: "denied" };
    const ran: unknown[] = [];
    const named = dt.tool(async (amount: unknown) => { ran.push(amount); }, "wire");
    const options = dt.tool(async (opts: any) => { ran.push(opts.amount); }, "wire");
    const small = [() => wire(dt, ran)({ amount: 1 }), () => named(2), () => options({ amount: 3 })];
    const large = [() => wire(dt, ran)({ amount: 101 }), () => named(102), () => options({ amount: 103 })];
    for (const call of small) await dt.run("a", {}, async () => { await call(); });
    for (const call of large) expect(await caught(dt.run("a", {}, async () => { await call(); }))).toBeInstanceOf(ApprovalDenied);
    expect(ran).toEqual([1, 2, 3]);
  });

  it("refuses a call that cannot wait, and toolCalledAsync() waits", async () => {
    const dt = client();
    dt.addPolicy(GATE);
    const ran: unknown[] = [];
    const sync = dt.tool(() => { ran.push("sync"); }, "wire");
    for (const call of [() => sync(), (run: any) => run.toolCalled("wire", {})]) {
      const err = await caught(dt.run("a", {}, async run => call(run)));
      expect(err).toMatchObject({ name: "ApprovalDenied", status: "error" });
      expect(err.message).toMatch(/async function/);
    }
    expect(ran).toEqual([]);
    await dt.run("a", {}, run => run.toolCalledAsync("wire", {}));
    expect(only("approval.granted")).toHaveLength(1);
  });
});

describe("dry run", () => {
  it("records what would have happened, and changes nothing", async () => {
    const dt = client();
    dt.addPolicy({ ...STOP_AT_2, mode: "dry_run" });
    dt.addPolicy({ ...GATE, mode: "dry_run", condition: { ...GATE.condition, match: { "args.n": { gte: 0 } } } });
    const ran: unknown[] = [];
    const tool = dt.tool(async (n: unknown) => { ran.push(n); }, "wire");
    await dt.run("a", {}, async () => { for (let i = 0; i < 4; i++) await tool(i); });
    expect(ran).toEqual([0, 1, 2, 3]);
    expect(requests.filter(r => r.path.startsWith("/v1/approvals"))).toEqual([]);
    const verdicts = only("policy.evaluated").map(e => e.payload);
    // The stop would have fired once and ended the run; the gate, on every call.
    expect(verdicts.map(v => v["policy_name"])).toEqual(["gate", "cap", "gate", "gate", "gate"]);
    expect(verdicts[1]).toMatchObject({
      fired: true, mode: "dry_run", would_action_type: "stop", matched_branch: "tool_call_count", step_index: 2,
      reason: "fired: all conditions matched",
    });
    expect(verdicts[0]).toMatchObject({ matched_branch: "before_tool_call + args.n", would_action_params: { timeout_s: 0.01 } });
  });

  it("reports every evaluation when asked to", async () => {
    const dt = client({ policyEvaluationReporting: true });
    dt.addPolicy(STOP_AT_2);
    await dt.run("a", {}, async run => run.toolCalled("t"));
    expect(only("policy.evaluated")[0].payload).toMatchObject({
      fired: false, trigger_matched: false, reason: "did not fire: trigger 'tool_call_count' did not match",
    });
  });
});

describe("dashboard policies", () => {
  const remote = { id: 9, agent_id: "*", name: "cap", enabled: true, priority: 5, condition: STOP_AT_2.condition, action: { type: "stop" } };
  const sign = (p: Record<string, unknown>, secret: string) => ({
    ...p, sig_version: 1,
    signature: createHmac("sha256", secret)
      .update(policyCanonical(parsePolicyBundle(JSON.stringify(p)).raw as never, 1, "enforcing")).digest("hex"),
  });
  const burst = (dt: Dunetrace, agent = "a") => caught(dt.run(agent, {}, async run => {
    await vi.waitFor(() => expect(requests.some(r => r.path === "/v1/policies")).toBe(true));
    await new Promise(r => setTimeout(r, 5));
    for (let i = 0; i < 3; i++) run.toolCalled("t");
  }));

  it("are enforced when signed", async () => {
    answers["GET /v1/policies"] = { policies: [sign(remote, "s")] };
    expect(await burst(client({ policySecret: "s" }))).toBeInstanceOf(PolicyViolation);
    expect(requests[0].auth).toBe("Bearer k");
  });

  it("are ignored when the signature is wrong or missing", async () => {
    answers["GET /v1/policies"] = { policies: [sign(remote, "other"), { ...remote, id: 10 }] };
    expect(await burst(client({ policySecret: "s" }))).toBeNull();
    expect(warnings).toHaveLength(2);
    expect(only("policy.triggered")).toEqual([]);
  });

  it("are only recorded when there is no secret to check them with", async () => {
    answers["GET /v1/policies"] = { policies: [remote] };
    expect(await burst(client())).toBeNull();
    expect(only("policy.triggered").map(e => e.payload["action_type"])).toEqual(["log", "log"]);
    expect(warnings.join()).toMatch(/DUNETRACE_POLICY_SECRET/);
  });

  it("that cannot work here are reported once and do not affect the others", async () => {
    const signal = { ...remote, id: 11, condition: { trigger: "signal", operator: "contains", value: "TOOL_LOOP" } };
    answers["GET /v1/policies"] = { policies: [signal, { ...remote, action: { type: "log" } }] };
    const dt = client();
    await burst(dt);
    expect(only("policy.triggered")).toHaveLength(2);
    expect(warnings).toEqual([expect.stringMatching(/only the Python SDK/)]);
  });

  it("are fetched once a minute, and survive a failed refresh", async () => {
    let now = 1_000_000;
    vi.spyOn(Date, "now").mockImplementation(() => now);
    const fetches = () => requests.filter(r => r.path === "/v1/policies").length;
    const dt = client({ policySecret: "s" });
    answers["GET /v1/policies"] = { policies: [sign(remote, "s")] };
    expect(await burst(dt)).toBeInstanceOf(PolicyViolation);
    await burst(dt);
    expect(fetches()).toBe(1);
    answers["GET /v1/policies"] = 503;
    now += 61_000;
    expect(await burst(dt)).toBeInstanceOf(PolicyViolation);
    expect(fetches()).toBe(2);
    expect(warnings.join()).toMatch(/stay in force/);
    await burst(dt);
    expect(fetches()).toBe(2); // backing off
    answers["GET /v1/policies"] = { policies: [] };
    now += 2_001;
    expect(await burst(dt)).toBeNull();
  });

  it("deleted on the server stop applying, whichever agent hears first", async () => {
    let now = 1_000_000;
    vi.spyOn(Date, "now").mockImplementation(() => now);
    const dt = client({ policySecret: "s" });
    answers["GET /v1/policies"] = { policies: [sign(remote, "s")] };
    await burst(dt, "a");
    now += 1_000;
    answers["GET /v1/policies"] = { policies: [] };
    await burst(dt, "b");
    await new Promise(r => setTimeout(r, 5));
    expect(await burst(dt, "a")).toBeNull();
  });
});
