/** Policies on the real `ai` package, with a scripted model. The AI SDK swallows
 *  what a callback throws, so a mocked generateText would prove nothing here. */

import { generateText, isStepCount, streamText, tool } from "ai";
import { MockLanguageModelV4, simulateReadableStream } from "ai/test";
import { afterEach, describe, expect, it } from "vitest";
import { z } from "zod";

import { ApprovalDenied, Dunetrace, PolicyViolation, wrapGenerateText, wrapStreamText } from "../src/index.js";
import type { AgentEvent } from "../src/models.js";

let events: AgentEvent[] = [];
let dt: Dunetrace;
afterEach(async () => { await dt.shutdown(10); });

function setup(decision = "granted"): void {
  events = [];
  dt = new Dunetrace({ emitter: { ship: async () => {} } as never, endpoint: "", apiKey: "k" });
  dt._emit = (e) => { events.push(e); };
  dt._policyHost().approvals = {
    create: async () => ({ id: 1 }), get: async () => ({ status: decision }), timeout: async () => ({}),
  };
}

const gate = () => dt.addPolicy({
  name: "gate", condition: { trigger: "before_tool_call", operator: "eq", value: "wire", match: { "args.amount": { gt: 1 } } },
  action: { type: "require_approval" },
});
const stopAt = (n: number) => dt.addPolicy({
  name: "cap", condition: { trigger: "tool_call_count", operator: "gte", value: n }, action: { type: "stop" },
});

/** Calls `wire` on every step, up to `toolSteps`, then answers. */
function model(toolSteps: number) {
  const usage = {
    inputTokens: { total: 1, noCache: 1, cacheRead: 0, cacheWrite: 0 }, outputTokens: { total: 1, text: 1, reasoning: 0 },
  };
  let step = 0;
  const next = (): { content: any[]; finishReason: any } => ++step <= toolSteps
    ? { content: [{ type: "tool-call", toolCallId: `c${step}`, toolName: "wire", input: `{"amount": ${step}}` }],
        finishReason: { unified: "tool-calls", raw: "tool_calls" } }
    : { content: [{ type: "text", text: "done" }], finishReason: { unified: "stop", raw: "stop" } };
  return new MockLanguageModelV4({
    doGenerate: async () => ({ ...next(), usage, warnings: [] }) as never,
    doStream: async () => {
      const { content, finishReason } = next();
      const parts = content.flatMap(c => c.type === "text"
        ? [{ type: "text-start", id: "t" }, { type: "text-delta", id: "t", delta: c.text }, { type: "text-end", id: "t" }]
        : [c]);
      return { stream: simulateReadableStream({ chunks: [...parts, { type: "finish", finishReason, usage }] }) } as never;
    },
  });
}

function wireTool(ran: number[]) {
  return tool({
    inputSchema: z.object({ amount: z.number() }),
    execute: async ({ amount }) => { ran.push(amount); return `wired ${amount}`; },
  });
}

const count = (type: string): number => events.filter(e => e.event_type === type).length;
const generate = wrapGenerateText(generateText);

describe("generateText", () => {
  it("is unchanged without policies", async () => {
    setup();
    const ran: number[] = [];
    const { text } = await generate({ model: model(2), prompt: "q", tools: { wire: wireTool(ran) }, stopWhen: isStepCount(9) });
    expect([text, ran]).toEqual(["done", [1, 2]]);
    expect([count("tool.called"), count("tool.responded"), count("run.completed")]).toEqual([2, 2, 1]);
  });

  it("does not run a tool whose approval is denied, and lets the model carry on", async () => {
    setup("denied");
    gate();
    const ran: number[] = [];
    const { text, steps } = await generate({
      model: model(2), prompt: "q", tools: { wire: wireTool(ran) }, stopWhen: isStepCount(9),
    });
    expect([text, ran]).toEqual(["done", [1]]);
    const refused = steps[1].content.find(p => p.type === "tool-error") as { error: unknown };
    expect(refused.error).toBeInstanceOf(ApprovalDenied);
    expect([count("approval.denied"), count("run.completed")]).toEqual([1, 1]);
  });

  it("runs it when granted", async () => {
    setup();
    gate();
    const ran: number[] = [];
    await generate({ model: model(2), prompt: "q", tools: { wire: wireTool(ran) }, stopWhen: isStepCount(9) });
    expect(ran).toEqual([1, 2]);
  });

  it.each([["on its own", false], ["inside dt.run()", true]])("ends on a stop, %s", async (_where, nested) => {
    setup();
    stopAt(2);
    const ran: number[] = [];
    const call = () => generate({ model: model(8), prompt: "q", tools: { wire: wireTool(ran) }, stopWhen: isStepCount(9) });
    await expect(nested ? dt.run("a", {}, call) : call()).rejects.toBeInstanceOf(PolicyViolation);
    expect(ran).toEqual([1, 2]);
    expect([count("run.errored"), count("run.completed"), count("policy.triggered")]).toEqual([1, 0, 1]);
  });
});

describe("streamText", () => {
  it("ends the stream on a stop", async () => {
    setup();
    stopAt(2);
    const ran: number[] = [];
    const result = wrapStreamText(streamText)({
      model: model(8), prompt: "q", tools: { wire: wireTool(ran) }, stopWhen: isStepCount(9),
    });
    await result.consumeStream();
    expect(ran).toEqual([1, 2]);
    expect(events.at(-1)).toMatchObject({ event_type: "run.errored", payload: { policy_name: "cap" } });
  });

  it.each([["no policy", false], ["a granted approval", true]])("keeps a streaming tool's result with %s", async (_w, gated) => {
    setup();
    if (gated) gate();
    async function* parts() { yield "a"; yield "ab"; }
    const wire = tool({ inputSchema: z.object({ amount: z.number() }), execute: () => parts() });
    const result = wrapStreamText(streamText)({ model: model(2), prompt: "q", tools: { wire }, stopWhen: isStepCount(9) });
    const steps = await result.steps;
    expect(steps[1].toolResults[0].output).toBe("ab");
  });
});
