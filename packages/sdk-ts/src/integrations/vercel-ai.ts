/**
 * Vercel AI SDK integration for Dunetrace.
 *
 * Wraps `generateText` / `streamText` (from the `ai` package) to emit
 * llm.called, llm.responded, tool.called, and tool.responded events
 * automatically when called inside a `dt.run()` context.
 *
 * Requires the `ai` package (peer dependency) when using this module.
 */

import type {
  generateText,
  streamText,
  StepResult,
  ToolSet,
  LanguageModel,
  LanguageModelUsage,
  TypedToolResult,
  TypedToolError,
} from "ai";
import { getCurrentRun, type Dunetrace } from "../client.js";
import { openEntryRun, runStorage } from "../context.js";
import { resultLength, safeEmit } from "../util.js";
import type { DunetraceRun } from "../run.js";
import type { RunOptions } from "../models.js";

/** Options accepted by `generateText` from the Vercel AI SDK. */
export type GenerateTextOptions = Parameters<typeof generateText>[0];

/** Options accepted by `streamText` from the Vercel AI SDK. */
export type StreamTextOptions = Parameters<typeof streamText>[0];

// ── Instrumentation ───────────────────────────────────────────────────────────

/**
 * Shared instrumentation for generateText/streamText options. No-op outside a
 * run. `generateText` and `streamText` accept the same step callbacks, so both
 * public wrappers delegate here.
 *
 * Per-step latency is measured from `onStepStart` (fired before the provider
 * call) to `onStepEnd` — not from instrumentation time, which for streaming can
 * be long before the stream is consumed. `stepStart` is seeded at call time as
 * a fallback in case `onStepStart` does not fire for the first step.
 *
 * Events are emitted from `onStepEnd`, which the AI SDK fires once per step
 * (including the final step). We deliberately do NOT also emit from `onFinish`
 * — doing so would double-count the last step. Any user-supplied `onStepStart`
 * / `onStepEnd` is chained after ours; `onFinish` is preserved untouched.
 */
function injectStepInstrumentation<OPTIONS extends GenerateTextOptions | StreamTextOptions>(
  opts: OPTIONS,
): OPTIONS {
  const run = getCurrentRun();
  if (!run) return opts;

  const model           = modelId(opts.model);
  const userOnStepStart = opts.onStepStart;
  const userOnStepEnd   = opts.onStepEnd;
  let   stepStart       = Date.now();

  run._throwIfStopped();
  return {
    ...opts,
    ...(opts.tools ? { tools: gateTools(run, opts.tools as ToolSet) } : {}),
    // The AI SDK swallows what a callback throws, so a stop fired by a step ends
    // the loop here. Without a stopWhen there is only ever one step.
    ...(opts.stopWhen
      ? { stopWhen: [opts.stopWhen, () => run._stopPending() !== null].flat() }
      : {}),
    onStepStart: async (event: unknown) => {
      stepStart = Date.now();
      if (userOnStepStart) await (userOnStepStart as (e: unknown) => unknown)(event);
    },
    onStepEnd: async (step: StepResult<ToolSet>) => {
      emitStepEvents(run, step, model, Date.now() - stepStart);
      if (userOnStepEnd) await (userOnStepEnd as (s: unknown) => unknown)(step);
    },
  } as OPTIONS;
}

/**
 * Check policies before each tool runs. A refused call becomes a tool error the
 * model sees, which is what the AI SDK does with anything `execute` throws. The
 * call itself is reported with its step, by emitStepEvents.
 */
function gateTools(run: DunetraceRun, tools: ToolSet): ToolSet {
  type Execute = (input: unknown, options: unknown) => unknown;
  return Object.fromEntries(Object.entries(tools).map(([name, tool]) => {
    const execute = (tool as { execute?: Execute }).execute;
    if (typeof execute !== "function") return [name, tool];
    const gated: Execute = (input, options) => {
      run._throwIfStopped(false);
      const approval = run._approvalFor(name, toolArgs(input));
      // Untouched unless a policy applies: a tool may return a stream.
      if (!approval) return execute.call(tool, input, options);
      return approval().then(async () => {
        run._throwIfStopped(false); // may have fired while the human decided
        const result = execute.call(tool, input, options);
        if (typeof (result as AsyncIterable<unknown> | null)?.[Symbol.asyncIterator] !== "function") return result;
        let last: unknown;
        for await (const part of result as AsyncIterable<unknown>) last = part;
        return last; // what the AI SDK takes as a streaming tool's result
      });
    };
    return [name, Object.assign(Object.create(Object.getPrototypeOf(tool)), tool, { execute: gated })];
  })) as ToolSet;
}

/** Inject Dunetrace callbacks into generateText options. No-op outside a run. */
export function instrumentGenerateTextOptions<OPTIONS extends GenerateTextOptions>(
  opts: OPTIONS,
): OPTIONS {
  return injectStepInstrumentation(opts);
}

/** Inject Dunetrace callbacks into streamText options. No-op outside a run. */
export function instrumentStreamTextOptions<OPTIONS extends StreamTextOptions>(
  opts: OPTIONS,
): OPTIONS {
  return injectStepInstrumentation(opts);
}

/**
 * Wrap a `generateText` import to auto-instrument every call.
 *
 * `generateText` is a run boundary with a natural end: the call. When no run
 * is active the client opens one around it (`opened_by: "ai.generateText"`)
 * and closes it when the promise settles, so a script or handler that never
 * calls `dt.run()` still gets exact runs. Inside an active run the call
 * attaches to it, as before.
 */
export function wrapGenerateText(generateTextFn: typeof generateText): typeof generateText {
  const wrapped = (async (opts: GenerateTextOptions) => {
    const handle = openEntryRun("ai.generateText");
    if (!handle) {
      const result = await generateTextFn(instrumentGenerateTextOptions(opts));
      getCurrentRun()?._throwIfStopped();
      return result;
    }
    return runStorage.run(handle.run, async () => {
      try {
        const result = await generateTextFn(instrumentGenerateTextOptions(opts));
        handle.run._throwIfStopped();
        handle.run.finalAnswer();
        handle.finish();
        return result;
      } catch (err) {
        handle.finish(err);
        throw err;
      }
    });
  }) as typeof generateText;
  return wrapped;
}

/**
 * Wrap a `streamText` import to auto-instrument every call.
 *
 * `streamText` is synchronous in the AI SDK (it returns a `StreamTextResult`
 * immediately, before the stream is consumed), so the wrapper is synchronous too
 * — wrapping it in an async function would change the return type to a Promise
 * and break drop-in usage like `wrapped(opts).textStream`.
 */
export function wrapStreamText(streamTextFn: typeof streamText): typeof streamText {
  return ((opts: StreamTextOptions) => {
    const handle = openEntryRun("ai.streamText");
    if (!handle) return streamTextFn(instrumentStreamTextOptions(opts));
    // The natural end of a stream is its `onFinish`, `onError` or `onAbort`.
    // Chain ours after the caller's so the run closes when the stream does. A
    // stream that never reaches any of them (never consumed, the process is
    // exiting) is tracked by the client and closed at shutdown / exit.
    type Hooks = {
      onFinish?: (e: unknown) => unknown;
      onError?: (e: unknown) => unknown;
      onAbort?: (e: unknown) => unknown;
    };
    const user = opts as unknown as Hooks;
    const chained = {
      ...opts,
      onFinish: async (event: unknown) => {
        try { if (user.onFinish) await user.onFinish(event); }
        finally { handle.run.finalAnswer(); handle.finish(handle.run._stopPending() ?? undefined); }
      },
      onError: async (event: unknown) => {
        try {
          if (user.onError) await user.onError(event);
          // Installing an onError replaces the AI SDK's default, which logs the
          // error. Keep that behaviour when the caller did not supply their own,
          // so a stream failure is not silenced by instrumentation.
          // eslint-disable-next-line no-console
          else console.error((event as { error?: unknown })?.error ?? event);
        } finally {
          handle.finish((event as { error?: unknown })?.error ?? event);
        }
      },
      onAbort: async (event: unknown) => {
        try { if (user.onAbort) await user.onAbort(event); }
        finally {
          handle.run._setExitReasonIfUnset("aborted");
          handle.finish();
        }
      },
    } as unknown as StreamTextOptions;
    try {
      return runStorage.run(handle.run, () => streamTextFn(instrumentStreamTextOptions(chained)));
    } catch (err) {
      // streamText throwing synchronously (bad options): no callback will fire.
      handle.finish(err);
      throw err;
    }
  }) as typeof streamText;
}

/** Open a Dunetrace run, call generateText with instrumentation, and close the run. */
export async function traceGenerateText(
  dt: Dunetrace,
  agentId: string,
  runOpts: RunOptions,
  generateTextFn: typeof generateText,
  textOpts: GenerateTextOptions,
): Promise<Awaited<ReturnType<typeof generateText>>> {
  const userInput = runOpts.userInput ?? deriveUserInput(textOpts);
  const model     = runOpts.model ?? modelId(textOpts.model);
  const tools     = runOpts.tools ?? toolNames(textOpts.tools);

  return dt.run(agentId, { ...runOpts, userInput, model, tools }, async (run) => {
    const result = await generateTextFn(instrumentGenerateTextOptions(textOpts));
    run.finalAnswer();
    return result;
  });
}

/**
 * Open a Dunetrace run, call streamText with instrumentation, and close the run.
 *
 * Because `onStepEnd` only fires while the stream is being consumed, this
 * helper drains the stream (`consumeStream()`) before emitting `run.completed`,
 * so the per-step `llm.*` / `tool.*` events are ordered inside the run boundary.
 * As a result the returned stream is already consumed — use this when you only
 * need the final result (`result.text`, `result.usage`). For incremental
 * streaming to a client, use `wrapStreamText` / `instrumentStreamTextOptions`
 * inside an explicit `dt.run()` and call `run.finalAnswer()` yourself.
 */
export async function traceStreamText(
  dt: Dunetrace,
  agentId: string,
  runOpts: RunOptions,
  streamTextFn: typeof streamText,
  textOpts: StreamTextOptions,
): Promise<Awaited<ReturnType<typeof streamText>>> {
  const userInput = runOpts.userInput ?? deriveUserInput(textOpts);
  const model     = runOpts.model ?? modelId(textOpts.model);
  const tools     = runOpts.tools ?? toolNames(textOpts.tools);

  return dt.run(agentId, { ...runOpts, userInput, model, tools }, async (run) => {
    const result = await streamTextFn(instrumentStreamTextOptions(textOpts));
    await result.consumeStream();
    run.finalAnswer();
    return result;
  });
}

// ── Event emission ────────────────────────────────────────────────────────────

function emitStepEvents(
  run: DunetraceRun,
  step: StepResult<ToolSet>,
  model: string,
  latencyMs: number,
): void {
  const usage = normalizeUsage(step.usage);
  // The step is over, so a stop cannot undo it. Report all of it; the loop ends next.
  const report = (emit: () => void): void => safeEmit(() => run._deferStop(emit), "AI SDK step");
  report(() => run.llmCalled(model, usage.promptTokens));
  report(() => run.llmResponded({
    promptTokens:     usage.promptTokens,
    completionTokens: usage.completionTokens,
    latencyMs,
    finishReason:     step.finishReason ?? "stop",
    outputText:       step.text ?? "",
  }));

  for (const tc of step.toolCalls) {
    report(() => run._recordToolCall(tc.toolName ?? "tool", toolArgs(tc.input), true));
  }
  for (const tr of step.toolResults) {
    report(() => emitToolResult(run, tr));
  }
  // Tool executions that threw surface as `tool-error` parts in the step content.
  for (const part of step.content) {
    if (part.type === "tool-error") report(() => emitToolError(run, part));
  }
}

function toolArgs(raw: unknown): Record<string, unknown> {
  return (typeof raw === "object" && raw !== null && !Array.isArray(raw))
    ? raw as Record<string, unknown>
    : { value: raw };
}

// AI SDK's StepResult exposes no per-tool timing, so latency is reported as 0.
function emitToolResult(run: DunetraceRun, tr: TypedToolResult<ToolSet>): void {
  run.toolResponded(
    tr.toolName ?? "tool",
    true,
    resultLength(tr.output),
    0,
  );
}

function emitToolError(run: DunetraceRun, te: TypedToolError<ToolSet>): void {
  run.toolResponded(
    te.toolName ?? "tool",
    false,
    0,
    0,
    String(te.error ?? "tool error"),
  );
}

// ── Helpers ───────────────────────────────────────────────────────────────────

export function modelId(model: LanguageModel | undefined): string {
  if (model == null) return "unknown";
  if (typeof model === "string") return model;
  if (typeof model === "object") {
    if ("modelId" in model && typeof model.modelId === "string") return model.modelId;
    if ("model" in model && typeof (model as { model: unknown }).model === "string") {
      return (model as { model: string }).model;
    }
  }
  return "unknown";
}

export function toolNames(tools: ToolSet | undefined): string[] {
  if (tools == null) return [];
  return Object.keys(tools);
}

/**
 * Best-effort run input fingerprint from generateText/streamText options.
 *
 * Prefers a string `prompt`. The AI SDK also allows `prompt` to be a message
 * array, and supports a separate `messages` array (the common chat pattern);
 * for either, the last message is used so multi-turn calls don't collapse to a
 * constant input. The text content of that message is used when available;
 * otherwise the message is JSON-stringified.
 */
function deriveUserInput(opts: { prompt?: unknown; messages?: unknown }): string {
  const { prompt, messages } = opts;
  if (typeof prompt === "string") return prompt;

  // `prompt` may itself be a ModelMessage[] (AI SDK accepts string | array).
  const list = Array.isArray(prompt) ? prompt : messages;
  if (Array.isArray(list) && list.length > 0) {
    const last = list[list.length - 1] as { content?: unknown };
    const content = last?.content;
    if (typeof content === "string") return content;
    if (content != null) {
      try { return JSON.stringify(content); } catch { /* fall through */ }
    }
    try { return JSON.stringify(last); } catch { return ""; }
  }
  if (prompt != null) {
    try { return JSON.stringify(prompt); } catch { return String(prompt); }
  }
  return "";
}

function normalizeUsage(usage: LanguageModelUsage): { promptTokens: number; completionTokens: number } {
  return {
    promptTokens:     usage.inputTokens ?? 0,
    completionTokens: usage.outputTokens ?? 0,
  };
}
