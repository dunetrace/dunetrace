import { randomUUID } from "node:crypto";
import type {
  AgentEvent,
  EventType,
  LlmRespondedOptions,
  MemorySource,
  RecordingOptions,
  TranscriptionOptions,
  TtsOptions,
  TurnTakingAction,
  VadType,
} from "./models.js";
import { MEMORY_SOURCES, TURN_TAKING_ACTIONS, VAD_TYPES } from "./models.js";
import {
  putCapped,
  readRedactionSettings,
  safeJsonStringify,
  serializeArgs,
  type RedactionSettings,
} from "./redaction.js";
import type { ApprovalApi, ApprovalRow } from "./approvals.js";
import {
  ApprovalDenied,
  PolicyViolation,
  type EvaluationRateLimiter,
  type Policy,
  type PolicyEngine,
  type PolicyObserver,
} from "./policies.js";
import type { ComparisonTrace, EvaluationContext } from "./policy-expressions.js";
import { estimateCost } from "./pricing.js";

/** What a run needs from its client to enforce policies. */
export interface PolicyHost {
  engine:      PolicyEngine;
  approvals:   ApprovalApi;
  /** Ship every evaluation, not just dry-run firings. */
  reporting:   boolean;
  rateLimiter: EvaluationRateLimiter;
}

export interface EventEmitter {
  _emit(event: AgentEvent): void;
  /** Absent on a duck-typed emitter: the run then only records. */
  _policyHost?(): PolicyHost;
  /** Content caps + secret redaction for everything this run ships. Optional:
   *  a duck-typed emitter that does not implement it gets the documented
   *  defaults (see redaction.ts). */
  _redactionSettings?(): RedactionSettings;
}

/** True when DUNETRACE_OMIT_LLM_OUTPUT_TEXT opts out of transmitting raw LLM
 *  output text (bandwidth-sensitive deployments). Read per-call so it can be
 *  toggled at runtime / in tests. `output_length` is always sent, so size-based
 *  detectors work either way. Mirrors the Python SDK. */
function omitLlmOutputText(): boolean {
  const v = (process.env.DUNETRACE_OMIT_LLM_OUTPUT_TEXT ?? "").toLowerCase();
  return v === "1" || v === "true" || v === "yes";
}

export class DunetraceRun {
  readonly runId: string;
  /** True for a run the client opened on its own because a patched LLM call
   *  had no run to attach to (see client.ts). Its boundary is a guess, and
   *  the detector holds its signals in shadow. */
  implicit = false;
  /** Set once the terminal event has been emitted. A closed run still sitting
   *  in the async context reads as "no run" to resolveRun(). */
  closed = false;
  /** The call that opened the run when the SDK, not the caller, opened it. */
  openedBy: string | null = null;
  /** LLM requests started on this run and not yet resolved. A non-streaming
   *  call emits nothing until it resolves, so without this an implicit run
   *  idled out under a slow call before its first event. @internal */
  _inflight = 0;

  /** Count `pending` as in flight until it settles. @internal */
  _trackCall(pending: unknown): void {
    this._inflight += 1;
    let done = false;
    const settle = (): void => {
      if (done) return;
      done = true;
      this._inflight -= 1;
    };
    Promise.resolve(pending).then(settle, settle);
  }

  /** True while a request is unresolved or a stream is still being read. @internal */
  _busy(): boolean {
    if (this._inflight > 0) return true;
    let called = 0;
    let responded = 0;
    for (const e of this.getEvents()) {
      if (e.event_type === "llm.called") called += 1;
      else if (e.event_type === "llm.responded") responded += 1;
    }
    return called > responded;
  }
  /** OTel correlation ids, deterministic from runId, so a customer can jump
   *  from an OTel backend to the Dunetrace run and back. Set by the client
   *  only when OTel export is active; null otherwise.
   *
   *  `otelTraceId` is the trace every span of this run lands in, and is the
   *  id to look a run up by. `otelParentSpanId` is the id of the synthetic,
   *  never-exported parent the `dunetrace.run` span is started under; the run
   *  span's own id is assigned by the OpenTelemetry SDK and is not known
   *  here. In a backend, the run span is the one whose parent is this id. */
  otelTraceId:      string | null = null;
  otelParentSpanId: string | null = null;

  // ── Set by policies, read by the agent's own loop ──────────────────────────
  // Dunetrace cannot act on these itself. An agent that ignores one is not affected by it.

  /** From `switch_model`: use this model for the next call. */
  modelOverride: string | null = null;
  /** From `inject_prompt`: add these to the next call. See popPromptAddition(). */
  readonly promptAdditions: string[] = [];
  /** From `stop_current_tts`: cut the audio now playing. */
  stopTts = false;
  /** From `escalate_to_human`: hand the conversation over. */
  escalateToHuman = false;
  escalationReason: string | null = null;
  /** From `inject_recovery_prompt`: say this next. */
  recoveryPrompt: string | null = null;
  /** From `slow_response_pace`. */
  responsePace: string | null = null;

  /** Records foreign activity after the fact, so no policy may act on it. @internal */
  _recordOnly = false;
  private _host: PolicyHost | null;
  private _fired = new Set<string>();
  private _calls: { model: string; promptTokens: number }[] = [];
  private _toolCalls = 0;
  private _errors = 0;
  private _costUsd = 0;
  private _finishReason: string | null = null;
  private _llmLatencyMs: number | null = null;
  private _startedAt = Date.now();
  /** A stop raised where the agent could not see it. See _deferStop(). */
  private _pendingStop: PolicyViolation | null = null;

  private _agentId:    string;
  private _version:    string;
  private _client:     EventEmitter;
  private _step        = 0;
  private _exitReason: string | null = null;
  private _events:     AgentEvent[]  = [];
  /** Next llm.called correlation id — the call's index within this run. */
  private _callSeq     = 0;
  private _redaction:  RedactionSettings;

  constructor(agentId: string, version: string, client: EventEmitter, runId?: string) {
    this.runId    = runId ?? randomUUID();
    this._agentId = agentId;
    this._version = version;
    this._client  = client;
    // Resolved once per run (with type guards, so a duck-typed emitter reads as
    // unconfigured) and read by every emit hook below.
    this._redaction = readRedactionSettings(client);
    this._host = client._policyHost?.() ?? null;
  }

  // ── LLM hooks ──────────────────────────────────────────────────────────────

  /**
   * Record the start of an LLM call. Returns the call's `call_id` — pass it to
   * `llmResponded({ callId })` when the response cannot be emitted adjacently
   * (a stream the caller drains later). See LlmRespondedOptions.callId.
   */
  llmCalled(model: string, promptTokens = 0): number {
    // Index of this call within the run, which is exactly the correlation id
    // the response needs. Wire-identical to the Python SDK's call_id, so the
    // shared server-side run builder pairs both SDKs the same way.
    const callId = this._callSeq++;
    this._calls.push({ model, promptTokens });
    this._emit("llm.called", { model, prompt_tokens: promptTokens, call_id: callId });
    return callId;
  }

  llmResponded(opts: LlmRespondedOptions = {}): void {
    const payload: Record<string, unknown> = {
      completion_tokens: opts.completionTokens ?? 0,
      latency_ms:        opts.latencyMs        ?? 0,
      finish_reason:     opts.finishReason      ?? "stop",
      output_length:     opts.outputLength      ?? (opts.outputText?.length ?? 0),
    };
    // Transmit the output text by default; omit it (bandwidth) when
    // DUNETRACE_OMIT_LLM_OUTPUT_TEXT is set. output_length above is the REAL
    // length; only the text itself is capped.
    if (!omitLlmOutputText()) {
      putCapped(payload, "output", opts.outputText ?? "", this._redaction.maxFieldChars);
    }
    // Echoed so the server-side builders can pair this response with its call by
    // identity rather than arrival order. Omitted (not null) when there is no
    // call to name, keeping the wire format unchanged for that case.
    const callId = this._resolveCallId(opts.callId);
    if (callId !== undefined) payload["call_id"] = callId;
    if (opts.promptTokens)    payload["prompt_tokens"]    = opts.promptTokens;
    if (opts.reasoningTokens) payload["reasoning_tokens"] = opts.reasoningTokens;
    this._finishReason = opts.finishReason ?? "stop";
    this._llmLatencyMs = opts.latencyMs ?? 0;
    const call = callId === undefined ? undefined : this._calls[callId];
    if (call) {
      this._costUsd += estimateCost(
        call.model, opts.promptTokens || call.promptTokens, opts.completionTokens ?? 0,
      );
    }
    this._emit("llm.responded", payload, false);
  }

  // ── Tool hooks ─────────────────────────────────────────────────────────────

  /**
   * Record a tool call, before making it. Throws PolicyViolation when a `stop`
   * policy fires. This cannot wait for a human, so when a policy requires
   * approval for this tool it throws ApprovalDenied: use toolCalledAsync().
   */
  toolCalled(toolName: string, args: Record<string, unknown> = {}): void {
    this._recordToolCall(toolName, args);
    this._refuseIfGated(toolName, args);
  }

  /** toolCalled(), and wait for a human if a policy requires approval. Rejects
   *  with ApprovalDenied unless the call is approved. */
  async toolCalledAsync(toolName: string, args: Record<string, unknown> = {}): Promise<void> {
    this._recordToolCall(toolName, args);
    await this._awaitApproval(toolName, args);
  }

  /** Emit tool.called and check policies, without the approval gate. `alreadyRan`
   *  for a call reported afterwards, which a pending stop is too late for. @internal */
  _recordToolCall(toolName: string, args: Record<string, unknown> = {}, alreadyRan = false): void {
    if (!alreadyRan) this._throwIfStopped();
    // What leaves the process is the redacted, capped serialisation, never the
    // raw args — and serialising is non-throwing, so a circular object or a
    // BigInt in a tool argument can never fail the customer's tool call.
    const { text, truncated, originalLength } = serializeArgs(this._redaction, args);
    const payload: Record<string, unknown> = { tool_name: toolName, args: text };
    if (truncated) {
      payload["args_truncated"]       = true;
      payload["args_original_length"] = originalLength;
      // Same number under the key the shared run_builder already reads for the
      // OTLP path (ToolCall.args_length), so server-side OVERSIZED_TOOL_ARGUMENTS
      // keeps working on a payload the cap has shortened below its threshold.
      payload["args_length"]          = originalLength;
    }
    this._toolCalls += 1;
    this._emit("tool.called", payload);
  }

  toolResponded(
    toolName:    string,
    success:     boolean,
    outputLength = 0,
    latencyMs    = 0,
    error?:      string,
    output       = "",
  ): void {
    // output_length is the REAL length; only the text is capped.
    const payload: Record<string, unknown> = {
      tool_name:     toolName,
      success,
      output_length: outputLength,
      latency_ms:    latencyMs,
    };
    putCapped(payload, "output", output, this._redaction.maxFieldChars);
    if (error) payload["error"] = error;
    if (!success) this._errors += 1;
    this._emit("tool.responded", payload, false);
  }

  // ── Retrieval hooks ────────────────────────────────────────────────────────

  retrievalCalled(indexName: string, query = ""): void {
    const payload: Record<string, unknown> = { index_name: indexName };
    putCapped(payload, "query", query, this._redaction.maxFieldChars);
    this._emit("retrieval.called", payload);
  }

  retrievalResponded(
    indexName:   string,
    resultCount: number,
    topScore?:   number,
    latencyMs    = 0,
    content      = "",
  ): void {
    const payload: Record<string, unknown> = {
      index_name:   indexName,
      result_count: resultCount,
      top_score:    topScore ?? null,
      latency_ms:   latencyMs,
    };
    putCapped(payload, "content", content, this._redaction.maxFieldChars);
    this._emit("retrieval.responded", payload, false);
  }

  // ── Voice hooks (detector pack "voice") ────────────────────────────────────
  //
  // advance semantics mirror the non-voice hooks: a turn-initiating event
  // advances the step counter (like llmCalled / toolCalled), while completion
  // and high-frequency annotation events do not (like llmResponded). This keeps
  // a normal voice turn at ~one step, so the always-on built-in step detectors
  // don't false-fire on a real voice call.

  /**
   * Speech-to-text produced a transcript for one user turn. Turn-initiating —
   * advances the step counter.
   */
  transcriptionReceived(text: string, opts: TranscriptionOptions = {}): void {
    const payload: Record<string, unknown> = {
      text,
      confidence: opts.confidence ?? 1.0,
      latency_ms: opts.latencyMs ?? 0,
    };
    if (opts.audioSeconds) payload["audio_seconds"] = opts.audioSeconds;
    this._emit("transcription.received", payload);
  }

  /**
   * Text-to-speech rendered an agent response. Completes the turn — does not
   * advance the step counter (like llmResponded).
   */
  ttsGenerated(text: string, opts: TtsOptions = {}): void {
    const payload: Record<string, unknown> = {
      text,
      latency_ms: opts.latencyMs ?? 0,
      truncated:  opts.truncated ?? false,
    };
    if (opts.audioSeconds)          payload["audio_seconds"]          = opts.audioSeconds;
    if (opts.voiceId)               payload["voice_id"]               = opts.voiceId;
    if (opts.model)                 payload["model"]                  = opts.model;
    if (opts.provider)              payload["provider"]               = opts.provider;
    if (opts.providerGenerationId)  payload["provider_generation_id"] = opts.providerGenerationId;
    this._emit("tts.generated", payload, false);
  }

  /**
   * A VAD transition (speech_start / speech_end / silence / barge_in).
   * High-frequency annotation — does not advance the step counter.
   */
  voiceActivityDetected(type: VadType, durationMs = 0): void {
    if (!VAD_TYPES.includes(type)) {
      throw new Error(
        `voiceActivityDetected: type must be one of ${VAD_TYPES.join(", ")}, got ${String(type)}`,
      );
    }
    this._emit("voice_activity.detected", { type, duration_ms: durationMs }, false);
  }

  /**
   * A conversational-floor transition (agent_speaking / user_speaking /
   * both_speaking / neither). State annotation — does not advance the step counter.
   */
  turnTaking(action: TurnTakingAction, fromAgent = false, toUser = false): void {
    if (!TURN_TAKING_ACTIONS.includes(action)) {
      throw new Error(
        `turnTaking: action must be one of ${TURN_TAKING_ACTIONS.join(", ")}, got ${String(action)}`,
      );
    }
    this._emit("turn_taking.changed", { action, from_agent: fromAgent, to_user: toUser }, false);
  }

  /**
   * Record where the call audio lives. Storage-agnostic: Dunetrace stores and
   * links the URL but never fetches the audio, so a presigned or private URL is
   * fine (mind its expiry). Annotation event — does not advance the step counter.
   */
  recordingMetadata(url: string, opts: RecordingOptions = {}): void {
    const payload: Record<string, unknown> = { url };
    if (opts.durationSeconds)    payload["duration_seconds"]     = opts.durationSeconds;
    if (opts.format)             payload["format"]               = opts.format;
    if (opts.storageProvider)    payload["storage_provider"]     = opts.storageProvider;
    if (opts.startOffsetSeconds) payload["start_offset_seconds"] = opts.startOffsetSeconds;
    this._emit("recording.available", payload, false);
  }

  // ── Infrastructure signals ─────────────────────────────────────────────────

  /**
   * Emit an infrastructure context event without advancing the step counter.
   * Use for rate limits, cache misses, upstream errors, etc.
   */
  externalSignal(
    signalName: string,
    source      = "",
    meta: Record<string, unknown> = {},
  ): void {
    const payload: Record<string, unknown> = { signal_name: signalName };
    if (source) payload["source"] = source;
    Object.assign(payload, meta);
    // Bypass _emit so step counter does not advance
    const event: AgentEvent = {
      event_type:    "external.signal",
      run_id:        this.runId,
      agent_id:      this._agentId,
      agent_version: this._version,
      step_index:    this._step,
      timestamp:     Date.now() / 1000,
      payload,
    };
    this._events.push(event);
    this._client._emit(event);
  }

  /**
   * Wrap a single LLM call promise and auto-emit llm.called / llm.responded.
   * Supports OpenAI chat completions and Anthropic messages response shapes.
   *
   * @example
   * const response = await run.llm("gpt-4o",
   *   openai.chat.completions.create({ model: "gpt-4o", messages })
   * );
   */
  async llm<T extends Record<string, unknown>>(model: string, call: Promise<T>): Promise<T> {
    const t0       = Date.now();
    const response = await call;
    const latencyMs = Date.now() - t0;
    const r = response as Record<string, unknown>;

    let promptTokens     = 0;
    let completionTokens: number | undefined;
    let finishReason     = "stop";
    let outputText       = "";

    if (Array.isArray(r["choices"])) {
      // OpenAI chat completions format
      const usage = r["usage"] as Record<string, number> | undefined;
      const choice = (r["choices"] as Record<string, unknown>[])[0] ?? {};
      promptTokens     = usage?.["prompt_tokens"]     ?? 0;
      completionTokens = usage?.["completion_tokens"];
      finishReason     = (choice["finish_reason"] as string | undefined) ?? "stop";
      outputText       = ((choice["message"] as Record<string, unknown> | undefined)?.["content"] as string | undefined) ?? "";
    } else if (Array.isArray(r["content"])) {
      // Anthropic messages format
      const usage = r["usage"] as Record<string, number> | undefined;
      promptTokens     = usage?.["input_tokens"]  ?? 0;
      completionTokens = usage?.["output_tokens"];
      finishReason     = (r["stop_reason"] as string | undefined) ?? "stop";
      outputText       = ((r["content"] as Record<string, unknown>[])[0]?.["text"] as string | undefined) ?? "";
    }

    const callId = this.llmCalled(model, promptTokens);
    this.llmResponded({ completionTokens, latencyMs, finishReason, outputText, callId });
    return response;
  }

  // ── Agent memory channel ───────────────────────────────────────────────────
  //
  // Instrumentation for what an agent persists to and reads from its own memory
  // (conversation buffers, scratchpads, long-term stores). None of these advance
  // the step counter — they annotate the run, like externalSignal. The
  // server-side MEMORY_POISONING detector reads these events.

  /**
   * Record that `value` was written to agent memory under `key`.
   *
   * `source` is optional but strongly encouraged — it names where the content
   * originated so downstream detection can weigh injection risk: one of
   * "user_input", "retrieval", "tool_output", "llm_output", "agent_reasoning",
   * "external". Does not advance the step counter.
   */
  memoryWritten(key: string, value: string, source?: MemorySource): void {
    if (source !== undefined && !MEMORY_SOURCES.includes(source)) {
      throw new Error(
        `memoryWritten: source must be one of ${MEMORY_SOURCES.join(", ")} or undefined, got ${String(source)}`,
      );
    }
    const payload: Record<string, unknown> = { key };
    putCapped(payload, "value", value, this._redaction.maxFieldChars);
    if (source !== undefined) payload["source"] = source;
    this._emit("memory.written", payload, false);
  }

  /** Record that agent memory was read at `key`. Does not advance the step counter. */
  memoryRead(key: string): void {
    this._emit("memory.read", { key }, false);
  }

  /**
   * Record that agent memory was cleared — a specific `key`, or all memory when
   * `key` is omitted. Does not advance the step counter.
   */
  memoryCleared(key?: string): void {
    this._emit("memory.cleared", { key: key ?? null }, false);
  }

  finalAnswer(): void {
    this._exitReason = "final_answer";
  }

  /** Set the exit reason the client reports if the agent set none. Used for
   *  the SDK-decided endings: `idle`, `process_exit`, `explicit_run_opened`.
   *  @internal */
  _setExitReasonIfUnset(reason: string): void {
    if (this._exitReason === null) this._exitReason = reason;
  }

  // ── Accessors (internal / testing) ────────────────────────────────────────

  currentStep(): number      { return this._step; }
  exitReason():  string|null { return this._exitReason; }
  getEvents():   AgentEvent[] { return this._events; }

  // ── Private ────────────────────────────────────────────────────────────────

  /**
   * Which llm.called this response belongs to.
   *
   * An explicit id is honoured when it names a call this run actually made; an
   * out-of-range one means llm.called never landed (its emit was swallowed), so
   * the key is omitted rather than pointing at a different call. With no
   * explicit id the most recent call is correct — that is the adjacent
   * called/responded pair every manual caller emits. Matches
   * RunContext.llm_responded's call_index handling in the Python SDK.
   */
  private _resolveCallId(explicit?: number): number | undefined {
    if (explicit !== undefined) {
      return Number.isInteger(explicit) && explicit >= 0 && explicit < this._callSeq
        ? explicit
        : undefined;
    }
    return this._callSeq > 0 ? this._callSeq - 1 : undefined;
  }

  private _emit(type: EventType, payload: Record<string, unknown>, advance = true): void {
    // A run the SDK closed for the caller (an implicit run that idled out) can
    // still sit in the async context: never attach events after its terminal
    // event. Same rule as the Python SDK's RunContext._emit.
    if (this.closed) return;
    if (advance) this._step++;
    const event: AgentEvent = {
      event_type:    type,
      run_id:        this.runId,
      agent_id:      this._agentId,
      agent_version: this._version,
      step_index:    this._step,
      timestamp:     Date.now() / 1000,
      payload,
    };
    this._events.push(event);
    this._client._emit(event);
    if (type === "tool.called" || type === "llm.responded" || type === "tool.responded") {
      this._checkPolicies(type);
    }
  }

  // ── Policies ───────────────────────────────────────────────────────────────

  /** The policy host, when policies may act on this run. An implicit run's
   *  boundary is a guess, so nothing acts on it. */
  private _policies(): PolicyHost | null {
    return this._host && this._host.engine.size > 0 && !this.implicit && !this._recordOnly
      ? this._host
      : null;
  }

  private _evalContext(event: Record<string, unknown>, args?: Record<string, unknown>): EvaluationContext {
    const now = new Date();
    return {
      args,
      run: {
        agent_id:        this._agentId,
        run_id:          this.runId,
        agent_version:   this._version,
        step_count:      this._step,
        tool_call_count: this._toolCalls,
        error_count:     this._errors,
        cost_usd:        this._costUsd,
        event_count:     this._events.length,
        duration_ms:     now.getTime() - this._startedAt,
      },
      event: { ...event, timestamp: now.getTime() / 1000, hour: now.getUTCHours() },
    };
  }

  private _checkPolicies(eventType: EventType): void {
    const host = this._policies();
    if (!host) return;
    const metrics: Record<string, unknown> = {
      tool_call_count: this._toolCalls,
      step_count:      this._step,
      cost_usd:        this._costUsd,
      error_count:     this._errors,
      finish_reason:   this._finishReason,
      llm_latency_ms:  this._llmLatencyMs,
    };
    const { enforce, logs } = host.engine.decide(
      this._agentId, metrics, this._evalContext({ type: eventType }), this._fired, this._observer(host),
    );
    for (const policy of enforce ? [...logs, enforce] : logs) {
      this._emit("policy.triggered", {
        policy_name: policy.name,
        action_type: policy.action.type ?? "log",
        trigger:     policy.condition.trigger,
        value:       metrics[policy.condition.trigger] ?? null,
      }, false);
    }
    if (enforce) this._applyPolicy(enforce);
  }

  private _applyPolicy(policy: Policy): void {
    this._fired.add(policy.key);
    const params = policy.action.params ?? {};
    const text = (key: string): string | null => (params[key] ? String(params[key]) : null);
    switch (policy.action.type) {
      case "stop":
        throw new PolicyViolation(
          policy.name, policy.action, text("message") ?? `Policy '${policy.name}' stopped the run`,
        );
      case "switch_model":
        this.modelOverride = text("model") ?? this.modelOverride;
        break;
      case "inject_prompt": {
        const prompt = text("prompt");
        if (prompt) this.promptAdditions.push(prompt);
        break;
      }
      case "stop_current_tts":
        this.stopTts = true;
        break;
      case "escalate_to_human":
        this.escalateToHuman = true;
        this.escalationReason = text("reason") ?? this.escalationReason;
        break;
      case "inject_recovery_prompt":
        this.recoveryPrompt = text("prompt") ?? this.recoveryPrompt;
        break;
      case "slow_response_pace":
        this.responsePace = text("pace") ?? "slow";
        break;
    }
  }

  /** Remove and return the oldest injected prompt, or null. */
  popPromptAddition(): string | null {
    return this.promptAdditions.shift() ?? null;
  }

  // ── Stops the agent has not seen yet ───────────────────────────────────────
  //
  // A stop can fire where throwing goes nowhere: in a callback on a promise the
  // agent already holds, or inside a framework that swallows errors. It is kept,
  // and raised by the next LLM or tool call, or at the latest when dt.run() ends.

  /** Run `emit`, keeping a stop it raises for later. @internal */
  _deferStop(emit: () => void): void {
    try {
      emit();
    } catch (err) {
      if (!(err instanceof PolicyViolation)) throw err;
      this._pendingStop = this._pendingStop ?? err;
    }
  }

  /** Raise a kept stop. Once the agent's own code has been given it, handling it
   *  is up to that code; pass false where a framework will catch it. @internal */
  _throwIfStopped(seenByAgent = true): void {
    const stop = this._pendingStop;
    if (!stop) return;
    if (seenByAgent) this._pendingStop = null;
    throw stop;
  }

  /** @internal */
  _stopPending(): PolicyViolation | null { return this._pendingStop; }

  // ── Approvals ──────────────────────────────────────────────────────────────

  private _approvalPolicy(toolName: string, args: Record<string, unknown>): Policy | null {
    const host = this._policies();
    if (!host) return null;
    // A tool usually takes one options object, recorded under its parameter
    // name. Expose its fields too, so args.amount matches however it is written.
    const values = Object.values(args);
    const only = values.length === 1 ? values[0] : null;
    const flat = typeof only === "object" && only !== null && !Array.isArray(only) ? { ...only, ...args } : args;
    try {
      return host.engine.findApproval(
        this._agentId, toolName,
        this._evalContext({ type: "before_tool_call", tool_name: toolName }, flat),
        this._observer(host),
      );
    } catch (err) {
      throw this._approvalError(toolName, err); // could not tell, so no
    }
  }

  private _approvalError(toolName: string, err: unknown): ApprovalDenied {
    const why = err instanceof Error ? err.message : String(err);
    return new ApprovalDenied(toolName, "error", 0, null, null,
      `Approval for tool '${toolName}' could not be requested, so the call is blocked (${why})`);
  }

  /** For callers that cannot wait: a gated call is refused. @internal */
  _refuseIfGated(toolName: string, args: Record<string, unknown>): void {
    if (this._approvalPolicy(toolName, args)) {
      throw this._approvalError(toolName, new Error(
        "it needs a human's approval, and a synchronous call cannot wait for one: make the tool an " +
        "async function, or use run.toolCalledAsync()",
      ));
    }
  }

  /** How to wait for the human this call needs, or null when it needs none. @internal */
  _approvalFor(toolName: string, args: Record<string, unknown>): (() => Promise<void>) | null {
    const policy = this._approvalPolicy(toolName, args);
    if (!policy) return null;
    const timeout = Number(policy.action.params?.timeout_s);
    return () => this.requestApproval(toolName, args, timeout > 0 ? { timeoutS: timeout } : {});
  }

  /** Wait for a human if a policy gates this call. @internal */
  async _awaitApproval(toolName: string, args: Record<string, unknown>): Promise<void> {
    const approval = this._approvalFor(toolName, args);
    if (!approval) return;
    await approval();
    this._throwIfStopped(); // a stop may have fired while the human decided
  }

  /**
   * Ask a human to approve a tool call and wait for the answer. Rejects with
   * ApprovalDenied when they deny it, when nobody answers within `timeoutS`
   * (default 300), and when the request cannot be made.
   */
  async requestApproval(
    toolName: string,
    args?: Record<string, unknown>,
    opts: { timeoutS?: number; pollIntervalS?: number } = {},
  ): Promise<void> {
    const timeoutS = opts.timeoutS ?? 300;
    let id: number;
    const api = this._host?.approvals;
    try {
      if (!api) throw new Error("this run's client has no approvals API");
      const row = await api.create({
        run_id:          this.runId,
        agent_id:        this._agentId,
        tool_name:       toolName,
        // Shown to a person, so redacted and capped like the event.
        tool_args:       args === undefined ? null : serializeArgs(this._redaction, args).text,
        timeout_seconds: timeoutS,
      });
      id = Number(row.id);
      if (!Number.isInteger(id)) throw new Error("the API returned no approval id");
    } catch (err) {
      throw this._approvalError(toolName, err);
    }
    this._emit("approval.requested", { approval_id: id, tool_name: toolName }, false);

    const deadline = Date.now() + timeoutS * 1000;
    // A failed read counts as undecided: the gate stays shut and we ask again.
    const read = async (): Promise<ApprovalRow> => {
      try {
        return (await api!.get(id)) ?? {};
      } catch {
        return {};
      }
    };
    const statusOf = (r: ApprovalRow): string => (typeof r.status === "string" && r.status ? r.status : "pending");

    let row = await read();
    while (statusOf(row) === "pending" && Date.now() < deadline) {
      const wait = Math.min((opts.pollIntervalS ?? 2) * 1000, deadline - Date.now());
      await new Promise(done => setTimeout(done, wait));
      row = await read();
    }
    let status = statusOf(row);
    if (status === "pending") {
      status = "timeout";
      try {
        // Null means a human answered between our last read and now. That wins.
        if (await api!.timeout(id) === null) {
          row = await read();
          if (statusOf(row) !== "pending") status = statusOf(row);
        }
      } catch { /* not recorded on the server; still refused here */ }
    }

    const clean = (v: unknown): string | null => (typeof v === "string" && v.trim() ? v.trim() : null);
    const note = clean(row.note);
    const decidedBy = clean(row.decided_by);
    const payload: Record<string, unknown> = { approval_id: id, tool_name: toolName };
    if (note) payload["note"] = note;
    if (decidedBy) payload["decided_by"] = decidedBy;
    if (status === "granted") {
      this._emit("approval.granted", payload, false);
      return;
    }
    this._emit(status === "timeout" ? "approval.timeout" : "approval.denied", payload, false);
    throw new ApprovalDenied(toolName, status, id, note, decidedBy);
  }

  // ── Evaluation records ─────────────────────────────────────────────────────

  /** Dry-run firings always ship: they are all a dry run produces. */
  private _observer(host: PolicyHost): PolicyObserver | null {
    if (!host.reporting && !host.engine.hasDryRun) return null;
    return (policy, triggerMatched, trace, fired) => {
      const dryRunFiring = policy.isDryRun && fired && !this._fired.has(policy.key);
      const { trigger } = policy.condition;
      const action = policy.action.type ?? "log";
      if (dryRunFiring && action !== "log" && trigger !== "before_tool_call") {
        this._fired.add(policy.key); // would have fired once, so report it once
      }
      if (!dryRunFiring && !host.reporting) return;
      const { admit, sampled } = dryRunFiring
        ? { admit: true, sampled: false }
        : host.rateLimiter.admit(policy.key);
      if (!admit) return;
      const { stale, ageS } = host.engine.bundleStatus(this._agentId);
      // Straight to the client: this describes the run, it is not part of it.
      this._client._emit({
        event_type:    "policy.evaluated",
        run_id:        this.runId,
        agent_id:      this._agentId,
        agent_version: this._version,
        step_index:    this._step,
        timestamp:     Date.now() / 1000,
        payload: {
          policy_name:          policy.name,
          policy_id:            policy.id,
          agent_id:             this._agentId,
          run_id:               this.runId,
          trigger,
          trigger_matched:      triggerMatched,
          fired,
          conditions:           trace,
          reason:               evaluationReason(trigger, triggerMatched, trace, fired),
          sampled,
          ts:                   Date.now() / 1000,
          policy_bundle_stale:  stale,
          policy_bundle_age_s:  ageS,
          mode:                 policy.mode,
          step_index:           this._step,
          would_action_type:    action,
          would_action_params:  policy.action.params ?? null,
          matched_branch:       fired ? matchedBranch(trigger, trace) : null,
        },
      });
    };
  }
}

function matchedBranch(trigger: string, trace: ComparisonTrace[]): string {
  const passed = trace.filter(c => c.result).map(c => c.field_path);
  return (trigger === "expression" && passed.length ? passed : [trigger, ...passed]).join(" + ");
}

function evaluationReason(
  trigger: string, triggerMatched: boolean, trace: ComparisonTrace[], fired: boolean,
): string {
  if (fired) return "fired: all conditions matched";
  if (!triggerMatched) return `did not fire: trigger '${trigger}' did not match`;
  const failed = trace.find(c => !c.result);
  if (!failed) return "did not fire";
  return `did not fire: ${failed.field_path} ${failed.operator} ${safeJsonStringify(failed.expected)}` +
    ` (actual ${safeJsonStringify(failed.actual)})`;
}
