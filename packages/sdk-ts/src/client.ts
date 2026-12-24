import { randomUUID } from "node:crypto";
import { agentVersion } from "./hash.js";
import { DunetraceRun, type PolicyHost } from "./run.js";
import { httpApprovalApi } from "./approvals.js";
import {
  EvaluationRateLimiter,
  Policy,
  PolicyEngine,
  PolicyViolation,
  isPolicyError,
  type PolicyOptions,
} from "./policies.js";
import { EventBuffer } from "./buffer.js";
import {
  resultLength as _resultLength,
  resultText as _resultText,
  safeEmit as _safeEmit,
} from "./util.js";
import {
  capText,
  compileDenylist,
  resolveMaxFieldChars,
  type RedactionSettings,
} from "./redaction.js";
import { HttpBatchEmitter, type BatchEmitter } from "./emitters.js";
import { httpSuppression, runStorage as _runStorage, clearRunOpener, getCurrentRun, setRunOpener, type EntryRunHandle } from "./context.js";
import { parseDsn, dsnHost } from "./dsn.js";
import { registerOwnEndpoint, wrapAnthropicClient, wrapOpenAIClient } from "./auto.js";
import * as otel from "./otel.js";
import { rootSpanIdHex, traceIdHex } from "./otel-ids.js";
import type { AgentEvent, ClientOptions, EventSink, RunOptions } from "./models.js";

export { getCurrentRun };

const LOCAL_INGEST = "http://localhost:8001";

/** `new Dunetrace()` was built with nowhere to send events.
 *
 *  There is no default endpoint on purpose. The SDK used to fall back to
 *  `http://localhost:8001`, so an install with no backend running, or one
 *  whose environment never reached the process, shipped into nothing and the
 *  agent ran on as if observed. A connection error gets debugged; silence gets
 *  walked away from. Thrown from the constructor, before any agent code runs,
 *  with the fix in the message. Same contract as the Python SDK. */
export class MissingEndpointError extends Error {
  constructor(dsnProblem = "") {
    const lead = dsnProblem
      ? `Dunetrace: DUNETRACE_DSN was set but could not be used (${dsnProblem}), and no other endpoint is configured.`
      : "Dunetrace: no ingest endpoint configured, so events would go nowhere.";
    super(
      `${lead}\n` +
      "Point it at your Dunetrace backend with one of:\n" +
      `    export DUNETRACE_ENDPOINT=${LOCAL_INGEST}\n` +
      `    new Dunetrace({ endpoint: "${LOCAL_INGEST}" })\n` +
      "    export DUNETRACE_DSN=https://<api_key>@<host>   (endpoint and key in one value)\n" +
      "No backend yet? Start one locally (needs Docker):\n" +
      "    git clone https://github.com/dunetrace/dunetrace && cd dunetrace\n" +
      "    docker compose -f docker-compose.ghcr.yml up -d\n" +
      "To run without a backend, pass a custom `emitter`.",
    );
    this.name = "MissingEndpointError";
  }
}

// ── Exit flush ────────────────────────────────────────────────────────────────
//
// A TypeScript agent that exits without calling `dt.shutdown()` used to ship
// NOTHING. The only drain path is the 200ms `setInterval` below, deliberately
// `unref()`'d so instrumentation never holds a process open — and a script that
// awaits one `dt.run()` and returns finishes well inside one tick, so that timer
// never fires and the whole run dies in the buffer. That is the normal shape of
// a CLI agent, a cron job and a Lambda handler. The Python client has never had
// this problem: it registers a weakref'd `atexit` flush (sdk-py client.py), so
// no explicit call is needed there either.
//
// `beforeExit` is Node's equivalent and the only hook that can do this: it fires
// when the loop has drained and the process is about to exit *naturally*, and
// async work started from it keeps the loop alive until that work settles — then
// fires again. So the flush completes, and the process still exits exactly when
// it would have. `exit` cannot be used (synchronous only, so the HTTP POST could
// never complete) and signal handlers are deliberately NOT installed: adding one
// suppresses Node's default SIGINT/SIGTERM termination, which would keep the
// process alive longer than it otherwise would run. `process.exit()` and a fatal
// signal therefore still lose the buffer, exactly as `atexit` does in Python.
//
// ONE listener for the whole module, iterating a registry of live clients, not
// one listener per client: a test file (or any app) that constructs a few dozen
// clients would otherwise trip Node's MaxListenersExceededWarning. Clients are
// held by WeakRef and a FinalizationRegistry drops the dead entries, so the
// registry never keeps a client alive the way a captured closure would — the
// same reason the Python hook holds a weakref.

const _liveClients = new Set<WeakRef<Dunetrace>>();

const _clientFinalizer =
  typeof FinalizationRegistry === "function"
    ? new FinalizationRegistry<WeakRef<Dunetrace>>((ref) => { _liveClients.delete(ref); })
    : null;

let _exitHookInstalled = false;

function _installExitFlushHook(): void {
  if (_exitHookInstalled) return;
  if (typeof process === "undefined" || typeof process.on !== "function") return;
  _exitHookInstalled = true;
  process.on("beforeExit", () => {
    for (const ref of _liveClients) {
      void ref.deref()?._flushBeforeExit();
    }
  });
}

// ── Crash hook ───────────────────────────────────────────────────────────────
//
// `uncaughtExceptionMonitor` observes without changing what Node does next:
// the process still crashes exactly as before. Installed once per process for
// the clients that open runs on their own; each turns the crash into
// run.errored on its open implicit runs, or on a one-event run when none is
// open, so an unhandled exception is never silent. Exceptions `dt.run()`
// already recorded are skipped.
const _crashClients = new Set<WeakRef<Dunetrace>>();
const _recordedErrors = new WeakSet<object>();
let _crashHookInstalled = false;

function _markRecorded(err: unknown): void {
  if (typeof err === "object" && err !== null) _recordedErrors.add(err);
}

function _installCrashHook(): void {
  if (_crashHookInstalled) return;
  if (typeof process === "undefined" || typeof process.on !== "function") return;
  _crashHookInstalled = true;
  process.on("uncaughtExceptionMonitor", (err: unknown) => {
    for (const ref of _crashClients) {
      try { ref.deref()?._recordCrash(err); } catch { /* never throw from a crash hook */ }
    }
  });
}

function _envBool(name: string, fallback: boolean): boolean {
  const raw = process.env[name];
  if (raw === undefined) return fallback;
  return ["1", "true", "yes", "on"].includes(raw.trim().toLowerCase());
}

function _scriptName(): string {
  try {
    const argv1 = process.argv[1] ?? "";
    const base = argv1.split(/[\\/]/).pop() ?? "";
    return base || "implicit";
  } catch {
    return "implicit";
  }
}

interface ImplicitHandle {
  run: DunetraceRun;
  finish: (err?: unknown) => void;
  timer: ReturnType<typeof setTimeout> | null;
  openedAt: number;
}

/** Hard caps on a guessed run, as in the Python SDK: a busy async context with
 *  no request boundary never goes idle, so without them an implicit run grows
 *  without bound. Hitting either closes it (exit_reason max_age / max_events);
 *  the next call opens a fresh one. */
const IMPLICIT_MAX_AGE_MS = 600_000;
const IMPLICIT_MAX_EVENTS = 1000;

export class Dunetrace {
  private _ingestUrl:  string | null;
  private _apiKey:     string;
  /** Run-aware outbound queue — sheds the oldest whole run under overload and
   *  never sheds a run terminal. See buffer.ts. */
  private _buffer:     EventBuffer;
  private _timeoutMs:  number;
  private _redaction:  RedactionSettings;
  private _drainTimer: ReturnType<typeof setInterval> | null = null;
  private _emitJson:   boolean;
  private _emitter:    BatchEmitter;
  private _exporter:   EventSink | null;
  /** This client's entry in the module-level exit-flush registry — see the
   *  "Exit flush" note above. null when the hook is off (`flushOnExit: false`)
   *  or already withdrawn by shutdown(). */
  private _exitRef:    WeakRef<Dunetrace> | null = null;
  /** Guards the exit flush against re-entry: `beforeExit` fires again once the
   *  flush's own async work settles, and without this it would start a second
   *  flush on top of the first. */
  private _exitFlushing = false;
  /** An emitter.retryPending() call is in flight. See _retryPending. */
  private _retrying = false;
  /** Runs this client opened on its own, by run id, with their idle timers.
   *  See _openImplicitRun for how they end. */
  private _implicitOpen = new Map<string, ImplicitHandle>();
  /** Entry-point runs (wrapGenerateText / wrapStreamText) not yet finished. */
  private _entryOpen = new Map<string, (err?: unknown) => void>();
  private _implicitRuns: boolean;
  private _implicitIdleMs: number;
  private _defaultAgentId: string;
  private _implicitAnnounced = false;
  private _crashRef: WeakRef<Dunetrace> | null = null;
  private _policies: PolicyHost;
  private _policySecret: string;

  constructor(opts: ClientOptions = {}) {
    // A DSN carries endpoint and key in one value. Explicit options and the
    // dedicated env vars win over it, so adding one never changes an
    // existing configuration.
    const dsn = opts.dsn ?? process.env.DUNETRACE_DSN ?? "";
    let dsnEndpoint = "";
    let dsnKey = "";
    let dsnProblem = "";
    if (dsn) {
      try {
        ({ endpoint: dsnEndpoint, apiKey: dsnKey } = parseDsn(dsn));
      } catch (err) {
        dsnProblem = err instanceof Error ? err.message : String(err);
        process.stderr.write(`[dunetrace] ignoring DUNETRACE_DSN for host ${dsnHost(dsn)}: ${dsnProblem}\n`);
      }
    }
    // `??`, not `||`, for the option: an explicit endpoint "" must not fall
    // through to the environment. There is no default to fall back to (see
    // MissingEndpointError). With a custom emitter the endpoint is optional;
    // without one, only markDeploy() needs it, and it says so.
    const base      = (opts.endpoint ?? (process.env.DUNETRACE_ENDPOINT || dsnEndpoint)).trim().replace(/\/$/, "");
    if (!base && !opts.emitter) throw new MissingEndpointError(dsnProblem);
    this._ingestUrl = base ? base + "/v1/ingest" : null;
    // Tell HTTP instrumentation to ignore our own traffic. Without this, shipping
    // a batch would emit a tool.called describing the ship, which buffers another
    // event, which ships — a feedback loop against our own ingest.
    if (base) registerOwnEndpoint(base);
    this._apiKey    = opts.apiKey ?? (process.env.DUNETRACE_API_KEY || dsnKey || "");
    this._emitJson  = opts.emitAsJson ?? false;
    const apiUrl    = opts.apiUrl ?? (process.env.DUNETRACE_API_URL || "http://localhost:8002");
    this._policySecret = opts.policySecret ?? process.env.DUNETRACE_POLICY_SECRET ?? "";
    this._policies  = {
      engine:      new PolicyEngine(),
      approvals:   httpApprovalApi(apiUrl.replace(/\/$/, ""), this._apiKey),
      reporting:   opts.policyEvaluationReporting ?? _envBool("DUNETRACE_POLICY_EVAL_REPORTING", false),
      rateLimiter: new EvaluationRateLimiter(),
    };
    this._buffer     = new EventBuffer(opts.bufferSize ?? 10_000);
    this._timeoutMs  = opts.timeoutMs  ?? 5_000;
    // Content caps and redaction (redaction.ts), read by every run's emit hooks.
    if (opts.redact !== undefined && typeof opts.redact !== "function") {
      throw new TypeError("redact must be a function (args => args)");
    }
    this._redaction  = {
      maxFieldChars: resolveMaxFieldChars(opts.maxFieldChars),
      redact:        opts.redact ?? null,
      denylist:      compileDenylist(opts.redactKeys),
    };
    this._emitter    = opts.emitter ?? new HttpBatchEmitter(base, this._apiKey, this._timeoutMs);
    // OTel export (opt-in via DUNETRACE_OTEL_* env). When enabled and the
    // caller didn't wire an exporter explicitly, build one on the shared tracer.
    // otel.init() never throws and returns false when unconfigured, so this is
    // a no-op for anyone not using OTel.
    this._exporter   = opts.exporter ?? (otel.init() ? otel.createEventSink() : null);

    // Runs that open themselves. See _openImplicitRun for the rules on when
    // they end. The most recent client is the one instrumentation asks.
    this._implicitRuns   = opts.implicitRuns ?? _envBool("DUNETRACE_IMPLICIT_RUNS", true);
    const idleS          = opts.implicitRunIdleS ?? Number(process.env.DUNETRACE_IMPLICIT_RUN_IDLE_S);
    this._implicitIdleMs = Math.max(0.01, Number.isFinite(idleS) && idleS > 0 ? idleS : 30) * 1000;
    this._defaultAgentId = opts.defaultAgentId ?? process.env.DUNETRACE_AGENT_ID ?? "";
    if (this._implicitRuns) {
      // Weakly held: the process-wide opener must not keep a client alive
      // (that defeated the exit-flush registry's WeakRef design).
      const self = new WeakRef(this);
      setRunOpener({
        implicit: (openedBy) => self.deref()?._openImplicitRun(openedBy) ?? null,
        entry:    (openedBy, agentId) => self.deref()?._openEntryRun(openedBy, agentId) ?? null,
      }, this);
      this._crashRef = new WeakRef(this);
      _crashClients.add(this._crashRef);
      _installCrashHook();
    } else {
      // Most recent client wins in both directions: this one opted out.
      setRunOpener(null);
    }

    const interval = opts.flushIntervalMs ?? 200;
    this._drainTimer = setInterval(() => { this._drain(); }, interval);
    // Don't prevent the process from exiting naturally
    if (typeof this._drainTimer.unref === "function") {
      this._drainTimer.unref();
    }

    // Flush whatever is still buffered when the process exits on its own. The
    // drain timer above is unref'd, so without this a process that finishes
    // before the first tick ships nothing at all. See the "Exit flush" note
    // above for why this is `beforeExit` and nothing else.
    if (opts.flushOnExit !== false) {
      this._exitRef = new WeakRef(this);
      _liveClients.add(this._exitRef);
      _clientFinalizer?.register(this, this._exitRef, this._exitRef);
      _installExitFlushHook();
    }
  }

  // ── Run context ────────────────────────────────────────────────────────────

  async run<T>(
    agentId: string,
    opts:    RunOptions,
    fn:      (run: DunetraceRun) => Promise<T>,
  ): Promise<T> {
    const { run, finish } = this._startRun(agentId, opts);
    let result: T;
    try {
      result = await _runStorage.run(run, () => fn(run));
      run._throwIfStopped(); // a stop nothing has raised yet
    } catch (err) {
      // An error on the way out of a stopped run must not hide the stop.
      const stop = isPolicyError(err) ? null : run._stopPending();
      if (stop) (stop as Error & { cause?: unknown }).cause = err;
      const thrown = stop ?? err;
      finish(thrown);
      _markRecorded(thrown);
      throw thrown;
    }
    finish();
    return result;
  }

  /**
   * Open a run: build the DunetraceRun, emit run.started, and hand back a
   * `finish` that emits the terminal event once. `run()` wraps this in the
   * async context; the implicit and entry-point paths below use it directly
   * because their end is decided elsewhere (an idle timer, a framework
   * callback, process exit).
   */
  private _startRun(
    agentId: string,
    opts:    RunOptions,
    extra:   { openedBy?: string; implicit?: boolean } = {},
  ): { run: DunetraceRun; finish: (err?: unknown) => void } {
    const model   = opts.model        ?? "unknown";
    const tools   = opts.tools        ?? [];
    const version = agentVersion(opts.systemPrompt ?? "", model, tools);
    const run     = new DunetraceRun(agentId, version, this, opts.runId);
    run.openedBy  = extra.openedBy ?? null;
    run.implicit  = extra.implicit === true;
    if (!run.implicit) this._refreshPolicies(agentId);

    // A declared run never nests under a guessed one: close the implicit run
    // active in this context first, so the events that follow belong to the
    // run the agent declared.
    const active = _runStorage.getStore();
    if (!run.implicit && active && active.implicit && !active.closed) {
      this._closeImplicit(active.runId, "explicit_run_opened");
    }

    // Auto-thread parent_run_id: if this run opens while another run is already
    // active (this call is nested inside an enclosing run's fn, so
    // _runStorage.getStore() returns that parent) and the caller didn't pass
    // parentRunId, inherit the active run's id. This links nested multi-agent
    // runs into a parent/child graph with no manual id threading — the substrate
    // the server-side DELEGATION_LOOP and HANDOFF_CONTEXT_LOSS detectors consume.
    // An explicit parentRunId always wins. Propagation follows AsyncLocalStorage,
    // so it survives awaits within the same async context. A closed or implicit
    // run is never a parent.
    const parent = active && !active.closed && !active.implicit ? active : null;
    const parentRunId = opts.parentRunId ?? parent?.runId ?? null;

    // Only a sink that actually produces OTel spans gets the correlation ids,
    // and only for a run it will export: an id for a dropped run is a
    // deep-link to a trace that exists nowhere. The decision rides on
    // run.started so the detector exports this run's signal spans exactly
    // when this SDK exported the run.
    let otelSampled: boolean | null = null;
    const sink = this._exporter;
    if (sink?.exportsOtelSpans === true) {
      try {
        otelSampled = sink.shouldSample ? sink.shouldSample(run.runId, parentRunId) === true : true;
      } catch {
        // A sink is telemetry: a throwing hook must never stop the agent's run.
        // No decision means no ids and no otel_sampled on run.started.
        otelSampled = null;
      }
      if (otelSampled) {
        run.otelTraceId      = traceIdHex(run.runId) || null;
        run.otelParentSpanId = rootSpanIdHex(run.runId) || null;
      }
    }

    // Content caps, applied AFTER the version hash above so grouping stays
    // stable however long the prompt is. Markers only when a cut happened, so
    // an ordinary run.started is byte-identical to before.
    const maxChars = this._redaction.maxFieldChars;
    const input    = capText(opts.userInput ?? "", maxChars);
    const prompt   = capText(opts.systemPrompt ?? "", maxChars);
    const startedPayload: Record<string, unknown> = {
      input_text:    input.text,
      system_prompt: prompt.text,
      model,
      tools,
    };
    if (input.truncated) {
      startedPayload["input_text_truncated"]       = true;
      startedPayload["input_text_original_length"] = input.originalLength;
    }
    if (prompt.truncated) {
      startedPayload["system_prompt_truncated"]       = true;
      startedPayload["system_prompt_original_length"] = prompt.originalLength;
    }
    // A run the SDK opened says so, and names the call that opened it. The
    // detector reads `implicit` and holds the run's signals in shadow.
    if (run.openedBy) startedPayload["opened_by"] = run.openedBy;
    if (run.implicit) startedPayload["implicit"]  = true;
    if (otelSampled !== null) startedPayload["otel_sampled"] = otelSampled;

    _safeEmit(() => { this._emit({
      event_type:    "run.started",
      run_id:        run.runId,
      agent_id:      agentId,
      agent_version: version,
      step_index:    0,
      timestamp:     Date.now() / 1000,
      payload: startedPayload,
      parent_run_id: parentRunId,
      trace_id:      opts.traceId ?? null,
      conversation_id: opts.conversationId ?? null,
    }); }, "dt.run");

    const finish = (err?: unknown): void => {
      if (run.closed) return;
      run.closed = true;
      if (err !== undefined) {
        _safeEmit(() => { this._emit({
          event_type:    "run.errored",
          run_id:        run.runId,
          agent_id:      agentId,
          agent_version: version,
          step_index:    run.currentStep(),
          timestamp:     Date.now() / 1000,
          payload: this._terminalPayload(run.runId, {
            error_type: (err instanceof Error) ? err.name : "Error",
            error:      String(err),
            step_index: run.currentStep(),
            ...(err instanceof PolicyViolation
              ? { exit_reason: "policy_violation", policy_name: err.policyName }
              : {}),
          }),
        }); }, "dt.run");
        return;
      }
      if (run.promptAdditions.length > 0) {
        console.warn(
          `[dunetrace] an inject_prompt policy fired, but the run ended without reading ${run.promptAdditions.length} ` +
          "prompt(s), so it had no effect. Call run.popPromptAddition() and add the result to your next LLM call.",
        );
      }
      _safeEmit(() => { this._emit({
        event_type:    "run.completed",
        run_id:        run.runId,
        agent_id:      agentId,
        agent_version: version,
        step_index:    run.currentStep(),
        timestamp:     Date.now() / 1000,
        payload: this._terminalPayload(run.runId, {
          total_steps:     run.currentStep(),
          exit_reason:     run.exitReason() ?? "completed",
          tool_call_count: run.getEvents().filter(e => e.event_type === "tool.called").length,
        }),
      }); }, "dt.run");
    };

    return { run, finish };
  }

  // ── Runs that open themselves ──────────────────────────────────────────────
  //
  // Every event belongs to a run, and a run needs a start and an end. When
  // instrumentation finds no run, the client decides both. How the run ENDS,
  // in the order tried:
  //
  //   1. A framework says so. `wrapGenerateText` / `wrapStreamText` open an
  //      exact run around the call (_openEntryRun) and close it when the call
  //      settles. Ordinary runs; nothing is guessed.
  //   2. The caller's own `dt.run()` closes an implicit run active in the same
  //      context (`exit_reason: explicit_run_opened`), so a real run never
  //      nests under a guessed one.
  //   3. Idle. A bare LLM call with no boundary in sight opens an *implicit*
  //      run and enters it into this async context; the calls that follow
  //      attach to it. It closes after implicitRunIdleS seconds with no
  //      events (`exit_reason: idle`). This is the rule for scripts. It is a
  //      guess, and the run says so on the wire (`implicit: true`,
  //      `opened_by`); the detector holds its signals in shadow.
  //   4. Process exit. shutdown() and the exit flush close whatever implicit
  //      runs are open (`exit_reason: process_exit`).
  //   5. A crash. An uncaught exception errors the open implicit runs, or a
  //      one-event run when none is open.
  //
  // The known weak spot is a long-lived server with no request boundary:
  // calls from many requests in one async context share an implicit run
  // until it goes idle. That is why implicit runs are shadowed, and why the
  // entry-point rules run first.

  _openImplicitRun(openedBy: string): DunetraceRun | null {
    if (!this._implicitRuns) return null;
    const agentId = this._defaultAgentId || _scriptName();
    const { run, finish } = this._startRun(agentId, {}, { openedBy, implicit: true });
    // enterWith: the rest of this synchronous execution and every async
    // continuation from it sees this run, which is how the calls that follow
    // attach without any code at the call site.
    _runStorage.enterWith(run);
    const handle: ImplicitHandle = { run, finish, timer: null, openedAt: Date.now() };
    this._implicitOpen.set(run.runId, handle);
    this._armIdle(handle);
    if (!this._implicitAnnounced) {
      this._implicitAnnounced = true;
      process.stderr.write(
        `[dunetrace] no run was open when ${openedBy} was called, so one was opened for agent ` +
        `"${agentId}". It closes after ${Math.round(this._implicitIdleMs / 1000)}s without events or at ` +
        `process exit, and its signals are held in shadow. Wrap the agent in dt.run() or use ` +
        `wrapGenerateText() for exact run boundaries.\n`,
      );
    }
    return run;
  }

  _openEntryRun(openedBy: string, agentId?: string): EntryRunHandle | null {
    if (!this._implicitRuns) return null;
    // What the user configured wins over a name derived from the entry point.
    const id = this._defaultAgentId || agentId || openedBy.split(".")[0] || "agent";
    const { run, finish } = this._startRun(id, {}, { openedBy });
    // Tracked until it finishes, so a stream that is aborted, never consumed,
    // or whose callbacks never fire still gets its terminal event at
    // shutdown() / process exit instead of being left stalled.
    this._entryOpen.set(run.runId, finish);
    const tracked = (err?: unknown): void => {
      this._entryOpen.delete(run.runId);
      finish(err);
    };
    return { run, finish: tracked };
  }

  private _armIdle(handle: ImplicitHandle): void {
    if (handle.timer !== null) clearTimeout(handle.timer);
    const sinceOpen = Date.now() - handle.openedAt;
    const untilCap = Math.max(0, IMPLICIT_MAX_AGE_MS - sinceOpen);
    handle.timer = setTimeout(() => {
      if (Date.now() - handle.openedAt >= IMPLICIT_MAX_AGE_MS) {
        this._closeImplicit(handle.run.runId, "max_age");
      } else if (handle.run._busy()) {
        // A request or stream still in flight is not idle: closing under it
        // would attach its response to a run that already ended.
        this._armIdle(handle);
      } else {
        this._closeImplicit(handle.run.runId, "idle");
      }
    }, Math.min(this._implicitIdleMs, untilCap || this._implicitIdleMs));
    // Never keep the process alive just to close a guessed run; exit closes it.
    if (typeof handle.timer.unref === "function") handle.timer.unref();
  }

  private _closeImplicit(runId: string, exitReason: string, err?: unknown): boolean {
    const handle = this._implicitOpen.get(runId);
    if (!handle) return false;
    this._implicitOpen.delete(runId);
    if (handle.timer !== null) clearTimeout(handle.timer);
    if (err === undefined) handle.run._setExitReasonIfUnset(exitReason);
    handle.finish(err);
    return true;
  }

  /** Close every implicit run this client has open. @internal */
  _closeImplicitRuns(exitReason: string, err?: unknown): number {
    let n = 0;
    for (const runId of [...this._implicitOpen.keys()]) {
      if (this._closeImplicit(runId, exitReason, err)) n += 1;
    }
    // Entry runs still open at exit (a stream never consumed or aborted).
    for (const [runId, finish] of [...this._entryOpen]) {
      this._entryOpen.delete(runId);
      finish(err);
      n += 1;
    }
    return n;
  }

  /** How many implicit runs are open. @internal */
  _implicitOpenCount(): number {
    return this._implicitOpen.size;
  }

  /** Turn an uncaught exception into run.errored. @internal */
  _recordCrash(err: unknown): number {
    if (typeof err === "object" && err !== null && _recordedErrors.has(err)) return 0;
    let n = this._closeImplicitRuns("crash", err);
    if (n === 0 && this._implicitRuns) {
      const { finish } = this._startRun(this._defaultAgentId || _scriptName(), {}, {
        openedBy: "uncaughtException",
        implicit: true,
      });
      finish(err);
      n = 1;
    }
    if (n > 0) {
      _markRecorded(err);
      // Node exits right after an uncaught exception without firing
      // beforeExit, and the drain timer is unref'd, so an async flush never
      // happens. Deliver what is buffered synchronously, when the emitter can
      // (DurableRetryEmitter writes it to its disk queue when it cannot send).
      const ship = this._emitter.shipSync;
      if (typeof ship === "function") {
        try { ship.call(this._emitter, this._buffer.drainAll()); } catch { /* crash path: never throw */ }
      }
    }
    return n;
  }

  // ── Policies ───────────────────────────────────────────────────────────────

  /**
   * Add a policy that is checked while runs execute. Throws PolicyConfigError
   * when it could never fire.
   *
   * @example
   * dt.addPolicy({
   *   name: "cap tool calls",
   *   condition: { trigger: "tool_call_count", operator: "gt", value: 20 },
   *   action: { type: "stop" },
   * });
   */
  addPolicy(opts: PolicyOptions): Policy {
    const policy = new Policy(opts);
    this._policies.engine.add(policy);
    return policy;
  }

  /** @internal */
  _policyHost(): PolicyHost { return this._policies; }

  /** Fetch the dashboard's policies for this agent when due. In the background:
   *  a run never waits for it, and starts on whatever is already loaded. */
  private _refreshPolicies(agentId: string): void {
    const base = this._ingestUrl?.replace("/v1/ingest", "");
    if (!base) return;
    void this._policies.engine.refresh(agentId, this._policySecret, () =>
      httpSuppression.run(true, async () => {
        const resp = await fetch(`${base}/v1/policies?agent_id=${encodeURIComponent(agentId)}`, {
          headers: {
            Accept: "application/json",
            ...(this._apiKey ? { Authorization: `Bearer ${this._apiKey}` } : {}),
          },
          signal: AbortSignal.timeout(3_000),
        });
        if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
        return resp.text();
      }));
  }

  // ── Tool wrapper ───────────────────────────────────────────────────────────

  /**
   * Wrap a function to auto-emit tool.called / tool.responded around each call.
   * No-op when called outside a dt.run() context — the function still runs.
   *
   * Policies are checked before the function runs: PolicyViolation or
   * ApprovalDenied means it did not run. Waiting for an approval needs an
   * `async` function; a synchronous one is refused when a policy gates it.
   *
   * @example
   * const search = dt.tool(webSearch);
   * const search = dt.tool(webSearch, "web_search");
   * const search = dt.tool(async (q: string) => fetchResults(q), "search");
   */
  // `any`: with `unknown`, a function with a typed parameter does not type-check.
  tool<T extends (...args: any[]) => unknown>(fn: T, name?: string): T {
    const toolName = name ?? fn.name ?? "tool";

    // Every emission goes through _safeEmit. Instrumentation wraps a function the
    // host application depends on: a tool argument JSON cannot serialise (an ORM
    // entity, an Express req/res, a DB client, a BigInt), or any other defect in
    // our own event path, must never turn a working call into a failed one. The
    // exceptions are the two errors a policy raises on purpose.
    const called = (run: DunetraceRun, args: Record<string, unknown>): void =>
      _safeEmit(() => { run._recordToolCall(toolName, args); }, "dt.tool");
    const succeeded = (run: DunetraceRun, t0: number, result: unknown): void =>
      _safeEmit(() => { run.toolResponded(toolName, true, _resultLength(result), Date.now() - t0, undefined, _resultText(result)); }, "dt.tool");
    const failed = (run: DunetraceRun, t0: number, err: unknown): void =>
      _safeEmit(() => { run.toolResponded(toolName, false, 0, Date.now() - t0, String(err)); }, "dt.tool");

    if (fn.constructor.name === "AsyncFunction") {
      const wrapper = async (...args: Parameters<T>): Promise<unknown> => {
        const run = _runStorage.getStore();
        if (!run) return fn(...args);
        const record = _argsRecord(fn, args);
        called(run, record);
        await run._awaitApproval(toolName, record);
        const t0 = Date.now();
        let result: unknown;
        try {
          result = await fn(...args);
        } catch (err) {
          failed(run, t0, err);
          throw err;
        }
        succeeded(run, t0, result);
        return result;
      };
      return wrapper as unknown as T;
    }
    const wrapper = (...args: Parameters<T>): unknown => {
      const run = _runStorage.getStore();
      if (!run) return fn(...args);
      const record = _argsRecord(fn, args);
      called(run, record);
      run._refuseIfGated(toolName, record);
      const t0 = Date.now();
      let result: unknown;
      try {
        result = fn(...args);
      } catch (err) {
        failed(run, t0, err);
        throw err;
      }
      // Not declared async, but it returned a promise: its outcome is not known yet.
      // Watch it from the side: the caller keeps the object the function returned.
      if (result instanceof Promise) {
        result.then(
          (value) => run._deferStop(() => succeeded(run, t0, value)),
          (err) => run._deferStop(() => failed(run, t0, err)),
        );
      } else {
        succeeded(run, t0, result);
      }
      return result;
    };
    return wrapper as unknown as T;
  }

  // ── Agent wrapper ──────────────────────────────────────────────────────────

  /**
   * Wrap an async function to automatically open and close a run context.
   * The first parameter is used as userInput.
   *
   * @example
   * const agent = dt.trace(myAgent, "my-agent", { model: "gpt-4o" });
   * const agent = dt.trace(myAgent); // agentId defaults to function name
   */
  trace<T extends (...args: unknown[]) => Promise<unknown>>(
    fn:       T,
    agentId?: string,
    opts:     Omit<RunOptions, "userInput"> = {},
  ): T {
    const _agentId = agentId ?? fn.name ?? "agent";
    const wrapper  = async (...args: Parameters<T>): Promise<unknown> => {
      const userInput = args[0] != null ? String(args[0]) : "";
      return this.run(_agentId, { ...opts, userInput }, async (run) => {
        const result = await fn(...args);
        run.finalAnswer();
        return result;
      });
    };
    return wrapper as unknown as T;
  }

  // ── Auto-instrumentation ───────────────────────────────────────────────────

  /**
   * Patch an OpenAI client so every chat.completions.create() call inside a
   * dt.run() context is tracked automatically — no manual llmCalled /
   * llmResponded calls needed. Mutates and returns the same client instance.
   * Streaming calls (stream: true) are not patched and must be tracked manually.
   *
   * @example
   * const openai = dt.wrapOpenAI(new OpenAI());
   */
  wrapOpenAI<T extends { chat: { completions: { create: (...args: unknown[]) => Promise<unknown> } } }>(client: T): T {
    return wrapOpenAIClient(client);
  }

  /**
   * Patch an Anthropic client so every messages.create() call inside a
   * dt.run() context is tracked automatically. Streaming calls are skipped.
   *
   * @example
   * const anthropic = dt.wrapAnthropic(new Anthropic());
   */
  wrapAnthropic<T extends { messages: { create: (...args: unknown[]) => Promise<unknown> } }>(client: T): T {
    return wrapAnthropicClient(client);
  }

  // ── Deploy markers ─────────────────────────────────────────────────────────

  /** Fire-and-forget deploy marker. Call from CI/CD or app startup. */
  markDeploy(agentId: string, version: string, meta: Record<string, unknown> = {}): void {
    if (!this._ingestUrl) {
      // Only reachable with a custom emitter and no endpoint. Say so rather
      // than drop the marker unannounced.
      process.stderr.write(
        `[dunetrace] markDeploy(${JSON.stringify(agentId)}) dropped — no ingest endpoint configured ` +
        "(this client was built with an emitter and no endpoint)\n",
      );
      return;
    }
    const base = this._ingestUrl.replace("/v1/ingest", "");
    const body = JSON.stringify({ api_key: this._apiKey, agent_id: agentId, version, meta });
    fetch(`${base}/v1/deploy`, {
      method:  "POST",
      headers: { "Content-Type": "application/json" },
      body,
    }).catch(err => {
      process.stderr.write(`[dunetrace] markDeploy failed: ${err}\n`);
    });
  }

  // ── Flush / shutdown ───────────────────────────────────────────────────────

  async flush(): Promise<void> {
    const batch = this._buffer.drainAll();
    if (batch.length > 0) await this._emitter.ship(batch);
  }

  async shutdown(timeoutMs = 5000): Promise<void> {
    if (this._drainTimer !== null) {
      clearInterval(this._drainTimer);
      this._drainTimer = null;
    }
    // Withdraw from the exit-flush registry: an explicit shutdown is the clean
    // path and must not be followed by a second flush at `beforeExit`.
    if (this._exitRef !== null) {
      _liveClients.delete(this._exitRef);
      _clientFinalizer?.unregister(this._exitRef);
      this._exitRef = null;
    }
    if (this._crashRef !== null) {
      _crashClients.delete(this._crashRef);
      this._crashRef = null;
    }
    // A stopped client never opens runs whose events nobody would drain.
    clearRunOpener(this);
    // Terminal events for runs the SDK opened on its own, before the buffer
    // drains, so they leave in the same flush.
    this._closeImplicitRuns("process_exit");
    const deadline = Date.now() + timeoutMs;
    while (this._buffer.length > 0 && Date.now() < deadline) {
      await this.flush();
    }
    // Push any spans still sitting in the OTel batch processor, within
    // whatever is left of the caller's deadline. The pipeline itself stays up
    // (another client may share it); otel.shutdown() tears it down. A no-op
    // when export is off.
    await otel.forceFlush(Math.max(0, deadline - Date.now()));
  }

  // ── Internal ───────────────────────────────────────────────────────────────

  _emit(event: AgentEvent): void {
    // Non-throwing end to end, like the Python client's _emit. Everything below
    // runs inside the customer's agent process; a defect here costs an event,
    // never the call that produced it.
    try {
      // audit Finding 14: stamp a stable id once, at buffer entry, so a retry of
      // the same buffered event ships the same id and the ingest side dedups it.
      if (!event.event_id) event.event_id = randomUUID();
      // Activity on an implicit run pushes its idle deadline out.
      const implicit = this._implicitOpen.get(event.run_id);
      if (implicit && event.event_type !== "run.completed" && event.event_type !== "run.errored") {
        if (implicit.run.getEvents().length >= IMPLICIT_MAX_EVENTS) {
          queueMicrotask(() => { this._closeImplicit(implicit.run.runId, "max_events"); });
        } else {
          this._armIdle(implicit);
        }
      }
      if (this._emitJson) this._writeJsonLine(event);
      // Fan out to the optional OTel exporter. It never throws (see handle()), but
      // guard anyway so a sink defect can't break the agent's own event path.
      if (this._exporter) {
        try {
          this._exporter.handle(event);
        } catch (err) {
          process.stderr.write(`[dunetrace] exporter failed: ${err}\n`);
        }
      }
      // Run-aware shedding: a full buffer drops the OLDEST WHOLE RUN, never the
      // event that happened to arrive next — which used to include run terminals.
      this._buffer.push(event);
    } catch (err) {
      process.stderr.write(`[dunetrace] failed to emit ${event?.event_type}: ${err}\n`);
    }
  }

  /** Cap + redaction settings, read once per run by DunetraceRun. */
  _redactionSettings(): RedactionSettings {
    return this._redaction;
  }

  /**
   * Stamp `dropped_events` onto a run.completed / run.errored payload.
   *
   * Reserving the terminal's slot *first* means any shedding needed to fit it is
   * already reflected in the count. The key is omitted when nothing was dropped,
   * so a healthy run's wire format is unchanged. The detector reads it into
   * RunState.dropped_events and holds the run's signals in shadow. Never throws
   * — a failure here costs the marker, not the event.
   */
  private _terminalPayload(runId: string, payload: Record<string, unknown>): Record<string, unknown> {
    let dropped = 0;
    try {
      dropped = this._buffer.reserveTerminal(runId);
    } catch {
      dropped = 0;
    }
    if (dropped > 0) payload["dropped_events"] = dropped;
    return payload;
  }

  /**
   * Ship whatever is buffered, from the module's `beforeExit` listener.
   *
   * Fire-and-forget on purpose: `beforeExit` cannot be awaited, but the promise
   * started here is itself pending work, so Node keeps the loop alive until it
   * settles and then fires `beforeExit` again. The second pass finds an empty
   * buffer, schedules nothing, and the process exits — no busy loop, and no
   * delay beyond the one in-flight request. A failed ship is swallowed: the
   * events are already out of the buffer, and there is no one left to tell.
   *
   * @internal — public only because the module-level listener calls it.
   */
  _flushBeforeExit(): Promise<void> {
    if (this._exitFlushing) return Promise.resolve();
    // Terminal events for runs this client opened on its own go out in the
    // same flush.
    this._closeImplicitRuns("process_exit");
    // The OTel batch processor has no exit hook of its own, so a short-lived
    // process would otherwise leave its last spans in the queue. Concurrent
    // callers (one per client) share the flush in flight; it never rejects and
    // is bounded, so a silent collector cannot hold the exit.
    const spans = otel.flushForExit();
    if (this._buffer.length === 0 && spans === null) return Promise.resolve();
    this._exitFlushing = true;
    return Promise.all([this.flush().catch(() => {}), spans])
      .then(() => undefined)
      .finally(() => { this._exitFlushing = false; });
  }

  private _drain(): void {
    // The emitter owns delivery, so this does not depend on _ingestUrl: a
    // client built with a custom emitter and no endpoint still drains to it
    // (flush() never checked either).
    const batch = this._buffer.drain(100);
    if (batch.length === 0) {
      this._retryPending();
      return;
    }
    // Nothing awaits this, and it runs from a timer in the customer's
    // process: a custom emitter that throws instead of rejecting, or returns
    // something that is not a promise, must cost the batch, not the agent.
    try {
      Promise.resolve(this._emitter.ship(batch)).catch(() => {});
    } catch {
      /* the emitter broke its never-throw contract; the batch is lost */
    }
  }

  /**
   * Nothing new to send: give the emitter its turn at anything it holds for
   * retry (DurableRetryEmitter's disk queue), so a backlog that comes due
   * while the agent is idle is delivered without waiting for the next event.
   * The emitter keeps its own retry cadence; this only offers it the chance.
   * Never two at once: a tick that finds a call still in flight skips, rather
   * than stacking one every flush interval behind a slow backend.
   */
  private _retryPending(): void {
    if (this._retrying) return;
    const retry = this._emitter.retryPending;
    if (typeof retry !== "function") return;
    this._retrying = true;
    const done = (): void => { this._retrying = false; };
    try {
      Promise.resolve(retry.call(this._emitter)).then(done, done);
    } catch {
      done();
    }
  }

  private _writeJsonLine(event: AgentEvent): void {
    const ts   = new Date(event.timestamp * 1000).toISOString();
    const line = JSON.stringify({
      ts,
      level:         "info",
      logger:        "dunetrace",
      event_type:    event.event_type,
      agent_id:      event.agent_id,
      run_id:        event.run_id,
      agent_version: event.agent_version,
      step_index:    event.step_index,
      payload:       event.payload,
    });
    process.stdout.write(line + "\n");
  }
}

/** Arguments by parameter name, read from the function's source where it can be. */
function _argsRecord(fn: (...args: unknown[]) => unknown, args: unknown[]): Record<string, unknown> {
  const only = args.length === 1 ? args[0] : undefined;
  try {
    const src = fn.toString();
    const params = /^(?:async\s+)?([\w$]+)\s*=>/.exec(src)?.[1] ?? /^[^(]*\(([^)]*)\)/.exec(src)?.[1];
    if (params !== undefined && /^\s*\{/.test(params) && typeof only === "object" && only !== null) {
      return { ...only }; // ({ amount, to }) => ...: the object is the arguments
    }
    if (params !== undefined && !/[{[]/.test(params)) {
      const names = params.split(",").map(s => s.trim().replace(/\s*=.*$/, "").replace(/^\.\.\./, ""));
      const result: Record<string, unknown> = {};
      names.forEach((name, i) => { if (name) result[name] = args[i]; });
      return result;
    }
  } catch {
    // fall through to positional names
  }
  return Object.fromEntries(args.map((v, i) => [`arg${i}`, v]));
}
