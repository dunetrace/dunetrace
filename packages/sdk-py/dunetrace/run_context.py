"""
The object returned by `dt.run(...)`. Provides emit helpers like tool_called
and llm_called, and builds up a RunState for local detection.
"""

from __future__ import annotations

import asyncio
import datetime
import json
import os
import time
import uuid
import weakref
from typing import TYPE_CHECKING, Any, Callable, Dict, Optional, Tuple

from dunetrace.models import (
    AgentEvent,
    EventType,
    ExternalSignal,
    LlmCall,
    MemoryEvent,
    RetrievalResult,
    RunState,
    ToolCall,
)
import logging
from dunetrace.detector_config import DetectorConfigStore
from dunetrace.policies import (
    ApprovalDenied,
    EvaluationContext,
    PolicyEvaluationRecord,
    PolicyViolation,
    build_metrics,
    build_reason,
    compute_run_cost,
    eval_logger,
)
from dunetrace.redaction import (
    DEFAULT_MAX_FIELD_CHARS,
    _safe_str,
    cap_text,
    put_capped,
    redact_dict,
    serialize_capped,
)

logger = logging.getLogger("dunetrace.run")

# A customer redact hook that raises is logged at WARNING exactly once per
# process, then at DEBUG — the hook fires on every tool call, and one bad
# hook must not turn an agent's logs into a wall of tracebacks.
_redact_hook_warned = False

# A hook object whose class lives in unittest.mock is a test double standing
# in for the client, not a redaction hook: it is callable and answers every
# attribute, which is exactly what makes a MagicMock() client look configured.
_MOCK_MODULE = "unittest.mock"


def _read_redaction_settings(client: Any) -> Tuple[int, Optional[Callable[[dict], dict]], Any]:
    """``(max_field_chars, redact_hook, compiled_denylist)`` off the client.

    ``Dunetrace.__init__`` sets all three as plain attributes, but a RunContext
    must also work on any duck-typed client — the framework callback handlers
    are unit-tested with ``MagicMock()`` clients, which answer *every*
    attribute lookup, so ``getattr(client, name, default)`` never falls back.
    Each value is therefore type-checked and anything that is not the real
    thing reads as "unconfigured": the documented default cap, no hook, the
    built-in denylist. Read once per run, never on the hot path.
    """
    raw_max = getattr(client, "_max_field_chars", None)
    max_chars = (
        raw_max
        if isinstance(raw_max, int) and not isinstance(raw_max, bool) and raw_max >= 0
        else DEFAULT_MAX_FIELD_CHARS
    )
    hook = getattr(client, "_redact_hook", None)
    if not callable(hook) or type(hook).__module__ == _MOCK_MODULE:
        hook = None
    denylist = getattr(client, "_redact_denylist", None)
    if not (
        isinstance(denylist, tuple)
        and len(denylist) == 2
        and isinstance(denylist[0], frozenset)
        and isinstance(denylist[1], tuple)
    ):
        denylist = None
    return max_chars, hook, denylist


def _apply_redaction(hook: Optional[Callable[[dict], dict]], denylist: Any, args: dict) -> dict:
    """Customer hook first, then the built-in denylist. Never raises.

    The hook gets a shallow copy and is expected to return a new dict; if it
    raises, or returns something that is not a dict, its output is discarded
    and the *original* args continue into the denylist step — the built-in
    protection still applies, and the agent is never blocked by its own
    redaction code. The hook is retried on every call rather than disabled
    after one failure: a hook that chokes on one odd payload still protects
    every other one.
    """
    global _redact_hook_warned
    if hook is not None:
        try:
            out = hook(dict(args))
            if isinstance(out, dict):
                args = out
            else:
                raise TypeError(f"redact hook returned {type(out).__name__}, expected dict")
        except Exception as exc:
            logger.log(
                logging.DEBUG if _redact_hook_warned else logging.WARNING,
                "Dunetrace: redact hook failed (%s: %s); shipping args with the built-in "
                "denylist only. This is logged once at WARNING, then at DEBUG.",
                type(exc).__name__,
                exc,
            )
            _redact_hook_warned = True
    return redact_dict(args, denylist)


def _serialize_args(
    hook: Optional[Callable[[dict], dict]],
    denylist: Any,
    args: Any,
    max_chars: Optional[int],
) -> Tuple[str, bool, int]:
    """``(text, truncated, original_length)`` for a tool_called / approval
    ``args`` value. A dict goes through the hook and the denylist and is then
    JSON-serialised; a list or tuple skips the (dict-typed) hook but is still
    denylist-walked and JSON-serialised; anything else is ``str()``-ed and
    capped as-is (a handoff adapter passes a bare string, and that string must
    land on the wire unchanged). ``None`` is the empty-args ``"{}"``."""
    if isinstance(args, dict):
        return serialize_capped(_apply_redaction(hook, denylist, args), max_chars)
    if isinstance(args, (list, tuple)):
        return serialize_capped(redact_dict(args, denylist), max_chars)
    if args is None:
        return "{}", False, 2
    return cap_text(args, max_chars)


def _args_fields(args_repr: str, truncated: bool, length: int) -> Dict[str, Any]:
    """The args part of a tool.called payload."""
    fields: Dict[str, Any] = {"args": args_repr}
    if truncated:
        fields["args_truncated"] = True
        fields["args_original_length"] = length
        # Same number under the key the shared run_builder already reads
        # for the OTLP path (ToolCall.args_length), so server-side
        # OVERSIZED_TOOL_ARGUMENTS keeps working on SDK runs without a
        # builder change. Only present when truncated, like the markers.
        fields["args_length"] = length
    return fields


def tool_args_fields(client: Any, args: Any) -> Dict[str, Any]:
    """What ``run.tool_called`` would send for ``args``: redacted, JSON, capped.
    For integrations that ship tool.called themselves. A string holding a JSON
    object is redacted as that object, not passed through as text."""
    if isinstance(args, str):
        try:
            parsed = json.loads(args)
        except ValueError:
            parsed = None
        if isinstance(parsed, (dict, list)):
            args = parsed
    max_chars, hook, denylist = _read_redaction_settings(client)
    return _args_fields(*_serialize_args(hook, denylist, args, max_chars))


_INF = float("inf")


def _coerce_meta(meta: dict, denylist: Any, max_chars: Optional[int]) -> dict:
    """JSON-safe, redacted, capped copy of an ``external_signal`` ``**meta``.

    ``external_signal(**meta)`` takes whatever the caller has to hand — a
    ``requests.Response``, a ``datetime``, an ORM row, a numpy scalar — and
    those values used to land verbatim in the event payload. The first thing
    to look at them was the drain thread's ``json.dumps``, which is the wrong
    place to find out: one ``TypeError`` there killed the ``dunetrace-drain``
    thread outright and every later event buffered forever, with nothing in
    the log but a raw ``threading.excepthook`` traceback.

    JSON scalars pass through unchanged, so the documented usage is
    byte-identical on the wire. Everything else goes through the same capped
    JSON serialisation the tool-args path uses. ``NaN``/``Infinity`` are
    stringified: ``json.dumps`` emits them happily but they are not valid
    JSON, so a strict server-side parser rejects the batch. Never raises.
    """
    if not meta:
        return {}
    try:
        source = redact_dict(meta, denylist)
        if not isinstance(source, dict):  # pragma: no cover - redact_dict contract
            source = meta
        out: dict = {}
        for key, value in source.items():
            name = key if isinstance(key, str) else _safe_str(key)
            if value is None or isinstance(value, (bool, int)):
                out[name] = value
            elif isinstance(value, float):
                # NaN/inf have no JSON spelling; str() keeps the information.
                out[name] = value if value == value and -_INF < value < _INF else _safe_str(value)
            elif isinstance(value, str):
                out[name] = cap_text(value, max_chars)[0]
            else:
                out[name] = serialize_capped(value, max_chars)[0]
        return out
    except Exception:
        logger.debug("Dunetrace: external_signal meta coercion failed", exc_info=True)
        return {}


# Valid values for the voice hooks — validated at the call site so an invalid
# state string never reaches the events table (where a voice-pack detector
# would silently never match it).
_VAD_TYPES = frozenset({"speech_start", "speech_end", "silence", "barge_in"})
_TURN_TAKING_ACTIONS = frozenset({"agent_speaking", "user_speaking", "both_speaking", "neither"})
# Where content written to agent memory came from (Capability 1). Optional on
# memory_written, but strongly encouraged: MEMORY_POISONING weighs injection risk
# higher for retrieval/tool_output/external sources than for user-set preferences.
_MEMORY_SOURCES = frozenset(
    {"user_input", "retrieval", "tool_output", "llm_output", "agent_reasoning", "external"}
)


def _omit_llm_output_text() -> bool:
    """True when DUNETRACE_OMIT_LLM_OUTPUT_TEXT opts out of transmitting raw LLM
    output text (bandwidth-sensitive deployments). Read per-call so it can be
    toggled at runtime/in tests; the check is a cheap env lookup off the hot path."""
    return os.environ.get("DUNETRACE_OMIT_LLM_OUTPUT_TEXT", "").lower() in ("1", "true", "yes")


if TYPE_CHECKING:
    from dunetrace.client import Dunetrace

# ── Dry-run verdict helpers ───────────────────────────────────────────────────


def _matched_branch(trigger: str, conditions: list) -> str:
    """A short label for what carried the match, for the verdict record.

    Reading a verdict later, "would have stopped the run" is only useful next
    to "because of what". The flat trigger and the expression comparisons are
    the two halves a condition can match on, so the label names whichever were
    present rather than reproducing the whole condition.
    """
    passed = [c.get("field_path") for c in conditions if c.get("result") and c.get("field_path")]
    if trigger and trigger != "expression" and passed:
        return f"{trigger} + " + " + ".join(passed)
    if passed:
        return " + ".join(passed)
    return trigger or "expression"


class RunContext:
    """Thin wrapper around a single agent run."""

    def __init__(
        self,
        client: "Dunetrace",
        agent_id: str,
        agent_version: str,
        available_tools: list,
        input_text: str,
        system_prompt: str = "",
        parent_run_id: Optional[str] = None,
        run_id: Optional[str] = None,
        trace_id: Optional[str] = None,
        conversation_id: Optional[str] = None,
    ) -> None:
        self._client = client
        # Content caps and redaction, resolved once here (with type guards, so
        # a duck-typed or mock client reads as unconfigured) and read by every
        # emit hook below — see _read_redaction_settings.
        self._max_field_chars, self._redact_hook, self._redact_denylist = _read_redaction_settings(
            client
        )
        self.run_id = run_id or str(uuid.uuid4())
        self.agent_id = agent_id
        self.agent_version = agent_version
        self.step = 0
        self.exit_reason: Optional[str] = None
        # True for a run the SDK opened on its own (see dunetrace.implicit).
        # _closed flips once a run the SDK closes for the caller (an implicit
        # run, a lazily opened request run) has emitted its terminal event, so
        # a context variable still pointing at it reads as "no run".
        self.implicit: bool = False
        self._closed: bool = False
        self._parent_run_id = parent_run_id
        # Correlation key for external evaluation integrations (Langfuse/
        # LangSmith/Braintrust) — not folded into agent_version's hash like
        # system_prompt is, since it identifies this run to an external
        # system rather than describing the agent's own identity/config.
        self._trace_id = trace_id
        # Groups this run with others from the same end-user interaction
        # (Phase 3.1 conversation modeling) — same non-identity rationale as
        # trace_id, threaded onto every event the same way.
        self._conversation_id = conversation_id

        # OTel correlation ids for this run, set by the client when OTel export
        # is active (deterministic from run_id, W3C hex format). None when OTel
        # is off. Distinct from self._trace_id above, which is the external
        # evaluation trace id (Langfuse/LangSmith), not the OTel trace id.
        self.otel_trace_id: Optional[str] = None
        self.otel_span_id: Optional[str] = None

        self.state = RunState(
            run_id=self.run_id,
            agent_id=agent_id,
            agent_version=agent_version,
            available_tools=available_tools,
            input_text=input_text,
            system_prompt=system_prompt or None,
        )

        # Streamed LLM calls whose response hasn't been reported yet. A stream is
        # only finished when the caller drains, closes or context-exits it, and a
        # caller that just breaks out of the loop does none of those — a real
        # iterator gets no signal from `break`. Without this the event would slip
        # out at garbage-collection time, i.e. after run.completed. Weak refs so
        # holding the list never keeps a stream (or its buffers) alive.
        self._open_streams: list = []

        # Policy enforcement state
        self.model_override: str | None = None  # set by switch_model action
        self.prompt_additions: list = []  # appended by inject_prompt action
        self._inject_prompt_fired = False  # audit Finding 25: unread-advisory check
        # Voice-agent policy outputs (Phase 1.3) — same read contract as
        # model_override: a policy sets these, the voice agent's own loop reads
        # them between turns and acts. Dunetrace never touches the audio
        # pipeline itself.
        self.stop_tts: bool = False  # set by stop_current_tts action
        self.escalate_to_human: bool = False  # set by escalate_to_human action
        self.escalation_reason: str | None = None  # from escalate_to_human params.reason
        self.recovery_prompt: str | None = None  # set by inject_recovery_prompt (last-wins)
        self.response_pace: str | None = None  # set by slow_response_pace action (last-wins)
        self._triggered_policies: set = set()  # policy keys fired in this run
        # Set by an integration whose framework swallows a hook's exceptions
        # (CrewAI): the stop that could not be raised where it fired. dt.run()
        # raises it in place of whatever error the framework ends the run with.
        self._stopped_by: Optional[PolicyViolation] = None
        # Set by an integration that reports tool calls itself (OpenAI Agents):
        # returns True when the tool call being made right now is one it has
        # already reported. The call still counts here and still meets every
        # policy; only the duplicate event is not sent.
        self._already_reported: Optional[Callable[[str], bool]] = None
        # Same idea for an integration that ships whole event types itself
        # (Hermes): those are recorded and policy-checked here, never sent.
        self._reported_types: frozenset = frozenset()
        self._reported_calls: set = set()  # id() of the ToolCalls that applied to

        # Detector result cache — signal-trigger policies reuse this within a step
        # so detectors don't run twice for (llm_called, llm_responded) at the same step.
        self._detector_cache_step: int = -1
        # Failure types the active signal policies name; None = run everything.
        self._needed_signal_types: Optional[set] = None
        self._detector_cache_signals: list = []
        # The detector subset the signal pass runs, cached per (policy engine
        # generation, detector-config store generation): the store's list for
        # this agent (server thresholds, packs) filtered to what the active
        # signal policies name. Regenerated when either generation moves.
        self._policy_detectors: Optional[list] = None
        self._policy_detectors_key: tuple = (-1, -1)
        # Store generation whose baselines were last copied onto self.state.
        self._baselines_generation: int = -1

        # Cached per engine generation: whether any active policy uses trigger="signal".
        # Invalidated when the engine reloads (remote refresh) or add_policy() is called
        # so long-running agents pick up newly added signal-trigger policies.
        self._needs_signal: bool | None = None
        self._needs_signal_generation: int = -1

        # Running totals kept in sync with state — makes build_metrics O(1) for these fields.
        self._error_count: int = 0
        self._cost_usd: float = 0.0

        # Snapshotted once at run start; run.duration_ms in an EvaluationContext is
        # computed from this at context-build time (never read on the eval hot path,
        # keeping evaluation itself clock-free / deterministic).
        self._started_monotonic: float = time.monotonic()

        # Index this run on the client so the terminal event can flush any
        # stream the caller abandoned (see Dunetrace._flush_run_streams).
        # Guarded: RunContext is routinely constructed against a duck-typed
        # client in tests and framework adapters, which has only _emit.
        register = getattr(client, "_register_run", None)
        if callable(register):
            try:
                register(self)
            except Exception:  # pragma: no cover - defensive
                logger.debug("Dunetrace: run context registration failed", exc_info=True)

        # Here rather than in dt.run(), so a run an integration builds for itself
        # is governed by the dashboard's policies as well. getattr: a RunContext
        # must also work on a duck-typed client.
        refresh = getattr(client, "_refresh_remote_config", None)
        if callable(refresh):
            refresh(agent_id, agent_version)

    # ── Content caps ─────────────────────────────────────────────────────────

    def _max_chars(self) -> int:
        """Per-field character cap, resolved from the client in __init__."""
        return self._max_field_chars

    def _serialize_args(self, args: Any) -> Tuple[str, bool, int]:
        """Redact + serialise + cap a tool/approval ``args`` value with this
        run's settings — see the module-level ``_serialize_args``."""
        return _serialize_args(
            self._redact_hook, self._redact_denylist, args, self._max_field_chars
        )

    # ── Streamed calls ────────────────────────────────────────────────────────

    def _register_stream(self, stream) -> None:
        """Called by auto-instrumentation's _StreamProxy on construction."""
        try:
            self._open_streams.append(weakref.ref(stream))
        except TypeError:  # pragma: no cover - not weak-referenceable
            pass

    def _flush_open_streams(self) -> None:
        """Report any stream the caller never finished, while the run is still
        open. Idempotent per stream (the proxy latches its own emit), so a stream
        that was properly drained costs one dead weakref and nothing else."""
        pending, self._open_streams = self._open_streams, []
        for ref in pending:
            stream = ref()
            if stream is None:
                continue
            try:
                # error_path: an abandoned stream must not turn a policy stop
                # into an exception raised from the run's own teardown.
                stream._emit(error_path=True)
            except Exception:
                logger.debug("Dunetrace: failed to finalize open stream", exc_info=True)

    # ── LLM hooks ─────────────────────────────────────────────────────────────

    def llm_called(
        self,
        model: str,
        prompt_tokens: int = 0,
        provider: Optional[str] = None,
        prompt_tokens_estimated: bool = False,
    ) -> None:
        # Index of this call within the run, which is exactly the correlation id
        # the response needs — see LlmCall.call_id.
        call_id = len(self.state.llm_calls)
        self.state.llm_calls.append(
            LlmCall(
                model=model,
                prompt_tokens=prompt_tokens,
                finish_reason=None,
                latency_ms=None,
                step_index=self.step,
                timestamp=time.time(),
                provider=provider,
                call_id=call_id,
                prompt_tokens_estimated=prompt_tokens_estimated,
            )
        )
        payload: dict = {
            "model": model,
            "prompt_tokens": prompt_tokens,
            "call_id": call_id,
        }
        # Omitted when unknown rather than sent as null, so the wire format is
        # byte-identical to before for every manual caller.
        if provider:
            payload["provider"] = provider
        # Same discipline: only present when True. A manual caller passing an
        # exact count emits exactly the bytes it always did, and absence reads
        # as "not an estimate", which is the correct default for hand-written
        # instrumentation supplying a real figure.
        if prompt_tokens_estimated:
            payload["prompt_tokens_estimated"] = True
        self._emit(EventType.LLM_CALLED, payload)

    def llm_responded(
        self,
        completion_tokens: int = 0,
        reasoning_tokens: int = 0,
        latency_ms: int = 0,
        finish_reason: Optional[str] = "stop",
        output: Optional[str] = "",
        output_length: Optional[int] = None,
        prompt_tokens: int = 0,
        error: Optional[str] = None,
        call_index: Optional[int] = None,
        instrumentation_degraded: Optional[str] = None,
    ) -> None:
        # output_length defaults to the length of `output`, as the TypeScript
        # SDK's does. A fixed default of 0 meant every manual caller that
        # passed the text but not its length reported an empty response, and
        # EMPTY_LLM_RESPONSE (plus FIRST_STEP_FAILURE on step one) fired on a
        # real answer. Pass output_length explicitly when the text is omitted
        # or truncated but the size is known.
        if output_length is None:
            output_length = len(output) if isinstance(output, str) else 0
        # Back-fill the LlmCall this response belongs to with response data.
        # prompt_tokens is optional — pass it when the count is only known after
        # the call (e.g. taken from the API response), overriding the estimate
        # given to llm_called().
        #
        # call_index names that call explicitly. The default (None) keeps the
        # historical "most recent call" behaviour, which is correct whenever
        # llm_called and llm_responded are adjacent — every manual caller and
        # every non-streaming patcher. A *streamed* call breaks that adjacency:
        # the response isn't known until the caller drains the stream, which may
        # happen after other LLM calls have started, so _StreamProxy records the
        # index at construction and passes it here. Without it the stream would
        # back-fill whichever call happened to be last at drain time, clobbering
        # that call's tokens, output and cost and leaving its own call unfinished.
        lc = None
        if self.state.llm_calls:
            if call_index is None:
                lc = self.state.llm_calls[-1]
            elif 0 <= call_index < len(self.state.llm_calls):
                lc = self.state.llm_calls[call_index]
            # An out-of-range index means llm_called never landed (its emit was
            # swallowed). Skip the back-fill rather than corrupt a different call.
        if lc is not None:
            lc.finish_reason = finish_reason
            lc.latency_ms = latency_ms
            lc.output_length = output_length
            lc.completion_tokens = completion_tokens or None
            lc.reasoning_tokens = reasoning_tokens or None
            # Typed access to the output text. Stored on the struct even when
            # transmission is opted out below — it's already in-process here, so
            # local runtime detectors keep full fidelity at zero bandwidth cost.
            # Capped to the same length the wire carries: local and server-side
            # detectors must read the same text, and output_length above still
            # holds the real size for anything that needs it.
            lc.output_text = (
                cap_text(output, self._max_chars())[0] if isinstance(output, str) else output
            ) or None
            if prompt_tokens:
                lc.prompt_tokens = prompt_tokens
                # An exact figure from the provider's usage block supersedes the
                # chars//4 estimate llm_called wrote, so the call is no longer
                # estimated. Only flipped on a truthy value — a response without
                # usage leaves both the estimate and this flag standing.
                lc.prompt_tokens_estimated = False
            if instrumentation_degraded:
                lc.instrumentation_degraded = instrumentation_degraded
            self._cost_usd += compute_run_cost([lc])
        payload: dict = {
            "completion_tokens": completion_tokens,
            "latency_ms": latency_ms,
            "output_length": output_length,
        }
        # finish_reason is OMITTED, not nulled, when the response shape could not
        # be read — the same discipline the provider/prompt_tokens fields already
        # follow, and the reason `null` is never on this wire. Absence reads as
        # "we do not know", which is exactly the claim being made; sending "stop"
        # instead was the bug (a fabricated ("", "stop") pair is EMPTY_LLM_RESPONSE's
        # literal trigger). Every consumer reads this with .get(), so absence and
        # explicit null are equivalent to all of them — verified across
        # run_builder, replay, the OTel exporter and the framework integrations.
        if finish_reason is not None:
            payload["finish_reason"] = finish_reason
        # Transmit the output text by default; omit it (bandwidth) when
        # DUNETRACE_OMIT_LLM_OUTPUT_TEXT is set. output_length is always sent, so
        # size-based detectors work either way. Also omitted when None, which
        # means unreadable rather than empty — distinguishable downstream because
        # a degraded call additionally carries instrumentation_degraded, while an
        # env-var omission does not.
        if output is not None and not _omit_llm_output_text():
            put_capped(payload, "output", output, self._max_chars())
        # Echoed so the server-side builders can pair this response with its call
        # by identity rather than by arrival order. Omitted (not null) when there
        # is no call to name, keeping the wire format unchanged for that case.
        if lc is not None and lc.call_id is not None:
            payload["call_id"] = lc.call_id
        if prompt_tokens:
            payload["prompt_tokens"] = prompt_tokens
        if reasoning_tokens:
            payload["reasoning_tokens"] = reasoning_tokens
        if error:
            payload["error"] = error
        # Additive, and absent on every healthy call — so a correctly
        # instrumented run's events are byte-identical to before.
        if instrumentation_degraded:
            payload["instrumentation_degraded"] = instrumentation_degraded
        self._emit(EventType.LLM_RESPONDED, payload, advance=False)

    # ── Tool hooks ────────────────────────────────────────────────────────────

    def tool_called(
        self,
        tool_name: str,
        args: Optional[Dict[str, Any]] = None,
        *,
        _enforce_approval: bool = True,
        _input_wrapper: bool = False,
    ) -> None:
        # What leaves the process — and what the in-path detectors read off
        # ToolCall.args — is the redacted, capped serialisation, never the raw
        # dict. Policy evaluation below still sees the raw ``args`` (a policy
        # gating on args.amount needs the real value), but that never ships.
        if _input_wrapper and isinstance(args, dict):
            # LangChain's wrapper is needed by redaction hooks and args.input policies.
            recorded = _apply_redaction(self._redact_hook, self._redact_denylist, args)
            args_repr, args_truncated, args_len = _serialize_args(
                None, self._redact_denylist, recorded.get("input", {}), self._max_chars()
            )
        else:
            args_repr, args_truncated, args_len = self._serialize_args(args)
        self.state.tool_calls.append(
            ToolCall(
                tool_name=tool_name,
                args=args_repr,
                step_index=self.step,
                timestamp=time.time(),
                # Pre-truncation length, so OVERSIZED_TOOL_ARGUMENTS can still
                # fire in-path on a payload the cap has shortened below its
                # threshold. None when nothing was cut: len(args) is exact.
                args_length=args_len if args_truncated else None,
            )
        )
        payload: Dict[str, Any] = {
            "tool_name": tool_name,
            **_args_fields(args_repr, args_truncated, args_len),
        }
        reported = self._already_reported is not None and self._already_reported(tool_name)
        if reported:
            self._reported_calls.add(id(self.state.tool_calls[-1]))
        self._emit(EventType.TOOL_CALLED, payload, send=not reported)
        # Human-in-the-loop gate (Capability 2, Phase 2.5): if a
        # require_approval policy matches this tool, block synchronously until a
        # human decides (raises ApprovalDenied on deny/timeout). Suppressed only
        # by the @dt.tool ASYNC wrapper, which instead awaits the async gate so
        # it doesn't block the event loop — see client.py. Sync callers (manual
        # dt.run() code, the sync @dt.tool wrapper) get the blocking gate here.
        if _enforce_approval:
            match_args: Any = args
            if _input_wrapper and isinstance(args, dict) and isinstance(args.get("input"), dict):
                # LangChain nests the real arguments under "input", so a policy
                # written as args.amount (the form every other path uses, and
                # the one the docs show) matched nothing and silently never
                # gated. Expose both; the wrapper key wins a name clash so an
                # existing args.input policy keeps its meaning.
                match_args = {**args["input"], **args}
            self._enforce_tool_approval_sync(tool_name, args, match_args=match_args)

    def tool_responded(
        self,
        tool_name: str,
        success: bool = True,
        output_length: Optional[int] = None,
        latency_ms: int = 0,
        error: Optional[str] = None,
        output: str = "",
    ) -> None:
        error_text = error if (not success and error) else None
        if output_length is None:
            computed_length = len(output) if output else 0
        else:
            computed_length = output_length
        # output_length above is the REAL length; only the text is capped.
        payload: dict = {
            "tool_name": tool_name,
            "success": success,
            "output_length": computed_length,
            "latency_ms": latency_ms,
        }
        capped_output = put_capped(payload, "output", output, self._max_chars())
        if error_text:
            error_text = put_capped(payload, "error", error_text, self._max_chars())
        # Back-fill success, error, and output on the most recent matching ToolCall.
        # _error_count increments only when a ToolCall is actually found and back-filled
        # so the running total stays in sync with the full-scan baseline in build_metrics.
        send = True
        for tc in reversed(self.state.tool_calls):
            if tc.tool_name == tool_name and tc.success is None:
                send = id(tc) not in self._reported_calls
                tc.success = success
                tc.error = error_text
                tc.output_length = computed_length
                tc.output = capped_output or None
                if not success:
                    self._error_count += 1
                break
        self._emit(EventType.TOOL_RESPONDED, payload, advance=False, send=send)

    # ── Retrieval hooks (RAG) ─────────────────────────────────────────────────

    def retrieval_called(self, index_name: str, query: str = "") -> None:
        payload: Dict[str, Any] = {"index_name": index_name}
        put_capped(payload, "query", query, self._max_chars())
        self._emit(EventType.RETRIEVAL_CALLED, payload)

    def retrieval_responded(
        self,
        index_name: str,
        result_count: int,
        top_score: Optional[float] = None,
        latency_ms: int = 0,
        content: str = "",
    ) -> None:
        payload: Dict[str, Any] = {
            "index_name": index_name,
            "result_count": result_count,
            "top_score": top_score,
            "latency_ms": latency_ms,
        }
        capped_content = put_capped(payload, "content", content, self._max_chars())
        self.state.retrievals.append(
            RetrievalResult(
                index_name=index_name,
                result_count=result_count,
                top_score=top_score,
                step_index=self.step,
                content=capped_content or None,
            )
        )
        self._emit(EventType.RETRIEVAL_RESPONDED, payload, advance=False)

    # ── Voice hooks (detector pack "voice") ───────────────────────────────────
    #
    # advance semantics mirror the non-voice hooks above: a turn-initiating
    # event advances the step counter (like tool_called / llm_called), while
    # completion and high-frequency annotation events do not (like
    # tool_responded / external_signal). This keeps a normal voice turn at
    # roughly one step — critical because the always-on built-in detectors
    # (RunawayIterationDetector's STEP_THRESHOLD, StepCountInflationDetector's
    # baseline) count steps for EVERY org, whether or not the voice pack is
    # active. A per-audio-frame VAD event advancing the counter would false-
    # fire those detectors on any real voice call.

    def transcription_received(
        self, text: str, confidence: float = 1.0, latency_ms: int = 0, audio_seconds: float = 0.0
    ) -> None:
        """Speech-to-text produced a transcript for one user turn. Turn-
        initiating — advances the step counter.

        audio_seconds: length of the transcribed audio. Optional, but pass it if
        you want per-minute STT cost attribution (Phase 2.2) — most STT providers
        bill per minute of audio, which the transcript text alone can't tell us.
        Omitted from the payload when 0 (backward compatible)."""
        payload: dict = {"text": text, "confidence": confidence, "latency_ms": latency_ms}
        if audio_seconds:
            payload["audio_seconds"] = audio_seconds
        self._emit(EventType.TRANSCRIPTION_RECEIVED, payload)

    def tts_generated(
        self,
        text: str,
        latency_ms: int = 0,
        truncated: bool = False,
        audio_seconds: float = 0.0,
        *,
        voice_id: Optional[str] = None,
        model: Optional[str] = None,
        provider: Optional[str] = None,
        provider_generation_id: Optional[str] = None,
    ) -> None:
        """Text-to-speech rendered an agent response. Completes the turn —
        does not advance the step counter (like llm_responded).

        audio_seconds: length of the synthesized audio. Optional. TTS cost
        (Phase 2.2) is billed per character and derived from ``text``, so this is
        only needed if your TTS provider bills per audio-second instead. Omitted
        from the payload when 0 (backward compatible).

        voice_id / model / provider / provider_generation_id: optional
        provider-side correlation metadata (Phase 4.1). Pass them when your TTS
        runs on a provider Dunetrace can pull generation history from (ElevenLabs
        today) so a stored generation can be matched back to this exact event.
        provider_generation_id is the provider's own id for the generation and
        gives a deterministic match; voice_id and model narrow an otherwise
        timestamp-plus-character-count match. All four are optional and
        keyword-only: a call that omits them ships the original payload
        unchanged, and each is left out of the payload when not set (backward
        compatible)."""
        payload: dict = {"text": text, "latency_ms": latency_ms, "truncated": truncated}
        if audio_seconds:
            payload["audio_seconds"] = audio_seconds
        if voice_id:
            payload["voice_id"] = voice_id
        if model:
            payload["model"] = model
        if provider:
            payload["provider"] = provider
        if provider_generation_id:
            payload["provider_generation_id"] = provider_generation_id
        self._emit(EventType.TTS_GENERATED, payload, advance=False)

    def voice_activity_detected(self, type: str, duration_ms: int = 0) -> None:
        """A VAD transition (speech_start / speech_end / silence / barge_in).
        High-frequency annotation — does not advance the step counter."""
        if type not in _VAD_TYPES:
            raise ValueError(
                f"voice_activity_detected: type must be one of {sorted(_VAD_TYPES)}, got {type!r}"
            )
        self._emit(
            EventType.VOICE_ACTIVITY_DETECTED,
            {
                "type": type,
                "duration_ms": duration_ms,
            },
            advance=False,
        )

    def turn_taking(self, action: str, from_agent: bool = False, to_user: bool = False) -> None:
        """A conversational-floor transition (agent_speaking / user_speaking /
        both_speaking / neither). State annotation — does not advance the step
        counter."""
        if action not in _TURN_TAKING_ACTIONS:
            raise ValueError(
                f"turn_taking: action must be one of {sorted(_TURN_TAKING_ACTIONS)}, got {action!r}"
            )
        self._emit(
            EventType.TURN_TAKING,
            {
                "action": action,
                "from_agent": from_agent,
                "to_user": to_user,
            },
            advance=False,
        )

    def recording_metadata(
        self,
        url: str,
        duration_seconds: float = 0.0,
        format: str = "",
        storage_provider: str = "",
        start_offset_seconds: float = 0.0,
    ) -> None:
        """Record where the call audio lives (Phase 2.3). Storage-agnostic: pass
        the URL and metadata; Dunetrace stores and links them but never fetches
        the audio, so a presigned or private URL is fine (mind its expiry).

        start_offset_seconds is when the recording began relative to the start of
        the call/run, used to deep-link a signal's moment into the audio.
        Annotation event — does not advance the step counter."""
        payload: dict = {"url": url}
        if duration_seconds:
            payload["duration_seconds"] = duration_seconds
        if format:
            payload["format"] = format
        if storage_provider:
            payload["storage_provider"] = storage_provider
        if start_offset_seconds:
            payload["start_offset_seconds"] = start_offset_seconds
        self._emit(EventType.RECORDING_AVAILABLE, payload, advance=False)

    # ── External signal hooks ─────────────────────────────────────────────────

    def external_signal(self, signal_name: str, source: str = "", **meta: Any) -> None:
        """
        Emit an infrastructure context event at the current agent step without advancing the step counter.

        Usage::

            run.external_signal("rate_limit", source="openai")
            run.external_signal("cache_miss", source="redis", key_prefix="emb:")
            run.external_signal("upstream_error", source="serp_api", http_status=503)

        SLOW_STEP and other detectors correlate these signals with failures so evidence reads
        "tool took 100s — coincided with rate_limit from openai" rather than just "tool took 100s".

        ``**meta`` takes whatever the caller has to hand, so it is coerced to
        JSON-safe values here rather than left for the drain thread's
        ``json.dumps`` to choke on — see ``_coerce_meta``. The coerced form is
        what goes into ``RunState`` too, so in-process detectors and the server
        read the same values.
        """
        ts = time.time()
        safe_meta = _coerce_meta(meta, self._redact_denylist, self._max_field_chars)
        self.state.external_signals.append(
            ExternalSignal(
                signal_name=signal_name,
                step_index=self.step,
                timestamp=ts,
                source=source,
                meta=dict(safe_meta),
            )
        )
        payload: dict = {"signal_name": signal_name}
        if source:
            payload["source"] = source
        if safe_meta:
            payload["meta"] = dict(safe_meta)
        # Emit directly — bypass _emit() so step counter does not advance.
        event = AgentEvent(
            event_type=EventType.EXTERNAL_SIGNAL,
            run_id=self.run_id,
            agent_id=self.agent_id,
            agent_version=self.agent_version,
            step_index=self.step,
            timestamp=ts,
            payload=payload,
            parent_run_id=self._parent_run_id,
            trace_id=self._trace_id,
            conversation_id=self._conversation_id,
        )
        self.state.events.append(event)
        self._client._emit(event)

    # ── Agent memory channel (Capability 1) ───────────────────────────────────
    #
    # Instrumentation for what an agent persists to and reads from its own memory
    # (conversation buffers, scratchpads, long-term stores). None of these advance
    # the step counter — they annotate the run, like external_signal. The typed
    # RunState.memory_events view is built from these events (Phase 1.3); the
    # MEMORY_POISONING detector reads it (Phase 1.4).

    def memory_written(self, key: str, value: str, source: Optional[str] = None) -> None:
        """Record that ``value`` was written to agent memory under ``key``.

        ``source`` is optional but strongly encouraged — it names where the
        content originated so downstream detection can weigh injection risk:
        one of ``user_input``, ``retrieval``, ``tool_output``, ``llm_output``,
        ``agent_reasoning``, ``external``. Does not advance the step counter.
        """
        if source is not None and source not in _MEMORY_SOURCES:
            raise ValueError(
                f"memory_written: source must be one of {sorted(_MEMORY_SOURCES)} "
                f"or None, got {source!r}"
            )
        payload: Dict[str, Any] = {"key": key}
        capped_value = put_capped(payload, "value", value, self._max_chars())
        if source is not None:
            payload["source"] = source
        self.state.memory_events.append(
            MemoryEvent(
                op="written",
                key=key,
                value=capped_value,
                source=source,
                step_index=self.step,
                timestamp=time.time(),
            )
        )
        self._emit(EventType.MEMORY_WRITTEN, payload, advance=False)

    def memory_read(self, key: str) -> None:
        """Record that agent memory was read at ``key``. Does not advance the step
        counter."""
        self.state.memory_events.append(
            MemoryEvent(op="read", key=key, step_index=self.step, timestamp=time.time())
        )
        self._emit(EventType.MEMORY_READ, {"key": key}, advance=False)

    def memory_cleared(self, key: Optional[str] = None) -> None:
        """Record that agent memory was cleared — a specific ``key``, or all
        memory when ``key`` is None. Does not advance the step counter."""
        self.state.memory_events.append(
            MemoryEvent(op="cleared", key=key, step_index=self.step, timestamp=time.time())
        )
        self._emit(EventType.MEMORY_CLEARED, {"key": key}, advance=False)

    # ── Human-in-the-loop approvals (Capability 2) ────────────────────────────
    #
    # A guarded tool call blocks here until a human decides (via Slack/dashboard
    # /API) or the timeout passes. Decision transport is polling the Customer
    # API — no inbound connection to the SDK. Timeout is fail-closed: if nobody
    # decides in time the tool is blocked, not allowed. request_approval() is
    # the sync path (blocks the calling thread); arequest_approval() is the
    # async path (yields the event loop between polls). Both share the same
    # quick synchronous HTTP calls — only the wait between polls differs.
    #
    # In Phase 2.2 these are called directly. Phase 2.5 wires them into the
    # require_approval policy action so a policy fires them from tool_called.

    def _begin_approval(self, tool_name: str, args: Any, timeout_s: int) -> int:
        # The approval row is shown to a human in Slack/the dashboard — the
        # same redaction and cap as tool.called, so a secret the event stream
        # never carries doesn't leak through the approval request instead.
        tool_args = self._serialize_args(args)[0] if args is not None else None
        row = self._client._create_approval_request(
            run_id=self.run_id,
            agent_id=self.agent_id,
            tool_name=tool_name,
            tool_args=tool_args,
            timeout_seconds=timeout_s,
        )
        approval_id = int(row["id"])
        self._emit(
            EventType.APPROVAL_REQUESTED,
            {"approval_id": approval_id, "tool_name": tool_name},
            advance=False,
        )
        return approval_id

    @staticmethod
    def _approval_note(row: Optional[Dict[str, Any]]) -> tuple:
        """(note, decided_by) from an approval row, read defensively.

        The row is whatever the Customer API returned — a plain JSON dict, not a
        typed model — and this runs inside the user's agent process on the path
        that is already raising. A missing key, a null, or an empty string all
        mean "no note"; none of them may become a KeyError that replaces
        ApprovalDenied with an AttributeError at the catch site.
        """
        if not isinstance(row, dict):
            return None, None
        note = row.get("note")
        decided_by = row.get("decided_by")
        note = note.strip() or None if isinstance(note, str) else None
        decided_by = decided_by.strip() or None if isinstance(decided_by, str) else None
        return note, decided_by

    def _finish_approval(
        self,
        tool_name: str,
        approval_id: int,
        status: str,
        row: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Emit the terminal event and either return (granted) or raise
        (denied/timeout, fail-closed).

        `row` is the approval as the API last returned it. It is the ONLY way the
        human's note reaches the agent: the poll loops used to read
        `row["status"]` and drop the rest, so everything the human wrote died one
        line above the raise. Optional so a caller that genuinely has no row
        (nothing in-tree today) degrades to a note-less decision rather than
        breaking.
        """
        note, decided_by = self._approval_note(row)
        # The note goes in the EVENT too, not only the exception. The exception
        # is ephemeral — caught, logged, maybe swallowed — while the event stream
        # is the run's audit trail, and it is what the server-side trust surfaces
        # read to treat the correction as human-authored input.
        payload: Dict[str, Any] = {"approval_id": approval_id, "tool_name": tool_name}
        if note:
            payload["note"] = note
        if decided_by:
            payload["decided_by"] = decided_by

        if status == "granted":
            self._emit(EventType.APPROVAL_GRANTED, payload, advance=False)
            return
        event = EventType.APPROVAL_TIMEOUT if status == "timeout" else EventType.APPROVAL_DENIED
        self._emit(event, payload, advance=False)
        raise ApprovalDenied(tool_name, status, approval_id, note=note, decided_by=decided_by)

    def _poll_approval(self, approval_id: int) -> Optional[Dict[str, Any]]:
        """One status read. None when the read itself failed — a network blip,
        a 5xx — which the wait loops treat as "still pending": they keep
        polling until their deadline and then time out, which closes the gate.
        Letting the urllib exception escape instead handed the agent an error
        its ``except ApprovalDenied`` does not catch."""
        try:
            row = self._client._get_approval(approval_id)
        except Exception as exc:
            logger.warning(
                "Dunetrace: could not read approval %s (%s: %s); still waiting, and the "
                "gate stays closed",
                approval_id,
                type(exc).__name__,
                exc,
            )
            return None
        return row if isinstance(row, dict) else None

    @staticmethod
    def _approval_status(row: Optional[Dict[str, Any]]) -> str:
        status = row.get("status") if row else None
        return str(status) if status else "pending"

    def _resolve_timeout(self, tool_name: str, approval_id: int) -> None:
        """The SDK's deadline passed while still pending. Mark the approval
        timed-out — but a human decision may have landed in the gap between our
        last poll and now, so if the timeout write is rejected (409) we re-read
        and honor the real decision instead of forcing a timeout over it.

        Fails closed: if the write or the re-read fails, the gate times out
        here anyway and ApprovalDenied is raised, never a transport error.
        """
        try:
            updated = self._client._decide_approval(approval_id, "timeout")
        except Exception as exc:
            logger.warning(
                "Dunetrace: could not record the timeout of approval %s (%s: %s); "
                "denying the call anyway",
                approval_id,
                type(exc).__name__,
                exc,
            )
            self._finish_approval(tool_name, approval_id, "timeout", None)
            return
        if updated is None:
            # A human decision won the race. Re-read and honor it *with its
            # note* — the winning decision's note is the one that matters, and
            # the losing timeout write never stored one because the
            # status='pending' guard rejected the whole row.
            row = self._poll_approval(approval_id)
            status = self._approval_status(row)
            if status == "pending":
                status = "timeout"  # unreadable: fail closed
            self._finish_approval(tool_name, approval_id, status, row)
        else:
            # Our own timeout won. Nobody decided, so there is no note by
            # construction — pass the row we got back rather than inventing one.
            self._finish_approval(tool_name, approval_id, "timeout", updated)

    def request_approval(
        self,
        tool_name: str,
        args: Any = None,
        *,
        timeout_s: int = 300,
        poll_interval_s: float = 2.0,
    ) -> None:
        """Block (synchronously) until a human approves `tool_name`, or raise
        ApprovalDenied on a deny/timeout. Safe for sync agents and manual
        dt.run() code; blocks the calling thread."""
        approval_id = self._begin_approval(tool_name, args, timeout_s)
        deadline = time.monotonic() + timeout_s
        while True:
            row = self._poll_approval(approval_id)
            status = self._approval_status(row)
            if status != "pending":
                self._finish_approval(tool_name, approval_id, status, row)
                return
            if time.monotonic() >= deadline:
                self._resolve_timeout(tool_name, approval_id)
                return
            time.sleep(poll_interval_s)

    async def arequest_approval(
        self,
        tool_name: str,
        args: Any = None,
        *,
        timeout_s: int = 300,
        poll_interval_s: float = 2.0,
    ) -> None:
        """Async counterpart to request_approval — yields the event loop
        between polls (asyncio.sleep) so an async agent doesn't block. Same
        fail-closed semantics."""
        approval_id = self._begin_approval(tool_name, args, timeout_s)
        deadline = time.monotonic() + timeout_s
        while True:
            row = self._poll_approval(approval_id)
            status = self._approval_status(row)
            if status != "pending":
                self._finish_approval(tool_name, approval_id, status, row)
                return
            if time.monotonic() >= deadline:
                self._resolve_timeout(tool_name, approval_id)
                return
            await asyncio.sleep(poll_interval_s)

    def _build_eval_context(
        self, *, args: Any = None, event: Optional[Dict[str, Any]] = None
    ) -> EvaluationContext:
        """Assemble the EvaluationContext for expression-condition evaluation.

        Populates the namespaces that have a real runtime source: ``run.*`` (run
        metadata), ``args.*`` (the current tool call's raw arguments, when
        provided — only available at the before_tool_call gate), and ``event.*``.
        ``agent.*``/``org.*`` are intentionally left empty (no SDK source yet —
        see BACKLOG.md); expressions referencing them evaluate as absent.
        """
        run_meta = {
            "agent_id": self.agent_id,
            "run_id": self.run_id,
            "agent_version": self.agent_version,
            "step_count": self.step,
            "tool_call_count": len(self.state.tool_calls),
            "error_count": self._error_count,
            "cost_usd": self._cost_usd,
            "event_count": len(self.state.events),
            "duration_ms": int((time.monotonic() - self._started_monotonic) * 1000),
        }
        # event.timestamp / event.hour are snapshotted here, once, from wall-clock
        # (UTC) — like run.duration_ms, they're captured at context-build time and
        # never re-read on the evaluation hot path, so evaluation stays clock-free
        # and deterministic for a given context. hour is UTC 0–23, for
        # business-hours-style policies.
        now = time.time()
        event_ns = dict(event or {})
        event_ns.setdefault("timestamp", now)
        event_ns.setdefault(
            "hour", datetime.datetime.fromtimestamp(now, datetime.timezone.utc).hour
        )
        return EvaluationContext(
            args=args if isinstance(args, dict) else {},
            run=run_meta,
            event=event_ns,
        )

    def _matched_approval_policy(self, tool_name: str, args: Any = None):
        """The require_approval policy gating this tool call, or None. ``args``
        (the raw call arguments) feed any ``condition.match`` expression so a
        policy can gate on argument values, not just the tool name."""
        engine = self._client._policy_engine  # type: ignore[attr-defined]
        if not len(engine) or self.implicit:  # implicit runs: record only
            return None
        context = self._build_eval_context(
            args=args,
            event={"type": "before_tool_call", "tool_name": tool_name},
        )
        return engine.find_approval_policy(
            self.agent_id, tool_name, context, observer=self._policy_observer()
        )

    def _detector_config_store(self) -> Optional[DetectorConfigStore]:
        """The client's DetectorConfigStore, or None for a duck-typed/mock
        client that has none — the signal pass then runs TIER1_DETECTORS."""
        store = getattr(self._client, "_detector_config_store", None)
        return store if isinstance(store, DetectorConfigStore) else None

    # ── Policy evaluation observability (Phase 5) ───────────────────────────────

    def _policy_observer(self):
        """Return the per-policy evaluation observer callback, or None when
        observability is inactive. Active iff structured DEBUG logging is enabled
        OR dashboard reporting is turned on. When None, the engine takes its
        zero-overhead short-circuit path."""
        reporting = getattr(self._client, "_policy_evaluation_reporting", False)
        if eval_logger.isEnabledFor(logging.DEBUG) or reporting:
            return self._observe_policy_eval
        # A dry-run policy's verdicts are the whole output of the feature, so
        # they cannot sit behind the evaluation-reporting opt-in the way
        # ordinary observability does. Someone putting a policy in dry run has
        # already asked for exactly this record.
        engine = getattr(self._client, "_policy_engine", None)
        if engine is not None and engine.has_dry_run():
            return self._observe_policy_eval
        return None

    def _observe_policy_eval(self, policy, trigger_matched: bool, trace: list, fired: bool) -> None:
        """Record one policy evaluation: structured DEBUG log and/or a shipped
        policy.evaluated event, both rate-limited per policy (100/min, sampled
        beyond). Never raises — observability must not break enforcement."""
        try:
            client = self._client
            log_on = eval_logger.isEnabledFor(logging.DEBUG)
            ship_on = getattr(client, "_policy_evaluation_reporting", False)

            # A dry-run FIRING is the one record that must never be missed or
            # sampled: the whole feature is "how many times would this have
            # fired", and a sampled count answers that wrong. So it bypasses
            # both the reporting opt-in and the rate limiter.
            #
            # Scoped to firings on purpose. A dry-run policy that evaluates and
            # does not match is ordinary evaluation noise and follows the
            # normal opt-in and sampling path, which keeps an unmatched policy
            # on a hot loop from flooding the table for no added information.
            # "and not already triggered" matters: in the observed path the
            # engine calls this for every applicable policy on every tick, and
            # only winner selection respects _triggered_policies. Without the
            # check a dry-run stop would take the unsampled path on each
            # subsequent tick and report six guaranteed firings for something
            # enforcement would have done once.
            dry_run_firing = bool(
                getattr(policy, "is_dry_run", False)
                and fired
                and policy.key not in self._triggered_policies
            )
            if dry_run_firing:
                # The engine never returns a dry-run policy as the winner, so
                # this is where its firing is booked. Dedupe exactly as the
                # enforcing path does, including the `log` exception: a verdict
                # is a prediction of what enforcement would have done, and an
                # enforcing stop fires once and ends the run. The approval gate
                # is exempt for the same reason: enforcement gates every call
                # to the tool, so each one is its own verdict.
                would = (policy.action or {}).get("type", "log")
                if would != "log" and policy.condition.get("trigger") != "before_tool_call":
                    self._triggered_policies.add(policy.key)
                logger.info(
                    "Policy '%s' [DRY RUN] would have %s at step %d — not executed",
                    policy.name,
                    would,
                    self.step,
                )

            if not (log_on or ship_on or dry_run_firing):
                return
            if dry_run_firing:
                admit, sampled = True, False
            else:
                limiter = getattr(client, "_policy_eval_rate_limiter", None)
                admit, sampled = limiter.admit(policy.key) if limiter is not None else (True, False)
                if not admit:
                    return
            conditions = [t.to_dict() for t in trace]
            trigger = policy.condition.get("trigger", "")
            reason = build_reason(trigger, trigger_matched, fired, conditions)
            # Bundle freshness: was this evaluated against a current remote
            # bundle, or against whatever was last loaded (or nothing) because
            # the policy server has been unreachable? Remote fetching is
            # "configured" exactly when the client would attempt one.
            bundle_stale, bundle_age = False, None
            engine = getattr(client, "_policy_engine", None)
            if engine is not None:
                remote_configured = bool(getattr(client, "_ingest_url", ""))
                bundle_stale, bundle_age = engine.bundle_status(self.agent_id, remote_configured)
            # Same question for the detector configuration the signal pass
            # ran with — class defaults / an overdue copy read as stale.
            config_stale, config_age = False, None
            store = self._detector_config_store()
            if store is not None:
                remote_configured = bool(getattr(client, "_ingest_url", ""))
                config_stale, config_age = store.bundle_status(self.agent_id, remote_configured)
            record = PolicyEvaluationRecord(
                policy_name=policy.name,
                policy_id=policy.id,
                agent_id=self.agent_id,
                run_id=self.run_id,
                trigger=trigger,
                trigger_matched=trigger_matched,
                fired=fired,
                conditions=conditions,
                reason=reason,
                sampled=sampled,
                ts=time.time(),
                policy_bundle_stale=bundle_stale,
                policy_bundle_age_s=(round(bundle_age, 3) if bundle_age is not None else None),
                detector_config_stale=config_stale,
                detector_config_age_s=(round(config_age, 3) if config_age is not None else None),
                mode=getattr(policy, "mode", None),
                step_index=self.step,
                would_action_type=(policy.action or {}).get("type", "log"),
                would_action_params=((policy.action or {}).get("params") or None),
                matched_branch=_matched_branch(trigger, conditions) if fired else None,
            )
            if log_on:
                eval_logger.debug(
                    "policy %r: %s",
                    policy.name,
                    reason,
                    extra={"policy_evaluation": record.to_dict()},
                )
            if ship_on or dry_run_firing:
                # A dry-run firing ships regardless of the reporting opt-in.
                # The verdict is the only artefact the feature produces; if it
                # depended on a flag most people have never set, a policy in
                # dry run would look exactly like a policy doing nothing,
                # which is the failure this whole workstream is removing.
                self._ship_evaluation_record(record)
        except Exception as exc:  # observability is best-effort
            logger.debug("policy evaluation observability failed: %s", exc)

    def _ship_evaluation_record(self, record: PolicyEvaluationRecord) -> None:
        """Ship a policy.evaluated event through the normal transport. Uses the
        client's buffer directly (not self._emit) so it does NOT append to
        state.events or re-trigger policy evaluation — no recursion, no run-trace
        pollution. Ingest routes it into the policy_evaluations table."""
        event = AgentEvent(
            event_type=EventType.POLICY_EVALUATED,
            run_id=self.run_id,
            agent_id=self.agent_id,
            agent_version=self.agent_version,
            step_index=self.step,
            payload=record.to_dict(),
            parent_run_id=self._parent_run_id,
            trace_id=self._trace_id,
            conversation_id=self._conversation_id,
        )
        self._client._emit(event)

    def _enforce_tool_approval_sync(
        self, tool_name: str, args: Any, *, match_args: Any = None
    ) -> None:
        """Gate one tool call. ``match_args`` is what ``condition.match`` sees
        when it differs from the ``args`` shown to the approver."""
        policy = self._matched_approval_policy(
            tool_name, args if match_args is None else match_args
        )
        if policy is None:
            return
        params = policy.action.get("params") or {}
        try:
            self.request_approval(tool_name, args, timeout_s=params.get("timeout_s", 300))
        except ApprovalDenied:
            raise
        except Exception as exc:
            raise self._approval_unavailable(tool_name, exc) from exc

    @staticmethod
    def _approval_unavailable(tool_name: str, exc: Exception) -> ApprovalDenied:
        """The gate matched but the request could not be made: API down, no key,
        a 5xx. Nobody approved, so it is a denial. The raw error used to escape
        instead, which ``except ApprovalDenied`` does not catch and which a
        framework integration logs and drops, letting the tool run."""
        return ApprovalDenied(
            tool_name,
            "error",
            0,
            f"Approval for tool '{tool_name}' could not be requested, so the call is "
            f"blocked ({type(exc).__name__}: {exc})",
        )

    async def _enforce_tool_approval_async(self, tool_name: str, args: Any) -> None:
        policy = self._matched_approval_policy(tool_name, args)
        if policy is None:
            return
        params = policy.action.get("params") or {}
        try:
            await self.arequest_approval(tool_name, args, timeout_s=params.get("timeout_s", 300))
        except ApprovalDenied:
            raise
        except Exception as exc:
            raise self._approval_unavailable(tool_name, exc) from exc

    def _warn_unread_advisory(self) -> None:
        """audit Finding 25: at run end, warn if an inject_prompt policy fired but
        the injected prompt was never consumed (a common bug — the agent must call
        run.pop_prompt_addition() and prepend it to its next LLM messages). Only the
        unconsumed-list case is reliably detectable without read-tracking; other
        advisory actions (switch_model/recovery_prompt/…) are covered in docs."""
        if self._inject_prompt_fired and self.prompt_additions:
            logger.warning(
                "A policy injected %d prompt(s) via inject_prompt, but they were never "
                "read (run.prompt_additions is still non-empty at run end). Call "
                "run.pop_prompt_addition() and prepend it to your next LLM call — otherwise "
                "the inject_prompt action had no effect. See docs/policies.md 'Enforced vs. "
                "advisory actions'.",
                len(self.prompt_additions),
            )

    def pop_prompt_addition(self) -> str | None:
        """Return and remove the oldest injected prompt addition, or None."""
        return self.prompt_additions.pop(0) if self.prompt_additions else None

    def final_answer(self) -> None:
        """Call when the agent produces its final answer."""
        self.exit_reason = "final_answer"
        self.state.exit_reason = "final_answer"

    # ── Internal ──────────────────────────────────────────────────────────────

    def _check_policies(self, event_type: "Optional[EventType]" = None) -> None:
        """
        Evaluate registered policies against the current run metrics.

        Called after tool_called, llm_responded, and tool_responded. Raises
        PolicyViolation for 'stop' actions; sets model_override / prompt_additions
        for soft actions; emits POLICY_TRIGGERED for 'log' actions.

        ``event_type`` is the event that triggered this check; it populates
        ``event.type`` in the expression EvaluationContext. Raw tool ``args`` are
        not available in this path (they aren't retained on state) — an
        ``args.*`` expression is a before_tool_call-gate concern, not a metric one.
        """
        engine = self._client._policy_engine  # type: ignore[attr-defined]
        # An implicit run's boundary is a guess: its metrics may sum several
        # requests on one thread. Policies never act on it (record only), so a
        # stop policy cannot raise out of a bare LLM call in code that never
        # opened a run.
        if not len(engine) or self.implicit:
            return

        metrics = build_metrics(
            self.state,
            self.step,
            error_count=self._error_count,
            cost_usd=self._cost_usd,
        )

        # Augment metrics with signal detection if any policy uses trigger="signal".
        # We do this lazily to avoid running detectors when no signal policies exist.
        if self._needs_signal is None or self._needs_signal_generation != engine._generation:
            with engine._lock:
                signal_policies = [
                    p
                    for p in engine._policies
                    if p.enabled
                    and p.agent_id in ("*", self.agent_id)
                    and p.condition.get("trigger") == "signal"
                ]
                self._needs_signal = bool(signal_policies)
                # Which failure types those policies actually name. Evaluating
                # only the detectors that can satisfy an active policy is how
                # this path sheds cost — the alternative, skipping detectors
                # that ran slowly, silently disables the guardrail instead.
                # None means "could not determine statically" (an expression or
                # match block rather than a plain value), in which case the full
                # battery runs: over-running is the safe direction here.
                collected: set = set()
                resolvable = True
                for p in signal_policies:
                    value = p.condition.get("value")
                    if isinstance(value, str):
                        collected.add(value)
                    elif isinstance(value, (list, tuple, set)) and all(
                        isinstance(v, str) for v in value
                    ):
                        collected.update(value)
                    else:
                        resolvable = False
                        break
                wanted: Optional[set] = collected if resolvable else None
                self._needed_signal_types = wanted
                self._needs_signal_generation = engine._generation
        needs_signal = self._needs_signal
        if needs_signal:
            from dunetrace.detectors import run_detectors

            store = self._detector_config_store()
            store_generation = store.generation if store is not None else -1
            subset_key = (engine._generation, store_generation)
            if self._policy_detectors is None or self._policy_detectors_key != subset_key:
                # The detector list for THIS agent — the server's thresholds
                # and packs once /v1/detector-config has loaded, the
                # TIER1_DETECTORS class defaults before that — narrowed to the
                # failure types the active signal policies name.
                if store is not None:
                    detectors = store.detectors_for(self.agent_id)
                else:
                    from dunetrace.detectors import TIER1_DETECTORS

                    detectors = TIER1_DETECTORS
                wanted = self._needed_signal_types
                self._policy_detectors = (
                    [d for d in detectors if d.name in wanted]
                    if wanted is not None
                    else list(detectors)
                )
                self._policy_detectors_key = subset_key
                # A new list may be a changed configuration: rerun this step.
                self._detector_cache_step = -1
            if store is not None and self._baselines_generation != store_generation:
                # Seed the P75 baselines the adaptive detectors read
                # (only fields still None — a caller-set value is kept).
                store.apply_baselines(self.agent_id, self.state)
                self._baselines_generation = store_generation

            if self.step != self._detector_cache_step:
                self._detector_cache_signals = run_detectors(
                    self.state, detectors=self._policy_detectors, context="policy"
                )
                self._detector_cache_step = self.step
            sigs = self._detector_cache_signals
            metrics["signal"] = [s.failure_type.value for s in sigs] if sigs else []

        context = self._build_eval_context(
            event={"type": event_type.value} if event_type is not None else None
        )
        decision = engine.decide(
            self.agent_id,
            metrics,
            self._triggered_policies,
            context,
            observer=self._policy_observer(),
        )
        # Log policies first: they record, change nothing, and must still be on
        # the event stream when the enforcing action below is a stop that
        # raises out of this call. A log policy never competes with the
        # enforcing winner (see PolicyEngine.decide); it used to, and one that
        # matched once masked every enforcing policy at or below its priority
        # for the rest of the run.
        for policy, action in decision.logs:
            self._apply_policy_action(policy, action, metrics)
        if decision.enforce is not None:
            policy, action = decision.enforce
            self._apply_policy_action(policy, action, metrics)

    def _apply_policy_action(self, policy: Any, action: dict, metrics: Dict[str, Any]) -> None:
        """Execute one fired policy's action and emit its policy.triggered."""
        action_type = action.get("type", "log")
        params = action.get("params") or {}

        # Emit a policy.triggered event for all action types
        self._emit(
            EventType.POLICY_TRIGGERED,
            {
                "policy_name": policy.name,
                "action_type": action_type,
                "trigger": policy.condition.get("trigger"),
                "value": metrics.get(policy.condition.get("trigger", "")),
            },
            advance=False,
        )

        if action_type == "stop":
            self._triggered_policies.add(policy.key)
            raise PolicyViolation(
                policy.name,
                action,
                params.get("message", f"Policy '{policy.name}' stopped the run"),
            )

        elif action_type == "switch_model":
            model = params.get("model")
            if model:
                self.model_override = model
                logger.info("Policy '%s': model_override → %s", policy.name, model)
            self._triggered_policies.add(policy.key)

        elif action_type == "inject_prompt":
            prompt = params.get("prompt", "")
            if prompt:
                self.prompt_additions.append(prompt)
                self._inject_prompt_fired = True  # audit Finding 25: for unread check
                logger.info("Policy '%s': injected prompt (%d chars)", policy.name, len(prompt))
            self._triggered_policies.add(policy.key)

        elif action_type == "stop_current_tts":
            self.stop_tts = True
            logger.info("Policy '%s': stop_current_tts", policy.name)
            self._triggered_policies.add(policy.key)

        elif action_type == "escalate_to_human":
            self.escalate_to_human = True
            reason = params.get("reason")
            if reason:
                self.escalation_reason = reason
            logger.info("Policy '%s': escalate_to_human (reason=%s)", policy.name, reason)
            self._triggered_policies.add(policy.key)

        elif action_type == "inject_recovery_prompt":
            prompt = params.get("prompt", "")
            if prompt:
                self.recovery_prompt = prompt  # last-wins, like model_override
                logger.info("Policy '%s': recovery_prompt set (%d chars)", policy.name, len(prompt))
            self._triggered_policies.add(policy.key)

        elif action_type == "slow_response_pace":
            # Advisory, same contract as the other voice actions: Dunetrace sets the
            # pacing intent, the agent's own loop reads run.response_pace between turns
            # and slows down (filler token while thinking, lower TTS rate). Last-wins.
            self.response_pace = params.get("pace", "slow")
            logger.info("Policy '%s': response_pace → %s", policy.name, self.response_pace)
            self._triggered_policies.add(policy.key)

        elif action_type == "log":
            # Log policies fire every time; don't add to triggered_already
            logger.info(
                "Policy '%s' logged: %s=%s",
                policy.name,
                policy.condition.get("trigger"),
                metrics.get(policy.condition.get("trigger", "")),
            )

    def _emit(
        self, event_type: EventType, payload: dict, *, advance: bool = True, send: bool = True
    ) -> None:
        """Record an event on this run, evaluate policies on it, and ship it.
        ``send=False`` does everything but ship: another reporter already has."""
        if self._closed and event_type not in (EventType.RUN_COMPLETED, EventType.RUN_ERRORED):
            # Closed from another thread (the implicit-run sweeper) while code in
            # this context still held it: never attach events after run.completed.
            return
        if advance:
            self.step += 1
        event = AgentEvent(
            event_type=event_type,
            run_id=self.run_id,
            agent_id=self.agent_id,
            agent_version=self.agent_version,
            step_index=self.step,
            payload=payload,
            parent_run_id=self._parent_run_id,
            trace_id=self._trace_id,
            conversation_id=self._conversation_id,
        )
        self.state.events.append(event)
        if send and event_type not in self._reported_types:
            self._client._emit(event)

        # Evaluate policies after events that change tracked metrics.
        # POLICY_TRIGGERED is excluded to prevent recursive evaluation.
        if event_type in (
            EventType.TOOL_CALLED,
            EventType.LLM_RESPONDED,
            EventType.TOOL_RESPONDED,
        ):
            self._check_policies(event_type)
