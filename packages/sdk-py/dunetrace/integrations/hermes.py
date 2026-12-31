"""
Hermes Agent integration for Dunetrace.

Maps Hermes plugin hooks to Dunetrace events so every run_conversation()
call is tracked as a Dunetrace run — tool calls, LLM calls, latency, tokens.

Two usage patterns:

1. **Programmatic** (script / CI / testing):

    from dunetrace import Dunetrace
    from dunetrace.integrations.hermes import DunetraceHermesPlugin

    dt = Dunetrace()
    plugin = DunetraceHermesPlugin(dt, agent_id="my-hermes-agent")
    plugin.attach()           # registers hooks with the global PluginManager

    agent = AIAgent(model="...", ...)
    result = await agent.run_conversation("What is 12 * 8?")
    await dt.flush_async()

2. **Hermes plugin** (persistent, for CLI users):

    Copy the `register` function below into
    ~/.hermes/plugins/dunetrace/__init__.py, then run:
        hermes plugins enable dunetrace

Hook → Dunetrace event mapping:
    pre_llm_call      → run.started   (once per turn, before first LLM call)
    pre_api_request   → llm.called    (every LLM API call)
    post_api_request  → llm.responded (with actual token counts and latency)
    pre_tool_call     → tool.called
    post_tool_call    → tool.responded
    on_session_end    → run.completed / run.errored

Policies are checked on these hooks too. Hermes can refuse a tool call but not
end a turn from a tool hook, so a `stop` refuses the tool call it fires on and
every later one in the turn; the model is told why and answers without tools,
and the run is recorded as errored.

The Hermes `turn_id` is used as the Dunetrace `run_id` (one user message =
one run). Session IDs span multiple turns; we track each turn independently.
"""

from __future__ import annotations

import logging
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable, Dict, Optional, Set

from dunetrace.models import AgentEvent, EventType, agent_version as calc_version
from dunetrace.policies import ApprovalDenied, PolicyViolation
from dunetrace.redaction import put_capped
from dunetrace.run_context import RunContext, _read_redaction_settings, tool_args_fields

if TYPE_CHECKING:
    from dunetrace import Dunetrace

logger = logging.getLogger("dunetrace.hermes")

# Events this plugin ships itself, from Hermes's own ids and timings.
_REPORTED = frozenset(
    {
        EventType.LLM_CALLED,
        EventType.LLM_RESPONDED,
        EventType.TOOL_CALLED,
        EventType.TOOL_RESPONDED,
    }
)


@dataclass
class _TurnCtx:
    """Per-turn state: one run_conversation() call = one _TurnCtx."""

    run_id: str
    step: int = 0
    start_time: float = field(default_factory=time.time)
    # api_request_id → wall-clock start time (for latency calculation)
    llm_starts: Dict[str, float] = field(default_factory=dict)
    # tool_call_id → wall-clock start time
    tool_starts: Dict[str, float] = field(default_factory=dict)
    # What policies are evaluated on. None if it could not be built.
    policy_run: Optional[RunContext] = None
    # Hermes may run a turn's tool calls in parallel, each hook on its own
    # thread, and a RunContext is not thread-safe.
    policy_lock: Any = field(default_factory=threading.Lock)
    stopped_by: Optional[PolicyViolation] = None
    refused: Set[str] = field(default_factory=set)  # tool_call_ids a policy refused


class DunetraceHermesPlugin:
    """
    Translates Hermes plugin hooks into Dunetrace events.

    One instance is safe to reuse across multiple run_conversation() calls
    and across multiple concurrent invocations — state is keyed by turn_id.
    """

    def __init__(
        self,
        client: "Dunetrace",
        agent_id: str,
        model: str = "",
        system_prompt: str = "",
        tools: Optional[list] = None,
    ) -> None:
        self._client = client
        self._agent_id = agent_id
        self._tools = list(tools or [])
        self._version = calc_version(system_prompt, model, tools or [])
        self._lock = threading.Lock()
        self._turns: Dict[str, _TurnCtx] = {}  # turn_id → ctx

    # ── Public API ─────────────────────────────────────────────────────────────

    def attach(self) -> None:
        """Register all hooks with the Hermes global PluginManager.

        Call this once before running any agent. Safe to call multiple times
        (Hermes appends; duplicate handlers cause duplicate events, so avoid
        calling attach() more than once per instance).
        """
        try:
            from hermes_cli.plugins import get_plugin_manager
        except ImportError as exc:
            raise ImportError(
                "hermes-agent is not installed. Run: pip install hermes-agent"
            ) from exc

        mgr = get_plugin_manager()
        for hook, method in (
            ("pre_llm_call", self._pre_llm_call),
            ("pre_api_request", self._pre_api_request),
            ("post_api_request", self._post_api_request),
            ("pre_tool_call", self._pre_tool_call),
            ("post_tool_call", self._post_tool_call),
            ("on_session_end", self._on_session_end),
        ):
            mgr._hooks.setdefault(hook, []).append(method)
        logger.debug("DunetraceHermesPlugin attached (agent_id=%s)", self._agent_id)

    # ── Hook implementations ───────────────────────────────────────────────────

    def _pre_llm_call(
        self,
        *,
        turn_id: str = "",
        session_id: str = "",
        user_message: str = "",
        model: str = "",
        **_: Any,
    ) -> None:
        """Fires once per user message, before the first LLM API call — run boundary."""
        run_id = turn_id or session_id or str(uuid.uuid4())
        ctx = _TurnCtx(run_id=run_id, policy_run=self._policy_run(run_id, user_message))
        with self._lock:
            self._turns[turn_id] = ctx

        self._safe_emit(
            EventType.RUN_STARTED,
            ctx,
            step=0,
            payload={
                "input_text": user_message,
                "model": model,
            },
        )

    def _pre_api_request(
        self,
        *,
        turn_id: str = "",
        api_request_id: str = "",
        api_call_count: int = 0,
        model: str = "",
        approx_input_tokens: int = 0,
        started_at: Optional[float] = None,
        **_: Any,
    ) -> None:
        ctx = self._get_ctx(turn_id)
        if not ctx:
            return
        with self._lock:
            ctx.step += 1
            step = ctx.step
            ctx.llm_starts[api_request_id] = started_at or time.time()

        self._safe_emit(
            EventType.LLM_CALLED,
            ctx,
            step=step,
            payload={"model": model, "prompt_tokens": approx_input_tokens or None},
        )
        self._check(ctx, lambda run: run.llm_called(model, prompt_tokens=approx_input_tokens or 0))

    def _post_api_request(
        self,
        *,
        turn_id: str = "",
        api_request_id: str = "",
        api_duration: float = 0.0,
        finish_reason: str = "",
        usage: Optional[Dict[str, Any]] = None,
        **_: Any,
    ) -> None:
        ctx = self._get_ctx(turn_id)
        if not ctx:
            return

        u = usage or {}
        latency_ms = int(api_duration * 1000) if api_duration else None

        self._safe_emit(
            EventType.LLM_RESPONDED,
            ctx,
            payload={
                # prompt_tokens are already in llm.called (approx_input_tokens).
                # Emitting them here too would cause fetch_run_tokens to double-count.
                "completion_tokens": u.get("output_tokens"),
                "latency_ms": latency_ms,
                "finish_reason": finish_reason or "stop",
            },
        )
        self._check(
            ctx,
            lambda run: run.llm_responded(
                completion_tokens=u.get("output_tokens") or 0,
                latency_ms=latency_ms or 0,
                finish_reason=finish_reason or "stop",
            ),
        )

    def _pre_tool_call(
        self,
        *,
        turn_id: str = "",
        tool_name: str = "",
        args: Optional[Dict[str, Any]] = None,
        tool_call_id: str = "",
        **_: Any,
    ) -> Optional[Dict[str, str]]:
        """Returns Hermes's block directive when a policy refuses the call."""
        ctx = self._get_ctx(turn_id)
        if not ctx:
            return None
        if ctx.stopped_by is not None:
            return self._refuse(ctx, tool_call_id, ctx.stopped_by)
        with self._lock:
            ctx.step += 1
            step = ctx.step
            ctx.tool_starts[tool_call_id] = time.time()

        self._safe_emit(
            EventType.TOOL_CALLED,
            ctx,
            step=step,
            payload={
                "tool_name": tool_name,
                **(tool_args_fields(self._client, args) if args else {"args": ""}),
            },
        )
        self._check(
            ctx, lambda run: run.tool_called(tool_name, args or {}, _enforce_approval=False)
        )
        if ctx.stopped_by is not None:
            return self._refuse(ctx, tool_call_id, ctx.stopped_by)
        if ctx.policy_run is not None:
            # Outside policy_lock: this waits for a human, and the turn's other
            # tool calls must not time out behind it.
            try:
                ctx.policy_run._enforce_tool_approval_sync(tool_name, args or {})
            except ApprovalDenied as exc:
                return self._refuse(ctx, tool_call_id, exc)
            if ctx.stopped_by is not None:  # another tool's stop, while this one waited
                return self._refuse(ctx, tool_call_id, ctx.stopped_by)
        return None

    def _post_tool_call(
        self,
        *,
        turn_id: str = "",
        tool_name: str = "",
        tool_call_id: str = "",
        duration_ms: int = 0,
        status: str = "ok",
        error_message: Optional[str] = None,
        result: Any = None,
        **_: Any,
    ) -> None:
        ctx = self._get_ctx(turn_id)
        if not ctx:
            return
        with self._lock:
            if tool_call_id in ctx.refused:
                # Hermes reports a refused call here too; the tool never ran.
                ctx.refused.discard(tool_call_id)
                return

        ok = status == "ok"
        result_text = str(result) if result is not None else ""
        output_len = len(result_text)

        payload: dict = {
            "tool_name": tool_name,
            "success": ok,
            "output_length": output_len,
            "latency_ms": duration_ms or None,
        }
        if not ok and error_message:
            # Same cap tool_responded applies, so the wire and the policy run agree.
            put_capped(payload, "error", error_message, _read_redaction_settings(self._client)[0])

        self._safe_emit(EventType.TOOL_RESPONDED, ctx, payload=payload)
        self._check(
            ctx,
            lambda run: run.tool_responded(
                tool_name,
                success=ok,
                output=result_text,
                latency_ms=duration_ms or 0,
                error=error_message,
            ),
        )

    def _on_session_end(
        self,
        *,
        turn_id: str = "",
        completed: bool = True,
        interrupted: bool = False,
        **_: Any,
    ) -> None:
        with self._lock:
            ctx = self._turns.pop(turn_id, None)
        if not ctx:
            return

        stop = ctx.stopped_by
        event_type = (
            EventType.RUN_ERRORED
            if (not completed or interrupted or stop)
            else EventType.RUN_COMPLETED
        )
        payload: Dict[str, Any] = {
            "duration_ms": int((time.time() - ctx.start_time) * 1000),
            "interrupted": interrupted,
        }
        if stop is not None:
            # Same fields dt.run() reports for a stop.
            payload.update(
                error_type="PolicyViolation",
                error=str(stop),
                exit_reason="policy_violation",
                policy_name=stop.policy_name,
            )
        self._safe_emit(event_type, ctx, payload=payload)

    # ── Helpers ────────────────────────────────────────────────────────────────

    def _policy_run(self, run_id: str, user_message: str) -> Optional[RunContext]:
        """The run policies are evaluated on. It mirrors the turn and ships only
        policy and approval events: the rest this plugin sends itself."""
        try:
            run = RunContext(
                client=self._client,
                agent_id=self._agent_id,
                agent_version=self._version,
                available_tools=self._tools,
                input_text=user_message,
                run_id=run_id,
            )
            run._reported_types = _REPORTED
            return run
        except Exception as exc:
            logger.warning("Dunetrace: policies are off for this Hermes turn: %s", exc)
            return None

    def _check(self, ctx: _TurnCtx, record: Callable[[RunContext], None]) -> None:
        """Record a step on the turn's policy run, keeping any stop it raises.

        Only a policy may refuse a tool. Hermes blocks the call when a hook
        raises, so anything else has to be contained here."""
        if ctx.policy_run is None:
            return
        try:
            with ctx.policy_lock:
                record(ctx.policy_run)
        except PolicyViolation as exc:
            ctx.stopped_by = ctx.stopped_by or exc
            logger.warning("Dunetrace: %s; refusing further Hermes tool calls this turn", exc)
        except Exception as exc:
            logger.warning("Dunetrace: policy check failed: %s", exc)

    def _refuse(self, ctx: _TurnCtx, tool_call_id: str, reason: Exception) -> Dict[str, str]:
        logger.warning("Dunetrace: blocked Hermes tool call: %s", reason)
        with self._lock:
            ctx.refused.add(tool_call_id)
        # Hermes ignores a block with an empty message and runs the tool.
        return {"action": "block", "message": str(reason) or "Blocked by a Dunetrace policy"}

    def _get_ctx(self, turn_id: str) -> Optional[_TurnCtx]:
        with self._lock:
            return self._turns.get(turn_id)

    def _safe_emit(
        self,
        event_type: EventType,
        ctx: _TurnCtx,
        payload: Optional[Dict[str, Any]] = None,
        step: Optional[int] = None,
    ) -> None:
        try:
            self._client._emit(
                AgentEvent(
                    event_type=event_type,
                    run_id=ctx.run_id,
                    agent_id=self._agent_id,
                    agent_version=self._version,
                    step_index=step if step is not None else ctx.step,
                    payload={k: v for k, v in (payload or {}).items() if v is not None},
                )
            )
        except Exception as exc:
            logger.warning("Dunetrace emit failed (%s): %s", event_type, exc)


# ── Hermes plugin entry point ──────────────────────────────────────────────────


def register(ctx: Any) -> None:
    """Hermes plugin entry point.

    Drop this file (or a wrapper that calls it) into
    ~/.hermes/plugins/dunetrace/__init__.py. Hermes calls register(ctx)
    at startup with a PluginContext.

    Reads config from environment:
        DUNETRACE_ENDPOINT   — ingest endpoint (default: http://localhost:8001)
        DUNETRACE_API_URL    — Customer API, for approvals (default: http://localhost:8002)
        DUNETRACE_API_KEY    — API key (default: empty)
        DUNETRACE_AGENT_ID   — agent_id tag (default: "hermes")

    DUNETRACE_API_URL used to mean the ingest endpoint here, unlike everywhere
    else. Set on its own it is still read that way.
    """
    import os

    from dunetrace import Dunetrace

    endpoint = os.getenv("DUNETRACE_ENDPOINT")
    legacy = os.getenv("DUNETRACE_API_URL")
    if not endpoint and not os.getenv("DUNETRACE_DSN"):
        endpoint = legacy or "http://localhost:8001"
        if legacy:
            logger.warning(
                "Dunetrace: reading DUNETRACE_API_URL as the ingest endpoint. Set "
                "DUNETRACE_ENDPOINT to it instead, and DUNETRACE_API_URL to the "
                "Customer API; approvals cannot be granted until then."
            )
    dt = Dunetrace(endpoint=endpoint or None, api_key=os.getenv("DUNETRACE_API_KEY") or None)
    agent_id = os.getenv("DUNETRACE_AGENT_ID", "hermes")
    plugin = DunetraceHermesPlugin(dt, agent_id=agent_id)

    ctx.register_hook("pre_llm_call", plugin._pre_llm_call)
    ctx.register_hook("pre_api_request", plugin._pre_api_request)
    ctx.register_hook("post_api_request", plugin._post_api_request)
    ctx.register_hook("pre_tool_call", plugin._pre_tool_call)
    ctx.register_hook("post_tool_call", plugin._post_tool_call)
    ctx.register_hook("on_session_end", plugin._on_session_end)
