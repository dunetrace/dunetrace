"""
LangChain callback handler. Plug it into any agent and it auto-instruments everything:

    from dunetrace import Dunetrace
    from dunetrace.integrations.langchain import DunetraceCallbackHandler

    dt = Dunetrace()
    callback = DunetraceCallbackHandler(dt, agent_id="my-agent")

    agent = create_react_agent(llm, tools, prompt="...")
    result = agent.invoke(
        {"messages": [("human", user_input)]},
        config={"callbacks": [callback]},
    )

No changes to agent code needed. Works with LangChain 1.x, LangGraph, and ainvoke().
For older AgentExecutor setups, pass the handler to AgentExecutor(callbacks=[...]) instead.

Runtime policies registered via ``dt.add_policy(...)`` are evaluated on every
LLM/tool call routed through this handler, exactly as they are for the manual
``dt.run(...)`` context manager — a ``stop`` policy raises ``PolicyViolation``,
which propagates out of the callback and halts the LangChain/LangGraph run
before the tool/LLM call it would have guarded actually executes.

Thread-safe: a single handler instance can be shared across concurrent invoke() calls.
Each invocation is tracked by LangChain's root run_id, so parallel calls don't collide.

Note: this handler sets ``run_inline = True``. LangChain's callback manager would
otherwise dispatch a sync handler for ainvoke() through
``run_in_executor(None, partial(copy_context().run, event, ...))``, giving every
callback a fresh context copy — which silently broke ``get_current_run()`` inside
tools and made the ContextVar reset raise on every async run. Running inline puts
the hooks in the awaiting task's own context instead. No async variants are needed
either way; see the comment on ``run_inline`` below for the full reasoning.
"""

from __future__ import annotations

import logging
import time
import uuid
from dataclasses import dataclass, field
from threading import Lock
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Set

try:
    try:
        from langchain_core.callbacks.base import (
            BaseCallbackHandler,
        )  # langchain >= 0.2
    except ImportError:
        from langchain.callbacks.base import BaseCallbackHandler  # langchain < 0.2
    _LANGCHAIN_AVAILABLE = True
except ImportError:
    _LANGCHAIN_AVAILABLE = False
    BaseCallbackHandler = object  # type: ignore[assignment,misc]

from dunetrace.context import _current_run, active_run
from dunetrace.models import agent_version as calc_version
from dunetrace.policies import ApprovalDenied, PolicyViolation

if TYPE_CHECKING:
    from dunetrace.client import Dunetrace

logger = logging.getLogger("dunetrace.langchain")

# Exceptions that ARE the feature: every hook re-raises these and swallows the rest.
_ENFORCEMENT = (PolicyViolation, ApprovalDenied)


_STALE_RUN_SECS = 1800  # runs not completed after 30 min are pruned


@dataclass
class _RunCtx:
    """State for one active agent invocation.

    ``dt_ctx`` is a real ``RunContext`` (the same object ``dt.run(...)`` yields) —
    step/tool_call_count are exposed as properties over it rather than tracked
    separately, so LLM/tool events routed through it are policy-checked exactly
    like the manual instrumentation path.
    """

    run_id: str
    dt_ctx: Any  # RunContext — typed Any to avoid a hard import cycle at class-definition time
    agent_id: str = ""
    owns_run: bool = True  # False when dt_ctx is an ambient dt.run() we merely attached to
    llm_start_time: Optional[float] = None
    model: str = ""
    children: Set[str] = field(default_factory=set)  # child lc_run_ids
    start_time: float = field(default_factory=time.time)
    child_steps: Dict[str, int] = field(default_factory=dict)  # lc_run_id → step_index at call time
    child_tool_names: Dict[str, str] = field(
        default_factory=dict
    )  # lc_run_id → tool_name at call time
    child_retrieval_indexes: Dict[str, str] = field(default_factory=dict)
    ctx_token: Any = field(default=None, repr=False)  # _current_run reset token

    @property
    def step(self) -> int:
        return self.dt_ctx.step

    @property
    def tool_call_count(self) -> int:
        return len(self.dt_ctx.state.tool_calls)


class DunetraceCallbackHandler(BaseCallbackHandler):  # type: ignore[misc]
    """
    LangChain callback handler that translates LangChain events into Dunetrace events.

    ``on_chain_start`` fires for every chain node (AgentExecutor, LLMChain, tool chains, etc.).
    Only the outermost chain per invocation is treated as the Dunetrace run boundary, identified
    by LangChain's root run_id. Sub-chain events are attributed back to the root automatically.

    Thread-safe: one instance may be shared across concurrent invocations. Each LangChain root
    run_id maps to an independent _RunCtx, so concurrent calls don't collide.
    """

    # LangChain's callback manager logs-and-swallows exceptions raised inside a
    # handler unless raise_error is True (see callbacks/manager.py::handle_event).
    # Our hooks already swallow anything unexpected internally (see _safe_call) —
    # the only exceptions ever allowed to escape a hook are _ENFORCEMENT: a
    # 'stop' policy's PolicyViolation and a refused approval's ApprovalDenied.
    # Raising out of on_tool_start is also what keeps the tool from running.
    raise_error = True

    # Run this handler in the caller's own context rather than a thread-pool
    # copy. On the async path LangChain otherwise dispatches a *sync* handler via
    #   run_in_executor(None, partial(copy_context().run, event, ...))
    # (callbacks/manager.py), giving every callback a fresh context copy. Two
    # things broke as a result, both async-only and both silent:
    #
    #   1. `_current_run.set()` in on_chain_start landed in a copy that was
    #      discarded the moment the callback returned, so get_current_run()
    #      returned None inside tools for the whole run — the documented way to
    #      reach the run from a tool simply did not work under ainvoke().
    #   2. The matching reset in _cleanup then raised "Token was created in a
    #      different Context" on every run.
    #
    # run_inline=True takes manager.py's `elif handler.run_inline:` branch, which
    # calls the hook directly in the awaiting task's context. Safe here because
    # every hook is non-blocking: buffer appends, dict ops under a short lock,
    # and flush() defaults to block=False. Inline handlers are also awaited
    # before the non-inline gather, so Dunetrace observes a callback slightly
    # earlier than a co-registered handler; nothing here depends on that order.
    run_inline = True

    def __init__(
        self,
        client: "Dunetrace",
        agent_id: Optional[str] = None,
        system_prompt: str = "",
        model: str = "unknown",
        tools: Optional[List[str]] = None,
    ) -> None:
        """
        :param agent_id: Default agent_id for runs this handler opens itself.
            Optional — when omitted, each run resolves its own agent_id via
            the tiered scheme in :mod:`dunetrace.integrations._agent_resolution`
            (ambient ``dt.run()`` → per-call ``config.metadata["agent_id"]`` →
            ``default_agent_id`` → loud fallback). Passing it explicitly here
            is equivalent to always supplying that same default.
        """
        if not _LANGCHAIN_AVAILABLE:
            raise ImportError("langchain is not installed. Run: pip install 'dunetrace[langchain]'")
        super().__init__()
        self._client = client
        self._agent_id = agent_id  # may be None — resolved per-run in on_chain_start
        self._model = model
        self._version = calc_version(system_prompt, model, tools or [])
        self._tools = tools or []

        # Per-invocation state, keyed by LangChain root run_id.
        self._lock: Lock = Lock()
        self._runs: Dict[str, _RunCtx] = {}  # root_lc_run_id → ctx
        self._lc_parent: Dict[str, str] = {}  # any_lc_run_id  → root_lc_run_id
        self._last_run_id: Optional[str] = None  # Dunetrace run_id of the last completed root run

    @property
    def last_run_id(self) -> Optional[str]:
        """Dunetrace run_id of the most recently completed root invocation."""
        return self._last_run_id

    # ── Internal helpers ──────────────────────────────────────────────────────

    def _ctx(self, kwargs: dict) -> Optional[_RunCtx]:
        """Look up the RunCtx for this callback by walking parent_run_id → root.

        Falls back to the ambient dt.run() context (if one is active) when no
        tracked root is found. This is what makes LLM/tool events attach
        correctly even when on_chain_start never fires — which happens
        whenever this handler is only attached at the LLM/tool leaf level
        (auto_instrument()'s LangChain patch injects it into
        BaseChatModel/BaseTool calls directly, not into the top-level
        chain/agent invoke, so on_chain_start is never triggered for it).
        Every leaf call within the same dt.run() block resolves the same
        ambient RunContext. Keep its callback state on that run so start/end
        callbacks share child mappings without retaining completed ambient runs.
        """
        with self._lock:
            for key in ("parent_run_id", "run_id"):
                lc_id = str(kwargs.get(key) or "")
                if not lc_id:
                    continue
                root = self._lc_parent.get(lc_id) or (lc_id if lc_id in self._runs else None)
                if root and root in self._runs:
                    return self._runs[root]
        ambient = active_run()
        if ambient is not None and not getattr(ambient, "_dt_langchain_handler_owned", False):
            with self._lock:
                contexts = getattr(ambient, "_dt_langchain_contexts", None)
                if contexts is None:
                    contexts = ambient._dt_langchain_contexts = {}
                if self not in contexts:
                    contexts[self] = _RunCtx(
                        run_id=ambient.run_id,
                        dt_ctx=ambient,
                        agent_id=ambient.agent_id,
                        owns_run=False,
                    )
                return contexts[self]
        return None

    def _register_child(self, child_lc_id: str, parent_lc_id: str) -> None:
        """Map a sub-chain/tool run_id back to its root so _ctx() can find it later."""
        with self._lock:
            root = self._lc_parent.get(parent_lc_id, parent_lc_id)
            if root in self._runs:
                self._lc_parent[child_lc_id] = root
                self._runs[root].children.add(child_lc_id)

    def _safe_emit(
        self, event_type: Any, ctx: _RunCtx, payload: dict, step: Optional[int] = None
    ) -> None:
        """Emit one run-lifecycle/retrieval event, swallowing any exception so the
        agent is never broken. Only used for events with no policy semantics
        (RUN_STARTED/COMPLETED/ERRORED). LLM/tool events go through _safe_call
        instead so policies registered via add_policy() actually get evaluated.
        """
        # A terminal closes the run, so any stream the caller abandoned must
        # report itself FIRST — otherwise _StreamProxy.__del__ fires at GC time
        # and emits llm.responded for a run the detector has already processed
        # (a completed run never re-enters the poll), so the tokens the customer
        # paid for are lost. dt.run() does this in its own finally; these
        # integrations build a RunContext directly and emit their own terminal,
        # so the flush has to live on the shared emit path rather than at each
        # call site, where it was simply forgotten. It is idempotent per stream.
        try:
            from dunetrace.models import EventType as _ET

            if event_type in (_ET.RUN_COMPLETED, _ET.RUN_ERRORED):
                flush = getattr(ctx, "_flush_open_streams", None)
                if callable(flush):
                    flush()
        except Exception:  # never let stream bookkeeping break the terminal
            pass
        try:
            from dunetrace.models import AgentEvent

            self._client._emit(
                AgentEvent(
                    event_type=event_type,
                    run_id=ctx.run_id,
                    agent_id=ctx.agent_id,
                    agent_version=self._version,
                    step_index=step if step is not None else ctx.step,
                    payload=payload,
                )
            )
        except Exception as exc:
            logger.warning("Dunetrace: failed to emit %s: %s", event_type, exc)

    def _safe_call(self, fn, *args: Any, **kwargs: Any) -> None:
        """Call a RunContext hook (tool_called/llm_called/tool_responded/...).

        These are the calls that make policies registered via add_policy() take
        effect — RunContext evaluates policies internally after each one and
        raises PolicyViolation for a 'stop' action, and tool_called raises
        ApprovalDenied when a require_approval gate is not granted. Both are
        deliberate control-flow signals and must propagate: swallowing
        ApprovalDenied here ran the tool a human had just denied. Any other exception
        is swallowed (with a warning) so a bug in Dunetrace itself can never
        break the wrapped agent.
        """
        try:
            fn(*args, **kwargs)
        except _ENFORCEMENT:
            raise
        except Exception as exc:
            logger.warning("Dunetrace: %s failed: %s", getattr(fn, "__name__", fn), exc)

    # ── LangChain hooks ───────────────────────────────────────────────────────

    def on_chain_start(self, serialized: Dict, inputs: Dict, **kwargs: Any) -> None:
        try:
            lc_run_id = str(kwargs.get("run_id") or "")
            parent_lc_id = str(kwargs.get("parent_run_id") or "")

            with self._lock:
                is_root = not parent_lc_id or (
                    parent_lc_id not in self._runs and parent_lc_id not in self._lc_parent
                )

            if not is_root:
                self._register_child(lc_run_id, parent_lc_id)
                return

            # Prune stale runs before adding a new one.
            self._sweep_stale()

            # Tier 1: an ambient dt.run() is already open — attach to it
            # instead of opening a nested run of our own. LLM/tool events
            # below route through ctx.dt_ctx either way, so they land on
            # whichever run this resolves to; only run-lifecycle events
            # (RUN_STARTED/COMPLETED/ERRORED) are skipped when we don't own it,
            # since the ambient dt.run() block already emits those itself.
            #
            # Only a genuine dt.run() counts here — a RunContext this same
            # handler opened for an earlier invocation (tagged below) doesn't,
            # so an invocation that outlives its own on_chain_end (e.g. a test
            # that doesn't call it, or an interrupted invocation elsewhere in
            # the same thread) can never be mistaken for an ambient wrap by
            # some *other* invocation that happens to run next.
            ambient_run = active_run()
            if ambient_run is not None and not getattr(
                ambient_run, "_dt_langchain_handler_owned", False
            ):
                ctx = _RunCtx(
                    run_id=ambient_run.run_id,
                    dt_ctx=ambient_run,
                    agent_id=ambient_run.agent_id,
                    owns_run=False,
                )
                with self._lock:
                    self._runs[lc_run_id] = ctx
                    self._lc_parent[lc_run_id] = lc_run_id
                return

            user_input = str(inputs.get("input", ""))
            if not user_input and "messages" in inputs:
                msgs = inputs["messages"]
                last = msgs[-1] if msgs else None
                if isinstance(last, (list, tuple)):
                    user_input = str(last[1]) if len(last) > 1 else ""
                elif last is not None and hasattr(last, "content"):
                    user_input = str(last.content)

            # Tiers 2-4: no ambient run, so resolve an agent_id and open one
            # of our own. Tier 2 (per-call override) comes from this specific
            # invocation's config.metadata; tier 3 falls back to whatever this
            # handler was constructed with.
            from dunetrace.integrations._agent_resolution import resolve_agent_id

            metadata = kwargs.get("metadata") or {}
            agent_id = resolve_agent_id(
                per_call_agent_id=metadata.get("agent_id"),
                default_agent_id=self._agent_id,
                integration="langchain",
            )

            # A real RunContext — the same object dt.run(...) yields. Routing
            # LLM/tool events through it below (instead of emitting AgentEvents
            # directly) is what makes add_policy()'d policies actually evaluate.
            # Use the LangChain run_id as the Dunetrace run_id so it matches any
            # other tracing system correlated to the same run.
            from dunetrace.run_context import RunContext

            dt_ctx = RunContext(
                client=self._client,
                agent_id=agent_id,
                agent_version=self._version,
                available_tools=self._tools,
                input_text=user_input,
                run_id=lc_run_id or str(uuid.uuid4()),
            )
            dt_ctx._dt_langchain_handler_owned = True  # see tier-1 check above

            ctx = _RunCtx(run_id=dt_ctx.run_id, dt_ctx=dt_ctx, agent_id=agent_id, owns_run=True)
            with self._lock:
                self._runs[lc_run_id] = ctx
                self._lc_parent[lc_run_id] = lc_run_id

            # Expose the active run via get_current_run() for tool callbacks.
            ctx.ctx_token = _current_run.set(dt_ctx)

            from dunetrace.models import EventType

            self._safe_emit(
                EventType.RUN_STARTED,
                ctx,
                {
                    "input_text": user_input,
                    "tools": self._tools,
                    "model": self._model,
                },
            )
        except Exception as exc:
            logger.warning("Dunetrace: on_chain_start failed: %s", exc)

    def on_chain_end(self, outputs: Dict, **kwargs: Any) -> None:
        try:
            lc_run_id = str(kwargs.get("run_id") or "")
            with self._lock:
                ctx = self._runs.get(lc_run_id)  # only fires for roots
            if not ctx:
                return

            if ctx.owns_run:
                # Ambient dt.run() runs emit their own RUN_COMPLETED on exit —
                # emitting one here too would double-count the run boundary.
                from dunetrace.models import EventType

                self._safe_emit(
                    EventType.RUN_COMPLETED,
                    ctx,
                    {
                        "exit_reason": "final_answer",
                        "total_steps": ctx.step,
                        "tool_call_count": ctx.tool_call_count,
                    },
                )
            self._last_run_id = ctx.run_id
            try:
                self._cleanup(lc_run_id)
            finally:
                # The end-of-run flush barrier must survive a cleanup failure:
                # short-lived processes rely on it having run before exit.
                self._client.flush()
        except Exception as exc:
            logger.warning("Dunetrace: on_chain_end failed: %s", exc)

    def on_chain_error(self, error: Exception, **kwargs: Any) -> None:
        try:
            lc_run_id = str(kwargs.get("run_id") or "")
            with self._lock:
                ctx = self._runs.get(lc_run_id)
            if not ctx:
                return

            if ctx.owns_run:
                # Ambient dt.run() runs emit their own RUN_ERRORED on exit —
                # emitting one here too would double-count the run boundary.
                from dunetrace.models import EventType

                payload: Dict[str, Any] = {
                    "error_type": type(error).__name__,
                    "error": str(error),
                }
                if isinstance(error, PolicyViolation):
                    # Mirror dt.run()'s own RUN_ERRORED payload shape for a stopped run.
                    payload["exit_reason"] = "policy_violation"
                    payload["policy_name"] = error.policy_name

                self._safe_emit(EventType.RUN_ERRORED, ctx, payload)
            try:
                self._cleanup(lc_run_id)
            finally:
                self._client.flush()
        except Exception as exc:
            logger.warning("Dunetrace: on_chain_error failed: %s", exc)

    @staticmethod
    def _model_name(serialized: Dict, kwargs: Dict) -> str:
        """Extract the actual model string from LangChain's serialized dict.
        serialized['name'] is the class name (e.g. 'ChatOpenAI'), not the model.
        The real model lives in serialized['kwargs']['model_name'] or
        invocation_params['model_name'], or as a kwarg metadata field."""
        kw = serialized.get("kwargs") or {}
        model = (
            kw.get("model_name")
            or kw.get("model")
            or (kwargs.get("invocation_params") or {}).get("model_name")
            or serialized.get("name", "unknown")
        )
        return str(model)

    def on_llm_start(self, serialized: Dict, prompts: List[str], **kwargs: Any) -> None:
        """Fires for text-completion LLMs. Chat models use on_chat_model_start."""
        try:
            ctx = self._ctx(kwargs)
            if not ctx:
                return
            model = self._model_name(serialized, kwargs)
            if not ctx.model:
                ctx.model = model
            ctx.llm_start_time = time.time()
            self._safe_call(ctx.dt_ctx.llm_called, model)
        except _ENFORCEMENT:
            raise
        except Exception as exc:
            logger.warning("Dunetrace: on_llm_start failed: %s", exc)

    def on_chat_model_start(
        self, serialized: Dict, messages: List[List[Any]], **kwargs: Any
    ) -> None:
        """Fires for chat models. on_llm_start does NOT fire for these."""
        try:
            ctx = self._ctx(kwargs)
            if not ctx:
                return
            model = self._model_name(serialized, kwargs)
            if not ctx.model:
                ctx.model = model
            ctx.llm_start_time = time.time()
            self._safe_call(ctx.dt_ctx.llm_called, model)
        except _ENFORCEMENT:
            raise
        except Exception as exc:
            logger.warning("Dunetrace: on_chat_model_start failed: %s", exc)

    def on_llm_end(self, response: Any, **kwargs: Any) -> None:
        try:
            ctx = self._ctx(kwargs)
            if not ctx:
                return

            latency_ms = int((time.time() - ctx.llm_start_time) * 1000) if ctx.llm_start_time else 0
            ctx.llm_start_time = None

            gen = response.generations[0][0] if response.generations else None
            output_text = gen.text if gen else ""

            # Token counts: try llm_output (LangChain ≤0.1), then usage_metadata (0.3+).
            # Both may be absent for streaming runs depending on provider.
            prompt_tokens = completion_tokens = reasoning_tokens = None
            if hasattr(response, "llm_output") and response.llm_output:
                usage = response.llm_output.get("token_usage", {})
                prompt_tokens = usage.get("prompt_tokens")
                completion_tokens = usage.get("completion_tokens")
                details = usage.get("completion_tokens_details") or {}
                reasoning_tokens = details.get("reasoning_tokens")
            if prompt_tokens is None and gen:
                msg = getattr(gen, "message", None)
                meta = getattr(msg, "usage_metadata", None) if msg else None
                if meta:
                    prompt_tokens = meta.get("input_tokens")
                    completion_tokens = meta.get("output_tokens")
                    details = meta.get("output_token_details") or {}
                    reasoning_tokens = details.get("reasoning")

            finish_reason = (
                gen.generation_info.get("finish_reason", "stop")
                if gen and gen.generation_info
                else "stop"
            )

            self._safe_call(
                ctx.dt_ctx.llm_responded,
                completion_tokens=completion_tokens or 0,
                reasoning_tokens=reasoning_tokens or 0,
                latency_ms=latency_ms,
                finish_reason=finish_reason,
                output=output_text,
                output_length=len(output_text),
                prompt_tokens=prompt_tokens or 0,
            )
            self._client.flush()
        except _ENFORCEMENT:
            raise
        except Exception as exc:
            logger.warning("Dunetrace: on_llm_end failed: %s", exc)

    def on_llm_error(self, error: Exception, **kwargs: Any) -> None:
        try:
            ctx = self._ctx(kwargs)
            if not ctx:
                return
            ctx.llm_start_time = None
            self._safe_call(
                ctx.dt_ctx.llm_responded,
                finish_reason="error",
                output="",
                output_length=0,
                latency_ms=0,
                error=str(error),
            )
        except _ENFORCEMENT:
            raise
        except Exception as exc:
            logger.warning("Dunetrace: on_llm_error failed: %s", exc)

    def on_tool_start(self, serialized: Dict, input_str: str, **kwargs: Any) -> None:
        """Fires in LangGraph (prebuilt react agent). on_agent_action does NOT fire there."""
        try:
            ctx = self._ctx(kwargs)
            if not ctx:
                return
            lc_run_id = str(kwargs.get("run_id") or "")
            if lc_run_id:
                self._register_child(lc_run_id, str(kwargs.get("parent_run_id") or ""))
            tool_name = serialized.get("name", kwargs.get("name", "unknown"))
            inputs = kwargs.get("inputs")
            tool_input = inputs if isinstance(inputs, dict) else input_str
            self._safe_call(
                ctx.dt_ctx.tool_called, tool_name, {"input": tool_input}, _input_wrapper=True
            )
            if lc_run_id:
                ctx.child_steps[lc_run_id] = ctx.step
                ctx.child_tool_names[lc_run_id] = tool_name
        except _ENFORCEMENT:
            raise
        except Exception as exc:
            logger.warning("Dunetrace: on_tool_start failed: %s", exc)

    def on_agent_action(self, action: Any, **kwargs: Any) -> None:
        """Fires in AgentExecutor (LangChain < 1.x). on_tool_start does NOT fire there."""
        try:
            ctx = self._ctx(kwargs)
            if not ctx:
                return
            self._safe_call(
                ctx.dt_ctx.tool_called,
                action.tool,
                {"input": action.tool_input},
                _input_wrapper=True,
            )
        except _ENFORCEMENT:
            raise
        except Exception as exc:
            logger.warning("Dunetrace: on_agent_action failed: %s", exc)

    def on_tool_end(self, output: str, **kwargs: Any) -> None:
        try:
            ctx = self._ctx(kwargs)
            if not ctx:
                return
            lc_run_id = str(kwargs.get("run_id") or "")
            ctx.child_steps.pop(lc_run_id, None)
            tool_name = kwargs.get("name") or ctx.child_tool_names.pop(lc_run_id, "")

            # LangChain calls on_tool_end instead of on_tool_error when
            # handle_tool_error=True (AgentExecutor) or handle_tool_errors=True
            # (LangGraph ToolNode, the default). In that case the error is passed
            # as kwargs["error"] so we can still report success=False.
            error = kwargs.get("error")
            if error is not None:
                self._safe_call(
                    ctx.dt_ctx.tool_responded,
                    tool_name,
                    success=False,
                    error=str(error),
                )
            else:
                self._safe_call(
                    ctx.dt_ctx.tool_responded,
                    tool_name,
                    success=True,
                    output_length=len(str(output)),
                )
            self._client.flush()
        except _ENFORCEMENT:
            raise
        except Exception as exc:
            logger.warning("Dunetrace: on_tool_end failed: %s", exc)

    def on_tool_error(self, error: Exception, **kwargs: Any) -> None:
        try:
            ctx = self._ctx(kwargs)
            if not ctx:
                return
            lc_run_id = str(kwargs.get("run_id") or "")
            ctx.child_steps.pop(lc_run_id, None)
            tool_name = kwargs.get("name") or ctx.child_tool_names.pop(lc_run_id, "")

            self._safe_call(
                ctx.dt_ctx.tool_responded,
                tool_name,
                success=False,
                error=str(error),
            )
            self._client.flush()
        except _ENFORCEMENT:
            raise
        except Exception as exc:
            logger.warning("Dunetrace: on_tool_error failed: %s", exc)

    def on_retriever_start(self, serialized: Dict, query: str, **kwargs: Any) -> None:
        try:
            ctx = self._ctx(kwargs)
            if not ctx:
                return
            lc_run_id = str(kwargs.get("run_id") or "")
            if lc_run_id:
                self._register_child(lc_run_id, str(kwargs.get("parent_run_id") or ""))
            # Retrieval isn't a policy-evaluated trigger (see RunContext._emit's
            # advance-and-check list), so this stays on _safe_emit rather than
            # delegating to a dt_ctx method — but step now lives on the real
            # RunContext, so it's bumped there directly rather than on a local
            # counter (ctx.step has no setter; it's a read-through property).
            ctx.dt_ctx.step += 1
            if lc_run_id:
                ctx.child_steps[lc_run_id] = ctx.step
            index_name = serialized.get(
                "name",
                (
                    serialized.get("id", ["unknown"])[-1]
                    if isinstance(serialized.get("id"), list)
                    else "unknown"
                ),
            )
            if lc_run_id:
                ctx.child_retrieval_indexes[lc_run_id] = index_name or "unknown"
            from dunetrace.models import EventType

            self._safe_emit(
                EventType.RETRIEVAL_CALLED,
                ctx,
                {
                    "index_name": index_name,
                    "query": query,
                },
            )
        except Exception as exc:
            logger.warning("Dunetrace: on_retriever_start failed: %s", exc)

    def on_retriever_end(self, documents: Any, **kwargs: Any) -> None:
        try:
            ctx = self._ctx(kwargs)
            if not ctx:
                return
            lc_run_id = str(kwargs.get("run_id") or "")
            step = ctx.child_steps.pop(lc_run_id, None)
            docs = list(documents) if documents else []
            result_count = len(docs)

            # Extract best similarity score from document metadata if available.
            top_score: Optional[float] = None
            for doc in docs:
                meta = getattr(doc, "metadata", {}) or {}
                score = meta.get("score") or meta.get("relevance_score") or meta.get("similarity")
                if score is not None:
                    top_score = max(top_score or 0.0, float(score))

            from dunetrace.models import EventType

            self._safe_emit(
                EventType.RETRIEVAL_RESPONDED,
                ctx,
                {
                    "index_name": ctx.child_retrieval_indexes.pop(lc_run_id, "unknown"),
                    "result_count": result_count,
                    "top_score": top_score,
                },
                step=step,
            )
        except Exception as exc:
            logger.warning("Dunetrace: on_retriever_end failed: %s", exc)

    def on_retriever_error(self, error: Exception, **kwargs: Any) -> None:
        try:
            ctx = self._ctx(kwargs)
            if not ctx:
                return
            lc_run_id = str(kwargs.get("run_id") or "")
            step = ctx.child_steps.pop(lc_run_id, None)
            from dunetrace.models import EventType

            self._safe_emit(
                EventType.RETRIEVAL_RESPONDED,
                ctx,
                {
                    "index_name": ctx.child_retrieval_indexes.pop(lc_run_id, "unknown"),
                    "result_count": 0,
                    "top_score": None,
                    "error": str(error),
                },
                step=step,
            )
        except Exception as exc:
            logger.warning("Dunetrace: on_retriever_error failed: %s", exc)

    # ── Internal ──────────────────────────────────────────────────────────────

    def _cleanup(self, root_lc_run_id: str) -> None:
        """Remove all state for a completed or errored invocation. O(k) where k = child count."""
        with self._lock:
            ctx = self._runs.pop(root_lc_run_id, None)
            self._lc_parent.pop(root_lc_run_id, None)
            if ctx:
                for child_id in ctx.children:
                    self._lc_parent.pop(child_id, None)
        if ctx is not None:
            self._reset_ctx_token(ctx)

    def _reset_ctx_token(self, ctx: _RunCtx) -> None:
        """Restore _current_run, tolerating a token from another context.

        run_inline=True keeps the common path in one context, but the stale
        sweep can still reach a run started on a different thread (the handler
        is explicitly shared across concurrent invocations), and a token from
        there cannot be reset here. Same guard as
        integrations/openai_agents.py::_reset_ctx_token: only restore when the
        var still holds *our* run, and treat a cross-context token as a no-op
        rather than letting it abort the caller. Leaving the value in place is
        harmless — the ContextVar is task-local.
        """
        if ctx.ctx_token is None:
            return
        try:
            current = _current_run.get(None)
            if current is not None and current.run_id == ctx.run_id:
                _current_run.reset(ctx.ctx_token)
        except ValueError:
            pass
        finally:
            ctx.ctx_token = None

    def _sweep_stale(self) -> None:
        """Remove runs that started more than _STALE_RUN_SECS ago and never completed.
        Called on each new on_chain_start so no background thread is needed."""
        cutoff = time.time() - _STALE_RUN_SECS
        with self._lock:
            stale = [k for k, ctx in self._runs.items() if ctx.start_time < cutoff]
        for root_id in stale:
            logger.warning(
                "Dunetrace: pruning stale run %s (started >%ds ago)",
                root_id,
                _STALE_RUN_SECS,
            )
            try:
                self._cleanup(root_id)
            except Exception as exc:
                # A sweep runs inside on_chain_start. Letting one stale entry
                # raise aborted the whole incoming invocation before it was
                # registered, so that invocation emitted nothing at all.
                logger.warning("Dunetrace: pruning stale run %s failed: %s", root_id, exc)

    def _reset(self) -> None:
        """Clear all state (e.g. for testing). Not needed in normal usage."""
        with self._lock:
            self._runs.clear()
            self._lc_parent.clear()
