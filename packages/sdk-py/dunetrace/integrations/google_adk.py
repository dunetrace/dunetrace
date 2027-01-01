"""
Dunetrace integration for Google ADK (``google-adk`` 2.17 or later, below 3).

ADK has a first-class plugin interface, so instrumentation is one
:class:`DunetracePlugin` passed to the ``Runner``: no monkey-patching and no
changes to your agents. Each ADK invocation (one ``Runner.run_async`` call)
becomes one Dunetrace run. Model calls become ``llm.called`` /
``llm.responded`` and tool calls ``tool.called`` / ``tool.responded``, for
every agent under the runner, sub-agents included.

Usage::

    from google.adk.apps import App
    from google.adk.runners import InMemoryRunner
    from dunetrace import Dunetrace
    from dunetrace.integrations.google_adk import DunetracePlugin

    dt = Dunetrace()
    app = App(
        name="my_app",
        root_agent=root_agent,
        plugins=[DunetracePlugin(dt, agent_id="my-agent", model="gemini-2.5-flash")],
    )
    runner = InMemoryRunner(app=app)

Observe-only. The run is built on :class:`~dunetrace.run_context.RunContext`,
but policies are never evaluated on it and approvals are never requested, so
a ``stop`` or ``require_approval`` policy neither raises nor sends
``policy.triggered`` here. The before-model and before-tool callbacks are where
enforcement can be wired in later.

What it records, and the trade-offs:

* Every callback catches and logs its own errors. ADK turns a plugin exception
  into a ``RuntimeError`` that stops the agent, so none may escape.
* While a model call is in flight, ``_in_framework_call`` is set, so the
  auto-instrumentation patches (``openai``, ``anthropic``, ``httpx``,
  ``requests``) do not record the same call a second time. LiteLlm's OpenAI and
  Anthropic routes both send through ``httpx``. The flag is cleared at the
  call's first response or error, and also by the next callback in the same
  context when another callback short-circuited the call.
* Model calls are paired by the ADK object their callbacks share, and the
  response names its call by index, so parallel calls keep their own tokens and
  latency. Their timestamps are the real ones.
* Tool responses are paired by name, both in ``RunContext`` and on the server.
  Two overlapping calls of one tool would otherwise swap results. So at most
  one call per tool name has an unanswered ``tool.called`` at a time. A
  same-name call that starts while another is open sends ``tool.called`` when
  the open one finishes, or together with its own ``tool.responded`` if it
  finishes first. Its ``tool.called`` timestamp and step then mark when it was
  reported, not when it started; ``latency_ms`` is still measured from the
  start. Calls that do not overlap are reported as they start.
* A cancelled model or tool call is not a failure. Its ``*.called`` event is
  kept and it gets no response.
* An invocation that is cancelled from outside gets neither
  ``after_run_callback`` nor ``on_run_error_callback`` from ADK, so its run
  has no terminal event. It is dropped from memory once it has been idle for
  ``_STALE_RUN_SECS`` with no call in flight, once a later invocation starts on
  the plugin. The next invocation in the same task is instrumented normally.

Thread/async-safe: one plugin instance can serve concurrent invocations, each
keyed by its ADK ``invocation_id``. A nested invocation (an ``AgentTool``
sharing the parent's plugins) becomes a child run via ``parent_run_id``.
"""

from __future__ import annotations

import asyncio
import contextvars
import copy
import json
import logging
import time
from dataclasses import dataclass, field
from threading import Lock
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional

try:
    from google.adk.plugins.base_plugin import BasePlugin

    _ADK_AVAILABLE = True
except ImportError:
    _ADK_AVAILABLE = False

    class BasePlugin:  # type: ignore[no-redef]
        """Stand-in so this module imports without google-adk installed."""

        def __init__(self, name: str) -> None:
            self.name = name


from dunetrace.context import _current_run, _in_framework_call
from dunetrace.detectors import PROMPT_INJECTION_DETECTOR
from dunetrace.models import AgentEvent, EventType
from dunetrace.models import agent_version as calc_version
from dunetrace.redaction import cap_text
from dunetrace.run_context import RunContext, _read_redaction_settings

if TYPE_CHECKING:
    from dunetrace.client import Dunetrace

logger = logging.getLogger("dunetrace.google_adk")

_STALE_RUN_SECS = 1800  # invocations idle this long with nothing in flight are dropped


class _ObservedRun(RunContext):
    """A run that records and never enforces.

    Policy evaluation and the approval gates are switched off here rather than
    at each call site, so nothing that reaches this run can raise
    ``PolicyViolation``, block on an approval, or send ``policy.triggered``,
    including a ``@dt.tool`` called from inside an ADK tool.
    """

    _adk_task: Optional["asyncio.Task[Any]"] = None
    _adk_tool_calls: Optional[Dict[Any, "_ToolCall"]] = None  # its invocation's open ones

    def _can_parent_adk_run(self) -> bool:
        """Whether an ADK invocation starting now can be a child of this one.

        A nested invocation is started by a running tool (AgentTool), in a task
        of its own. An abandoned run (cancelled, or its generator closed
        elsewhere) has neither: it is in this task, or a task that merely
        inherited it finds no tool call open, since ADK reports cancelled
        calls to the error callbacks.
        """
        return self._adk_task is not _current_task() and bool(self._adk_tool_calls)

    def _check_policies(self, event_type: Optional[EventType] = None) -> None:
        return None

    def _enforce_tool_approval_sync(
        self, tool_name: str, args: Any, *, match_args: Any = None
    ) -> None:
        return None

    async def _enforce_tool_approval_async(self, tool_name: str, args: Any) -> None:
        return None


@dataclass(eq=False)
class _ModelCall:
    call_index: int  # index into RunState.llm_calls, echoed as llm.responded's call_id
    started: float  # time.monotonic()
    key: Any  # the ADK object this call's callbacks share; held so id() stays unique
    pending: Dict[int, "_ModelCall"]  # the invocation's open model calls, this one included
    flag_before: bool = False  # _in_framework_call before this call set it


@dataclass(eq=False)
class _ToolCall:
    name: str
    args: Dict[str, Any]
    started: float  # time.monotonic()
    context: Any  # the ToolContext; held so an id()-based key stays unique
    reported: bool  # tool.called already sent
    cancelled: bool = False  # cancelled while still queued behind a same-name call


@dataclass(eq=False)
class _Invocation:
    run: _ObservedRun
    restore: Optional[RunContext]  # _current_run value to put back at the end
    last_activity: float = field(default_factory=time.monotonic)
    model_calls: Dict[int, _ModelCall] = field(default_factory=dict)  # id(key) -> call
    tool_calls: Dict[Any, _ToolCall] = field(default_factory=dict)  # _tool_key -> call, start order


# The model call whose before_model_callback set _in_framework_call in this
# context, until its first response or error. ADK runs the model in a copy of
# the context taken after before_model_callback, so the flag reaches the
# provider call and our reset does not have to.
_open_model_call: contextvars.ContextVar[Optional[_ModelCall]] = contextvars.ContextVar(
    "dunetrace_adk_open_model_call", default=None
)


def _release_model_flag(*, answered: bool = False) -> None:
    """Put back the _in_framework_call value from before the open model call.

    Called by the call's own response or error callback (``answered=True``),
    and by every other callback that can run after it in the same context.
    When another plugin or an agent callback short-circuits a model call, ADK
    fires neither of ours, and the flag would otherwise keep
    auto-instrumentation off for the agent's tools, its next model calls, and
    (on ADK's non-node path) the caller's own code. Such a call never reaches
    the model; its llm.called stays without a response.
    """
    call = _open_model_call.get()
    if call is None:
        return
    _in_framework_call.set(call.flag_before)
    _open_model_call.set(None)
    if not answered and call.pending.get(id(call.key)) is call:
        del call.pending[id(call.key)]


def _release_answered_flag() -> None:
    _release_model_flag(answered=True)


def _hold_model_flag(call: _ModelCall) -> None:
    call.flag_before = _in_framework_call.get()
    _in_framework_call.set(True)
    _open_model_call.set(call)


def _current_task() -> "Optional[asyncio.Task[Any]]":
    try:
        return asyncio.current_task()
    except RuntimeError:
        return None


class DunetracePlugin(BasePlugin):
    """ADK plugin that records each invocation as a Dunetrace run.

    :param client:        The Dunetrace client.
    :param agent_id:      Dunetrace agent id for every run this plugin records.
    :param system_prompt: Optional, for the agent version hash.
    :param model:         Shown on ``run.started``, and used for a model call
                          whose request names no model.
    :param tools:         Tool names, for ``run.started`` and the version hash.
    :param name:          ADK plugin name; must be unique within a runner.
    """

    def __init__(
        self,
        client: "Dunetrace",
        agent_id: str,
        system_prompt: str = "",
        model: str = "unknown",
        tools: Optional[List[str]] = None,
        name: str = "dunetrace",
    ) -> None:
        if not _ADK_AVAILABLE:
            raise ImportError(
                "google-adk is not installed. Run: pip install 'dunetrace[google-adk]'"
            )
        super().__init__(name=name)
        self._client = client
        self._agent_id = agent_id
        self._system_prompt = system_prompt
        self._model = model
        self._tools = list(tools or [])
        self._version = calc_version(system_prompt, model, self._tools)
        self._lock = Lock()
        self._runs: Dict[str, _Invocation] = {}  # ADK invocation_id -> state
        self._last_run_id: Optional[str] = None

    @property
    def last_run_id(self) -> Optional[str]:
        """Dunetrace run_id of the most recently finished invocation."""
        return self._last_run_id

    # ── ADK callbacks ─────────────────────────────────────────────────────────
    #
    # Each one does its work in a plain method under _safely(), and always
    # returns None: this plugin never changes what ADK does.

    async def before_run_callback(self, *, invocation_context: Any) -> None:
        _safely("before_run_callback", _release_model_flag)
        return _safely("before_run_callback", self._start_run, invocation_context)

    async def after_run_callback(self, *, invocation_context: Any) -> None:
        _safely("after_run_callback", _release_model_flag)
        return _safely("after_run_callback", self._finish_run, invocation_context, None)

    async def on_run_error_callback(self, *, invocation_context: Any, error: Exception) -> None:
        _safely("on_run_error_callback", _release_model_flag)
        return _safely("on_run_error_callback", self._finish_run, invocation_context, error)

    async def before_model_callback(self, *, callback_context: Any, llm_request: Any) -> None:
        _safely("before_model_callback", _release_model_flag)
        return _safely("before_model_callback", self._model_started, callback_context, llm_request)

    async def after_model_callback(self, *, callback_context: Any, llm_response: Any) -> None:
        # The first response, even a streamed fragment: the provider request
        # has gone out by then, and the rest of the stream reads from it.
        _safely("after_model_callback", _release_answered_flag)
        return _safely(
            "after_model_callback", self._model_responded, callback_context, llm_response
        )

    async def on_model_error_callback(
        self, *, callback_context: Any, llm_request: Any, error: Exception
    ) -> None:
        _safely("on_model_error_callback", _release_answered_flag)
        return _safely("on_model_error_callback", self._model_failed, callback_context, error)

    async def before_tool_callback(
        self, *, tool: Any, tool_args: Dict[str, Any], tool_context: Any
    ) -> None:
        _safely("before_tool_callback", _release_model_flag)
        return _safely("before_tool_callback", self._tool_started, tool, tool_args, tool_context)

    async def after_tool_callback(
        self, *, tool: Any, tool_args: Dict[str, Any], tool_context: Any, result: Any
    ) -> None:
        return _safely("after_tool_callback", self._tool_responded, tool_context, result)

    async def on_tool_error_callback(
        self, *, tool: Any, tool_args: Dict[str, Any], tool_context: Any, error: Exception
    ) -> None:
        return _safely("on_tool_error_callback", self._tool_failed, tool_context, error)

    # ── Runs ──────────────────────────────────────────────────────────────────

    def _start_run(self, invocation_context: Any) -> None:
        invocation_id = str(getattr(invocation_context, "invocation_id", "") or "")
        if not invocation_id:
            return
        self._sweep_stale()
        with self._lock:
            leftover = self._runs.pop(invocation_id, None)
        if leftover is not None:
            # The same invocation started again (resumed) while an earlier run
            # of it never finished: that one is over.
            self._drop(invocation_id, leftover, "restarted before it finished")

        # An explicit run never nests under a guessed one: close the implicit run
        # open in this context first, the step dt.run() takes too.
        manager = getattr(self._client, "_implicit", None)
        if manager is not None:
            manager.close_current("explicit_run_opened")

        # Nest under the run already open here, unless it is an abandoned ADK
        # run (see _ObservedRun._can_parent_adk_run).
        existing = _current_run.get(None)
        parent: Optional[RunContext] = None
        if existing is not None and not getattr(existing, "_closed", False):
            if not isinstance(existing, _ObservedRun) or existing._can_parent_adk_run():
                parent = existing

        max_chars = _read_redaction_settings(self._client)[0]
        raw_input = _content_text(getattr(invocation_context, "user_content", None))
        input_text, input_cut, input_len = cap_text(raw_input, max_chars)
        system_prompt, prompt_cut, prompt_len = cap_text(self._system_prompt, max_chars)
        run = _ObservedRun(
            client=self._client,
            agent_id=self._agent_id,
            agent_version=self._version,
            available_tools=list(self._tools),
            input_text=input_text,
            system_prompt=system_prompt,
            parent_run_id=parent.run_id if parent is not None else None,
        )
        run._adk_task = _current_task()

        payload: Dict[str, Any] = {
            "input_text": input_text,
            "system_prompt": system_prompt,
            "model": self._model,
            "tools": list(self._tools),
        }
        if input_cut:
            payload["input_text_truncated"] = True
            payload["input_text_original_length"] = input_len
        if prompt_cut:
            payload["system_prompt_truncated"] = True
            payload["system_prompt_original_length"] = prompt_len
        # Scanned on the uncapped input, as dt.run() does: the tail of a long
        # prompt is where an injection would sit.
        injection = _input_signal(raw_input, run.state)
        if injection:
            payload["injection_signal"] = injection
        self._emit_lifecycle(run, EventType.RUN_STARTED, payload, step=0)

        inv = _Invocation(run=run, restore=parent)
        run._adk_tool_calls = inv.tool_calls
        with self._lock:
            self._runs[invocation_id] = inv
        _current_run.set(run)

    def _finish_run(self, invocation_context: Any, error: Optional[BaseException]) -> None:
        invocation_id = str(getattr(invocation_context, "invocation_id", "") or "")
        with self._lock:
            inv = self._runs.pop(invocation_id, None)
        if inv is None:
            return
        # The invocation is already out of _runs, so nothing else would close
        # it: do that even when reporting its end fails.
        try:
            self._report_end(invocation_context, inv, error)
        finally:
            self._close(inv)
        self._client.flush()

    def _report_end(
        self, invocation_context: Any, inv: _Invocation, error: Optional[BaseException]
    ) -> None:
        run = inv.run
        # A tool call still open at the end (the caller stopped reading, say)
        # must not vanish: send the tool.called it is owed.
        for call in list(inv.tool_calls.values()):
            if not call.reported:
                run.tool_called(call.name, call.args, _enforce_approval=False)
        inv.tool_calls.clear()
        inv.model_calls.clear()
        run._flush_open_streams()

        run.state.current_step = run.step
        if error is None:
            exit_reason = (
                "aborted" if getattr(invocation_context, "is_aborted", False) else "final_answer"
            )
            run.exit_reason = exit_reason
            run.state.exit_reason = exit_reason
            event_type = EventType.RUN_COMPLETED
            payload: Dict[str, Any] = {
                "exit_reason": exit_reason,
                "total_steps": run.step,
                "tool_call_count": len(run.state.tool_calls),
            }
        else:
            run.state.exit_reason = "error"
            event_type = EventType.RUN_ERRORED
            payload = {
                "error_type": type(error).__name__,
                "error": _safe_str(error),
                "step_index": run.step,
            }
        stamp = getattr(self._client, "_terminal_payload", None)
        if callable(stamp):
            payload = stamp(run.run_id, payload)
        self._emit_lifecycle(run, event_type, payload, step=run.step)
        self._last_run_id = run.run_id

    def _emit_lifecycle(
        self, run: _ObservedRun, event_type: EventType, payload: dict, step: int
    ) -> None:
        self._client._emit(
            AgentEvent(
                event_type=event_type,
                run_id=run.run_id,
                agent_id=self._agent_id,
                agent_version=self._version,
                step_index=step,
                payload=payload,
                parent_run_id=run._parent_run_id,
            )
        )

    def _close(self, inv: _Invocation) -> None:
        """Make the run read as "no run" wherever a context still points at it."""
        inv.run._closed = True
        if _current_run.get(None) is inv.run:
            _current_run.set(inv.restore)

    def _drop(self, invocation_id: str, inv: _Invocation, why: str) -> None:
        logger.warning(
            "Dunetrace: dropping ADK invocation %s (run %s) without a terminal event: %s",
            invocation_id,
            inv.run.run_id,
            why,
        )
        self._close(inv)
        # Also removes the client's index entry for the run.
        unregister = getattr(self._client, "_flush_run_streams", None)
        if callable(unregister):
            unregister(inv.run.run_id)

    def _sweep_stale(self) -> None:
        """Drop invocations that never finished and have gone quiet.

        A call still in flight keeps its run: the invocation is alive and
        waiting on it. ADK reports a cancelled call to the error callbacks,
        which clears it, so a cancelled invocation does become sweepable.
        """
        cutoff = time.monotonic() - _STALE_RUN_SECS
        with self._lock:
            stale = [
                (key, inv)
                for key, inv in self._runs.items()
                if inv.last_activity < cutoff and not inv.model_calls and not inv.tool_calls
            ]
            for key, _ in stale:
                del self._runs[key]
        for key, inv in stale:
            self._drop(key, inv, f"no activity for over {_STALE_RUN_SECS}s")

    def _invocation(self, adk_context: Any) -> Optional[_Invocation]:
        invocation_id = str(getattr(adk_context, "invocation_id", "") or "")
        with self._lock:
            inv = self._runs.get(invocation_id)
        if inv is not None:
            inv.last_activity = time.monotonic()
        return inv

    # ── Model calls ───────────────────────────────────────────────────────────

    def _model_started(self, callback_context: Any, llm_request: Any) -> None:
        inv = self._invocation(callback_context)
        if inv is None:
            return
        # One EventActions object belongs to one model call and is handed to
        # its before, after and error callbacks alike.
        key = getattr(callback_context, "actions", None) or callback_context
        run = inv.run
        call = _ModelCall(
            call_index=len(run.state.llm_calls),
            started=time.monotonic(),
            key=key,
            pending=inv.model_calls,
        )
        run.llm_called(str(getattr(llm_request, "model", None) or self._model))
        inv.model_calls[id(key)] = call
        _hold_model_flag(call)

    def _pop_model_call(
        self, callback_context: Any, *, keep: bool = False
    ) -> "tuple[Optional[_Invocation], Optional[_ModelCall]]":
        inv = self._invocation(callback_context)
        if inv is None:
            return None, None
        key = getattr(callback_context, "actions", None) or callback_context
        call = inv.model_calls.get(id(key))
        if call is None or call.key is not key:
            return inv, None
        if not keep:
            del inv.model_calls[id(key)]
        return inv, call

    def _model_responded(self, callback_context: Any, llm_response: Any) -> None:
        # A streamed call reports fragments first and then one complete
        # response; only that last one is recorded. A response with no open
        # call here is one an on_model_error callback substituted, and that
        # call was already recorded as failed.
        partial = bool(getattr(llm_response, "partial", False))
        inv, call = self._pop_model_call(callback_context, keep=partial)
        if inv is None or call is None or partial:
            return
        text, finish_reason, error = _response_summary(llm_response)
        prompt, completion = _usage(llm_response)
        inv.run.llm_responded(
            completion_tokens=completion,
            prompt_tokens=prompt,
            latency_ms=_ms_since(call.started),
            finish_reason=finish_reason,
            output=text,
            error=error,
            call_index=call.call_index,
        )

    def _model_failed(self, callback_context: Any, error: BaseException) -> None:
        inv, call = self._pop_model_call(callback_context)
        if inv is None or call is None or isinstance(error, asyncio.CancelledError):
            return
        inv.run.llm_responded(
            latency_ms=_ms_since(call.started),
            finish_reason="error",
            output="",
            error=_error_text(error),
            call_index=call.call_index,
        )

    # ── Tool calls ────────────────────────────────────────────────────────────

    def _tool_started(self, tool: Any, tool_args: Dict[str, Any], tool_context: Any) -> None:
        inv = self._invocation(tool_context)
        if inv is None:
            return
        name = str(getattr(tool, "name", None) or "unknown")
        overlaps = _name_is_open(inv, name)
        call = _ToolCall(
            name=name,
            args=_snapshot(tool_args),
            started=time.monotonic(),
            context=tool_context,
            reported=not overlaps,
        )
        inv.tool_calls[_tool_key(tool_context)] = call
        if call.reported:
            inv.run.tool_called(name, call.args, _enforce_approval=False)

    def _pop_tool_call(
        self, tool_context: Any
    ) -> "tuple[Optional[_Invocation], Optional[_ToolCall]]":
        inv = self._invocation(tool_context)
        if inv is None:
            return None, None
        return inv, inv.tool_calls.pop(_tool_key(tool_context), None)

    def _tool_responded(self, tool_context: Any, result: Any) -> None:
        # No open call means on_tool_error already recorded this one, and a
        # callback supplied the result; or a callback answered it before ours ran.
        inv, call = self._pop_tool_call(tool_context)
        if inv is not None and call is not None:
            self._tool_done(inv, call, lambda: (True, None, _dump(result)))

    def _tool_failed(self, tool_context: Any, error: BaseException) -> None:
        inv = self._invocation(tool_context)
        if inv is None:
            return
        key = _tool_key(tool_context)
        call = inv.tool_calls.get(key)
        if call is None:
            return
        cancelled = isinstance(error, asyncio.CancelledError)
        if cancelled and not call.reported and _name_is_open(inv, call.name):
            # Cancelled while queued behind a same-name call that is still open.
            # Its tool.called must wait: sent now, the server would pair the open
            # call's response with it. It keeps its place in start order and is
            # reported when the open call settles.
            call.cancelled = True
            return
        del inv.tool_calls[key]
        if cancelled:
            self._tool_done(inv, call, None)
        else:
            self._tool_done(inv, call, lambda: (False, _error_text(error), ""))

    def _tool_done(
        self,
        inv: _Invocation,
        call: _ToolCall,
        outcome: "Optional[Callable[[], tuple[bool, Optional[str], str]]]",
    ) -> None:
        """Report one finished call. ``outcome`` is None for a cancelled one,
        which keeps its tool.called and gets no tool.responded."""
        run = inv.run
        latency_ms = _ms_since(call.started)
        held_slot = call.reported
        if not call.reported:
            run.tool_called(call.name, call.args, _enforce_approval=False)
        try:
            if outcome is not None:
                success, error, output = outcome()
                run.tool_responded(
                    call.name, success=success, latency_ms=latency_ms, error=error, output=output
                )
        finally:
            if held_slot:
                # This call's tool.called was the open one for its name; the oldest
                # same-name call still queued can now report its own. Done even when
                # the response above failed, so a queued call is never left behind.
                _release_name(inv, call.name)


def _name_is_open(inv: _Invocation, name: str) -> bool:
    """True when a call of ``name`` has its tool.called out and no response yet."""
    return any(c.reported and c.name == name for c in inv.tool_calls.values())


def _release_name(inv: _Invocation, name: str) -> None:
    """Report queued same-name calls once the open one has settled.

    A queued call that was cancelled is already over: it gets its tool.called
    and is dropped, so it does not hold the name's slot. The next queued call
    is then reported, if there is one.
    """
    while True:
        queued = next(
            ((k, c) for k, c in inv.tool_calls.items() if c.name == name and not c.reported),
            None,
        )
        if queued is None:
            return
        key, waiting = queued
        if waiting.cancelled:
            del inv.tool_calls[key]
        else:
            waiting.reported = True
        inv.run.tool_called(waiting.name, waiting.args, _enforce_approval=False)
        if not waiting.cancelled:
            return


# ── Helpers ───────────────────────────────────────────────────────────────────


def _safely(where: str, fn: Callable[..., Any], *args: Any) -> None:
    """Run one piece of callback work; log and swallow anything it raises."""
    try:
        fn(*args)
    except Exception as exc:
        logger.warning("Dunetrace: %s failed: %s", where, exc, exc_info=True)
    return None


def _tool_key(tool_context: Any) -> Any:
    """ADK's function-call id, unique per call; failing that, the ToolContext
    object, which ADK hands to one call's before, after and error callbacks."""
    call_id = getattr(tool_context, "function_call_id", None)
    return ("call", call_id) if call_id else ("context", id(tool_context))


def _input_signal(text: str, state: Any) -> Any:
    """The injection detector's evidence for the raw user text, or None.

    The same check dt.run() makes before it emits run.started. Telemetry only,
    so a failing scan is logged and skipped.
    """
    if not text:
        return None
    try:
        signal = PROMPT_INJECTION_DETECTOR.check_input(text, state)
    except Exception:
        logger.debug("Dunetrace: injection scan failed", exc_info=True)
        return None
    return signal.evidence if signal else None


def _ms_since(started: float) -> int:
    return int((time.monotonic() - started) * 1000)


def _error_text(error: BaseException) -> str:
    return f"{type(error).__name__}: {_safe_str(error)}"


def _safe_str(error: BaseException) -> str:
    """``str(error)``, or a placeholder when the exception cannot format itself."""
    try:
        return str(error)
    except Exception:
        return f"<unprintable {type(error).__name__}>"


def _snapshot(args: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """The arguments as they are now. ADK hands the same objects to the tool,
    which may change them before a queued call's tool.called is sent."""
    copied: Dict[str, Any] = {}
    for key, value in (args or {}).items():
        try:
            copied[key] = copy.deepcopy(value)
        except Exception:
            copied[key] = value
    return copied


def _content_text(content: Any) -> str:
    """Joined text of a google.genai ``Content``, thought parts left out."""
    parts = getattr(content, "parts", None) or []
    return "".join(
        p.text
        for p in parts
        if isinstance(getattr(p, "text", None), str) and not getattr(p, "thought", False)
    )


def _response_summary(llm_response: Any) -> "tuple[str, Optional[str], Optional[str]]":
    """``(output_text, finish_reason, error)`` for one complete LlmResponse.

    A response carrying function calls reports ``tool_calls``, as the other
    integrations do: Gemini says ``STOP`` there, and an empty ``STOP`` is what
    the empty-response detectors look for.
    """
    content = getattr(llm_response, "content", None)
    text = _content_text(content)
    parts = getattr(content, "parts", None) or []
    raw = getattr(llm_response, "finish_reason", None)
    raw = getattr(raw, "value", raw)
    finish_reason: Optional[str] = str(raw) if raw else None
    if any(getattr(p, "function_call", None) is not None for p in parts):
        finish_reason = "tool_calls"
    code = getattr(llm_response, "error_code", None)
    message = getattr(llm_response, "error_message", None)
    error = ": ".join(str(x) for x in (code, message) if x) or None
    if error and finish_reason is None:
        finish_reason = "error"
    return text, finish_reason, error


def _usage(llm_response: Any) -> "tuple[int, int]":
    """``(prompt, completion)`` tokens; 0 when not reported.

    Thinking tokens are counted once, in ``completion``, and not sent again as
    ``reasoning_tokens``: COST_SPIKE and the run token totals add the two.
    """
    usage = getattr(llm_response, "usage_metadata", None)

    def _count(name: str) -> int:
        value = getattr(usage, name, None)
        return value if isinstance(value, int) and not isinstance(value, bool) else 0

    prompt = _count("prompt_token_count") + _count("tool_use_prompt_token_count")
    completion = _count("candidates_token_count")
    thoughts = _count("thoughts_token_count")
    # Cost is estimated from completion tokens alone, so they must include the
    # thinking. Native Gemini and ADK's Claude models report it outside the
    # candidates; LiteLlm and Apigee report it inside. The total tells which.
    if _count("total_token_count") >= prompt + completion + thoughts:
        completion += thoughts
    return prompt, completion


def _dump(result: Any) -> str:
    """The tool result as text. Never raises: a value that defeats both json
    and str() is described by its type, so the response is still sent."""
    if isinstance(result, str):
        return result
    try:
        return json.dumps(result, default=str, ensure_ascii=False)
    except Exception:
        pass
    try:
        return str(result)
    except Exception:
        return f"<unserializable {type(result).__name__}>"
