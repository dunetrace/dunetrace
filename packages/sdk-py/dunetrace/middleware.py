"""
ASGI and WSGI middleware for request-level Dunetrace run tracking.

Each HTTP request automatically opens a run, sets it as the active context
so ``get_current_run()`` works inside handlers, and closes it when the
response is sent.

ASGI (FastAPI / Starlette)::

    from dunetrace.middleware import DunetraceASGIMiddleware

    app.add_middleware(
        DunetraceASGIMiddleware,
        dt=dt,
        agent_id="my-api",
        model="gpt-4o",
    )

WSGI (Flask / Django)::

    from dunetrace.middleware import DunetraceWSGIMiddleware

    app.wsgi_app = DunetraceWSGIMiddleware(app.wsgi_app, dt=dt, agent_id="my-api")

The run opens before your handler reads the request, so its user input is only
``"POST /chat"`` unless you say where the user's text is. Pass ``user_input``, a
function of the ASGI scope (or WSGI environ) and the raw body::

    app.add_middleware(
        DunetraceASGIMiddleware,
        dt=dt,
        agent_id="my-api",
        user_input=lambda scope, body: json.loads(body)["message"],
    )

Accessing the run inside a handler::

    from dunetrace import get_current_run

    run = get_current_run()
    if run:
        run.tool_called("db_query", {"table": "users"})
        result = db.query(...)
        run.tool_responded("db_query", success=True, output_length=len(result))
"""

from __future__ import annotations

import io
import logging
from typing import Any, Callable, Iterable, List, Optional, Tuple, TYPE_CHECKING

from dunetrace.context import PendingEntry, _current_run, _pending_entry, active_run

logger = logging.getLogger("dunetrace.middleware")

if TYPE_CHECKING:
    from dunetrace.client import Dunetrace


# (scope or environ, raw body) -> the text the user sent.
UserInput = Callable[[Any, bytes], str]


def _extract(fn: UserInput, request: Any, body: bytes, fallback: str) -> str:
    """``fn``'s answer, or ``fallback`` when it has none. A health check with no
    JSON body is not an error, and an extractor must never break a request."""
    try:
        text = fn(request, body)
        return text if isinstance(text, str) and text.strip() else fallback
    except Exception:
        logger.debug("Dunetrace: user_input extractor failed", exc_info=True)
        return fallback


# Larger bodies (file uploads) are passed through unread, so that reading the
# user's message never holds more of a request in memory than this.
_MAX_BODY_BYTES = 1024 * 1024


async def _read_body(receive: Callable) -> Tuple[bytes, Callable]:
    """The request body, and a ``receive`` that plays it back to the app. Empty
    for a body over ``_MAX_BODY_BYTES``: the app gets what was read, then the rest
    straight from the server."""
    messages = []
    size = 0
    while True:
        message = await receive()
        messages.append(message)
        size += len(message.get("body") or b"")
        if size > _MAX_BODY_BYTES:
            break
        if message.get("type") != "http.request" or not message.get("more_body", False):
            break
    body = b""
    if size <= _MAX_BODY_BYTES:
        body = b"".join(m.get("body", b"") for m in messages if m.get("type") == "http.request")
    replay = iter(messages)

    async def receive_again():
        for message in replay:
            return message
        return await receive()

    return body, receive_again


def _read_wsgi_body(environ: dict) -> bytes:
    """The request body, leaving ``wsgi.input`` readable from the start again.
    Without a length the stream may never end, and over ``_MAX_BODY_BYTES`` it is
    too big to hold, so either is left alone."""
    stream = environ.get("wsgi.input")
    length = int(environ.get("CONTENT_LENGTH") or 0)
    if stream is None or not 0 < length <= _MAX_BODY_BYTES:
        return b""
    body = stream.read(length)
    environ["wsgi.input"] = io.BytesIO(body)
    return body


# ── ASGI ──────────────────────────────────────────────────────────────────────


class DunetraceASGIMiddleware:
    """
    ASGI middleware that opens a Dunetrace run for every HTTP/WebSocket request.

    The run is bound to the current async task context and accessible via
    :func:`~dunetrace.get_current_run` anywhere downstream.

    ``scope["state"]["dunetrace_run"]`` is also set for frameworks that
    surface ASGI scope state (e.g. Starlette ``request.state``).
    """

    def __init__(
        self,
        app: Callable,
        dt: "Dunetrace",
        agent_id: str,
        *,
        model: str = "unknown",
        tools: Optional[List[str]] = None,
        user_input: Optional[UserInput] = None,
    ) -> None:
        self.app = app
        self.dt = dt
        self.agent_id = agent_id
        self.model = model
        self.tools = tools or []
        self.user_input = user_input

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] not in ("http", "websocket"):
            await self.app(scope, receive, send)
            return

        method = scope.get("method", "")
        path = scope.get("path", "/")
        user_input = f"{method} {path}".strip()
        if self.user_input is not None and scope["type"] == "http":
            body, receive = await _read_body(receive)
            user_input = _extract(self.user_input, scope, body, user_input)

        with self.dt.run(
            self.agent_id,
            user_input=user_input,
            model=self.model,
            tools=self.tools,
        ) as run:
            token = _current_run.set(run)
            try:
                if "state" not in scope:
                    scope["state"] = {}
                scope["state"]["dunetrace_run"] = run
                await self.app(scope, receive, send)
                run.final_answer()
            except Exception:
                # RUN_ERRORED is emitted by dt.run() on exception propagation
                raise
            finally:
                _current_run.reset(token)


# ── WSGI ──────────────────────────────────────────────────────────────────────


class DunetraceWSGIMiddleware:
    """
    WSGI middleware that opens a Dunetrace run for every HTTP request.

    The run is bound to the current thread's context variable and accessible
    via :func:`~dunetrace.get_current_run` anywhere downstream.

    ``environ["dunetrace.run"]`` is also set for direct WSGI environ access.
    """

    def __init__(
        self,
        app: Callable,
        dt: "Dunetrace",
        agent_id: str,
        *,
        model: str = "unknown",
        tools: Optional[List[str]] = None,
        user_input: Optional[UserInput] = None,
    ) -> None:
        self.app = app
        self.dt = dt
        self.agent_id = agent_id
        self.model = model
        self.tools = tools or []
        self.user_input = user_input

    def __call__(self, environ: dict, start_response: Callable) -> Iterable[bytes]:
        method = environ.get("REQUEST_METHOD", "")
        path = environ.get("PATH_INFO", "/")
        user_input = f"{method} {path}".strip()
        if self.user_input is not None:
            try:
                body = _read_wsgi_body(environ)
            except Exception:
                logger.debug("Dunetrace: could not read the request body", exc_info=True)
                body = b""
            user_input = _extract(self.user_input, environ, body, user_input)

        with self.dt.run(
            self.agent_id,
            user_input=user_input,
            model=self.model,
            tools=self.tools,
        ) as run:
            token = _current_run.set(run)
            try:
                environ["dunetrace.run"] = run
                response = self.app(environ, start_response)
                run.final_answer()
                return response
            except Exception:
                raise
            finally:
                _current_run.reset(token)


# ── Lazy request boundaries (auto-installed) ──────────────────────────────────
#
# dt.init() installs these on FastAPI and Flask apps (dunetrace.auto). Unlike
# the middleware above, which opens a run for every request, they only mark the
# request as a run boundary: the run opens at the request's first patched LLM
# call and closes when the request ends. A health check, a static file, an
# OPTIONS preflight or any request that never calls a model produces no run.
#
# They step aside when a run is already active: a DunetraceASGIMiddleware the
# user added by hand (outermost, since add_middleware stacks outward) has opened
# one, and the request's calls attach to it -- no second, nested run.


def _close_pending(pending: PendingEntry, exc: Optional[BaseException]) -> None:
    if pending.cm is None:
        return  # the request never called a model: nothing was opened
    ctx = pending.ctx
    try:
        if isinstance(exc, Exception):
            pending.cm.__exit__(type(exc), exc, exc.__traceback__)
        else:
            if ctx is not None and ctx.exit_reason is None:
                ctx.final_answer()
            pending.cm.__exit__(None, None, None)
    except Exception:
        logger.debug("Dunetrace: closing the request run failed", exc_info=True)
    finally:
        if ctx is not None:
            ctx._closed = True


class LazyRunASGIMiddleware:
    """Marks each HTTP request as a run boundary; the run opens on the first
    LLM call. Installed automatically by ``dt.init()`` on FastAPI apps."""

    def __init__(self, app: Callable, dt: "Dunetrace", agent_id: str) -> None:
        self.app = app
        self.dt = dt
        self.agent_id = agent_id

    async def __call__(self, scope, receive, send) -> None:
        if scope.get("type") != "http" or active_run() is not None:
            await self.app(scope, receive, send)
            return
        user_input = f"{scope.get('method', '')} {scope.get('path', '/')}".strip()
        pending = PendingEntry(self.dt, self.agent_id, "http.request", user_input)
        token = _pending_entry.set(pending)
        exc: Optional[BaseException] = None
        try:
            await self.app(scope, receive, send)
        except BaseException as e:
            exc = e
            raise
        finally:
            _pending_entry.reset(token)
            _close_pending(pending, exc)


class LazyRunWSGIMiddleware:
    """WSGI counterpart of :class:`LazyRunASGIMiddleware`. Installed
    automatically by ``dt.init()`` on Flask apps."""

    def __init__(self, app: Callable, dt: "Dunetrace", agent_id: str) -> None:
        self.app = app
        self.dt = dt
        self.agent_id = agent_id

    def __call__(self, environ: dict, start_response: Callable) -> Iterable[bytes]:
        if active_run() is not None:
            return self.app(environ, start_response)
        user_input = f"{environ.get('REQUEST_METHOD', '')} {environ.get('PATH_INFO', '/')}".strip()
        pending = PendingEntry(self.dt, self.agent_id, "http.request", user_input)
        token = _pending_entry.set(pending)
        exc: Optional[BaseException] = None
        try:
            return self.app(environ, start_response)
        except BaseException as e:
            exc = e
            raise
        finally:
            _pending_entry.reset(token)
            _close_pending(pending, exc)
