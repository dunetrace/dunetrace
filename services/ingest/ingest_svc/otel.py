"""
OTLP/HTTP trace → Dunetrace event mapper.

Converts OpenTelemetry spans into Dunetrace IngestEvent dicts that can be
written directly to the events table via the existing insert_events() path.

Supported instrumentation libraries:
  - opentelemetry-instrumentation-openai   (OpenAI SDK)
  - opentelemetry-instrumentation-anthropic
  - opentelemetry-instrumentation-langchain (LangChain / LangGraph)
  - traceloop-sdk (OpenLLMetry — Gen AI semantic conventions)
  - Any OTel SDK instrumentation following Gen AI semconv

Span → event mapping:
  Root span (no parent)     → run.started + run.completed / run.errored
                              (ONLY when the root is present in this batch —
                              exporters batch by time, not by trace, so a long
                              run arrives split across requests and only the
                              batch carrying the root can open and close it)
  LLM spans                 → llm.called + llm.responded
  Tool spans                → tool.called + tool.responded
  Retrieval / vector spans  → retrieval.called + retrieval.responded
  Other / lifecycle spans   → skipped (covered by root span)

Each OTLP request is treated as a self-contained batch. Spans are sorted by
startTimeUnixNano and assigned sequential step_index values.
"""

from __future__ import annotations

import base64
import json
import logging
import time
import uuid
from typing import Any

from ingest_svc.config import settings

logger = logging.getLogger("dunetrace.ingest.otel")

# ── Protobuf decoding ──────────────────────────────────────────────────────────
#
# google.protobuf.json_format.MessageToDict() already produces the exact
# proto3 JSON mapping for an ExportTraceServiceRequest — which IS the OTLP/
# HTTP JSON wire format (resourceSpans/scopeSpans/spans, startTimeUnixNano as
# a string, attributes as {key, value: {stringValue: ...}} — the same shape
# otlp_to_events() below already expects from a JSON request body). So no
# separate protobuf-specific mapper is needed; only one wrinkle needs fixing
# up afterward: MessageToDict base64-encodes `bytes` fields (traceId/spanId/
# parentSpanId are `bytes` in the .proto schema), but the OTLP spec's own
# JSON convention — and everything in this module — represents them as plain
# hex strings, not base64. _fix_ids_to_hex() corrects that in place.


def protobuf_to_resource_spans(raw: bytes) -> list[dict]:
    """Parse an application/x-protobuf ExportTraceServiceRequest body into
    the same resourceSpans list[dict] shape otlp_to_events() expects from
    JSON. Raises on malformed protobuf — callers should catch and 400."""
    from google.protobuf.json_format import MessageToDict
    from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import (
        ExportTraceServiceRequest,
    )

    req = ExportTraceServiceRequest()
    req.ParseFromString(raw)
    # use_integers_for_enums is REQUIRED, not a preference. Proto3 JSON renders
    # an enum as its NAME, so status.code came out as "STATUS_CODE_ERROR" while
    # otlp_to_events() compares it to the integer 2 (the shape the OTLP/JSON
    # spec uses and every JSON fixture sends). The comparison was therefore
    # always false on this path: every errored root span mapped to run.completed
    # and every failed tool span to success=True. Protobuf is the default for
    # OTLPSpanExporter and the OTel Collector — the reason this path exists — so
    # error-driven detection (RETRY_STORM, CASCADING_TOOL_FAILURE,
    # FIRST_STEP_FAILURE) was silently dead for every collector-fed tenant.
    body = MessageToDict(req, use_integers_for_enums=True)
    resource_spans = body.get("resourceSpans", [])
    _fix_ids_to_hex(resource_spans)
    return resource_spans


def _fix_ids_to_hex(resource_spans: list[dict]) -> None:
    for rs in resource_spans:
        for scope_span in rs.get("scopeSpans", []):
            for span in scope_span.get("spans", []):
                for key in ("traceId", "spanId", "parentSpanId"):
                    value = span.get(key)
                    if value:
                        span[key] = base64.b64decode(value).hex()


# ── Attribute helpers ──────────────────────────────────────────────────────────


def _val(v: dict) -> Any:
    """Extract a Python value from an OTLP AnyValue dict."""
    if "stringValue" in v:
        return v["stringValue"]
    if "intValue" in v:
        return int(v["intValue"])  # intValue is often a string in JSON
    if "doubleValue" in v:
        return float(v["doubleValue"])
    if "boolValue" in v:
        return bool(v["boolValue"])
    if "arrayValue" in v:
        return [_val(x) for x in v["arrayValue"].get("values", [])]
    if "kvlistValue" in v:
        return {kv["key"]: _val(kv["value"]) for kv in v["kvlistValue"].get("values", [])}
    return None


def _attr(attrs: list[dict], key: str, default: Any = None) -> Any:
    """Look up a single attribute by key from an OTLP attribute list."""
    for a in attrs:
        if a.get("key") == key:
            return _val(a.get("value", {}))
    return default


def _attrs(attrs: list[dict]) -> dict[str, Any]:
    """Flatten an OTLP attribute list to a plain dict."""
    return {a["key"]: _val(a.get("value", {})) for a in attrs if "key" in a}


# ── Span classification ────────────────────────────────────────────────────────

# Signals that identify LLM provider spans in the span name
_LLM_NAME_TOKENS = {
    "openai",
    "anthropic",
    "gemini",
    "claude",
    "gpt",
    "cohere",
    "mistral",
    "bedrock",
    "ollama",
    "llm",
    "chat",
    "completion",
    "gen_ai",
    "langfuse",
    "together",
    "groq",
}
_TOOL_NAME_TOKENS = {"tool", "function_call", "function"}
_RETRIEVAL_TOKENS = {
    "retrieval",
    "retrieve",
    "vector",
    "search",
    "embed",
    "rag",
    "pinecone",
    "weaviate",
    "chroma",
    "qdrant",
    "milvus",
    "faiss",
}
_LIFECYCLE_TOKENS = {
    "agent",
    "chain",
    "executor",
    "graph",
    "workflow",
    "pipeline",
    "run",
    "invoke",
    "arun",
    "ainvoke",
}


def _classify(name: str, ad: dict[str, Any]) -> str:
    """Classify a span as 'llm' | 'tool' | 'retrieval' | 'lifecycle' | 'skip'.

    Attribute-first: Gen AI / OpenLLMetry semantic conventions are definitive.
    Falls back to span name token matching.
    """
    # ── Attribute-based (definitive) ──────────────────────────────────────────
    if (
        ad.get("gen_ai.system")
        or ad.get("gen_ai.provider.name")  # current GenAI convention; gen_ai.system is deprecated
        or ad.get("gen_ai.request.model")
        or ad.get("llm.request.model")
        or ad.get("llm.vendor")
    ):
        return "llm"

    if ad.get("tool.name") or ad.get("gen_ai.tool.name"):
        return "tool"

    if (
        ad.get("retrieval.index_name")
        or ad.get("vector_db.vendor")
        or ad.get("vector_db.collection_name")
    ):
        return "retrieval"

    # ── Name-based (fallback) ─────────────────────────────────────────────────
    low = name.lower()
    tokens = set(low.replace(".", " ").replace("-", " ").replace("_", " ").split())

    if tokens & _LLM_NAME_TOKENS or any(t in low for t in _LLM_NAME_TOKENS):
        return "llm"
    if tokens & _TOOL_NAME_TOKENS or any(t in low for t in _TOOL_NAME_TOKENS):
        return "tool"
    if any(t in low for t in _RETRIEVAL_TOKENS):
        return "retrieval"
    if tokens & _LIFECYCLE_TOKENS or any(t in low for t in _LIFECYCLE_TOKENS):
        return "lifecycle"

    return "skip"


# ── Time helpers ───────────────────────────────────────────────────────────────


def _ns(ns: str | int | None) -> float:
    """Convert nanosecond timestamp (possibly a string) to Unix float seconds."""
    if not ns:
        return time.time()
    return int(ns) / 1_000_000_000


def _latency_ms(start_ns: Any, end_ns: Any) -> int | None:
    s, e = int(start_ns or 0), int(end_ns or 0)
    return round((e - s) / 1_000_000) if e > s else None


def _is_root(span: dict) -> bool:
    pid = span.get("parentSpanId", "")
    return not pid or set(pid) <= {"0"}


def _trace_to_uuid(trace_id: str) -> str:
    """Map a 32-hex OTel traceId to UUID string format."""
    t = trace_id.replace("-", "").zfill(32)[:32]
    return f"{t[0:8]}-{t[8:12]}-{t[12:16]}-{t[16:20]}-{t[20:32]}"


# ── Content extraction ───────────────────────────────────────────────────────────
#
# Content (LLM output, tool args/result, retrieved docs) lives under different
# attribute keys across instrumentation libraries. Each helper tries the Gen AI
# semconv keys first, then the widely-used OpenLLMetry / Traceloop keys. A
# non-string value (a kvlist or array) is JSON-serialized so it survives as the
# string the Dunetrace event schema expects. Detectors read this content
# (TOOL_LOOP dedups on args, TOOL_ARGUMENT_FABRICATION and the content-injection
# detectors read output text), so populating it is fidelity, not decoration.


def _as_text(value: Any) -> str:
    if value is None or value == "":
        return ""
    if isinstance(value, str):
        return value
    try:
        return json.dumps(value, default=str)
    except Exception:
        return str(value)


def _truncate(text: str) -> str:
    """Cap a content string at OTLP_MAX_ATTR_CHARS so one oversized span can't
    bloat storage. Truncation is silent; length-based detectors still see a
    representative prefix."""
    limit = settings.OTLP_MAX_ATTR_CHARS
    return text[:limit] if limit and len(text) > limit else text


def _first_present(ad: dict[str, Any], keys: tuple[str, ...]) -> str:
    for key in keys:
        text = _as_text(ad.get(key))
        if text:
            return _truncate(text)
    return ""


def _messages_content(value: Any) -> str:
    """Extract text from the gen_ai.output.messages / gen_ai.input.messages
    structure (current GenAI convention, emitted by Traceloop and newer OTel
    content capture): a list of messages, each with a `parts` list of
    {type, content}. Accepts a JSON string or an already-parsed list."""
    try:
        data = json.loads(value) if isinstance(value, str) else value
    except Exception:
        return ""
    if not isinstance(data, list):
        return ""
    texts: list[str] = []
    for msg in data:
        if not isinstance(msg, dict):
            continue
        parts = msg.get("parts")
        if isinstance(parts, list):
            for part in parts:
                if isinstance(part, dict) and part.get("content"):
                    texts.append(str(part["content"]))
        elif msg.get("content"):
            texts.append(str(msg["content"]))
    return " ".join(t for t in texts if t)


def _llm_output_text(ad: dict[str, Any]) -> str:
    text = _first_present(
        ad,
        (
            "gen_ai.completion",
            "gen_ai.completion.0.content",
            "gen_ai.response.0.content",
            "traceloop.entity.output",
            "llm.completions",
        ),
    )
    if text:
        return text
    # Structured form (Traceloop's current output, and OTel content capture):
    # the assistant reply lives under gen_ai.output.messages as message parts.
    messages = ad.get("gen_ai.output.messages")
    if messages:
        return _truncate(_messages_content(messages))
    return ""


_TOOL_ARG_KEYS = (
    "gen_ai.tool.call.arguments",
    "tool.arguments",
    "tool.parameters",
    "traceloop.entity.input",
    "input.value",
)


def _tool_args_raw_length(ad: dict[str, Any]) -> int:
    """Length of the tool arguments BEFORE truncation.

    `_truncate` caps stored args at OTLP_MAX_ATTR_CHARS (8192 by default), which
    is below OVERSIZED_TOOL_ARGUMENTS' threshold — so a detector measuring
    `len(args)` could never fire on an OTel-ingested run, and would understate
    the payload even if it did. Recording the real length keeps length-based
    detection honest without storing the whole payload.
    """
    for key in _TOOL_ARG_KEYS:
        text = _as_text(ad.get(key))
        if text:
            return len(text)
    return 0


def _tool_args(ad: dict[str, Any]) -> str:
    return _first_present(
        ad,
        (
            "gen_ai.tool.call.arguments",
            "tool.arguments",
            "tool.parameters",
            "traceloop.entity.input",
            "input.value",
        ),
    )


def _tool_output(ad: dict[str, Any]) -> str:
    return _first_present(
        ad,
        (
            "gen_ai.tool.call.result",
            "tool.result",
            "traceloop.entity.output",
            "output.value",
        ),
    )


def _retrieval_content(ad: dict[str, Any]) -> str:
    return _first_present(
        ad,
        (
            "retrieval.documents",
            "db.query.results",
            "traceloop.entity.output",
        ),
    )


# ── Core converter ─────────────────────────────────────────────────────────────


def otlp_to_events(
    resource_spans: list[dict],
    agent_id_override: str | None = None,
    agent_version_override: str | None = None,
    batch_id: str | None = None,
) -> list[dict]:
    """
    Convert an OTLP resourceSpans payload into Dunetrace event dicts.

    Returns a flat list of event dicts compatible with insert_events().
    One OTLP request can yield events for multiple traces / runs.

    Each resourceSpan and each trace is processed in isolation (own
    try/except) — a single malformed resource or trace is logged and
    skipped rather than raising and losing every other valid trace in the
    same batch. A real OTel Collector batches spans from many concurrent
    runs into one export; one bad one shouldn't cost the rest.
    """
    batch_id = batch_id or str(uuid.uuid4())

    # Collect spans per traceId, preserving resource metadata
    traces: dict[str, dict] = {}

    for rs in resource_spans:
        try:
            res_attrs = _attrs(rs.get("resource", {}).get("attributes", []))
            # `or`, not .get(default): a present-but-empty service.name would
            # otherwise become agent_id="" and fail IngestEvent's min_length,
            # sinking the whole batch. Fall back to a placeholder instead.
            agent_id = agent_id_override or res_attrs.get("service.name") or "unknown-agent"
            version = agent_version_override or res_attrs.get("service.version") or "unknown"

            for scope_span in rs.get("scopeSpans", []):
                for span in scope_span.get("spans", []):
                    tid = span.get("traceId", "") or str(uuid.uuid4()).replace("-", "")
                    if tid not in traces:
                        traces[tid] = {
                            "agent_id": agent_id,
                            "agent_version": version,
                            "spans": [],
                        }
                    traces[tid]["spans"].append(span)
        except Exception as exc:
            logger.warning(
                "OTLP: skipping malformed resourceSpan. batch_id=%s error=%s", batch_id, exc
            )

    events: list[dict] = []

    for trace_id, trace in traces.items():
        try:
            events.extend(_events_for_trace(trace_id, trace))
        except Exception as exc:
            logger.warning(
                "OTLP: skipping malformed trace %s. batch_id=%s error=%s", trace_id, batch_id, exc
            )

    return events


def _events_for_trace(trace_id: str, trace: dict) -> list[dict]:
    """Build the run.started/.../run.completed|errored event sequence for
    one trace's spans. Raises on malformed span data — otlp_to_events()
    catches it per-trace so one bad trace doesn't affect the others."""
    events: list[dict] = []
    run_id = _trace_to_uuid(trace_id)
    agent_id = trace["agent_id"]
    version = trace["agent_version"]

    # Sort chronologically
    spans = sorted(trace["spans"], key=lambda s: int(s.get("startTimeUnixNano") or 0))

    # The ROOT span decides whether this batch closes a run.
    #
    # OTel exporters batch by size and time, never by trace — Python's
    # BatchSpanProcessor defaults to a 5s schedule delay, the Collector's batch
    # processor to 200ms — and a root span ends AFTER all its children. So any
    # agent run longer than the batch delay arrives split across several export
    # requests. Treating each request as a self-contained run (and falling back
    # to spans[0] when no root was present) synthesised a completed run per
    # request, so one real trace became several completed runs sharing a run_id.
    #
    # A batch with no root carries only the leaf events. The run is opened and
    # closed by whichever batch actually holds the root, which is the one that
    # knows when it started and how it ended.
    root = next((sp for sp in spans if _is_root(sp)), None)
    has_root = root is not None

    root_ad = _attrs(root.get("attributes", [])) if has_root else {}
    started_ts = _ns(root.get("startTimeUnixNano")) if has_root else 0.0
    ended_ts = (_ns(root.get("endTimeUnixNano")) or time.time()) if has_root else 0.0
    errored = root.get("status", {}).get("code") == 2 if has_root else False

    # Infer model from root span if present (some frameworks attach it there)
    root_model = root_ad.get("gen_ai.request.model") or root_ad.get("llm.request.model") or ""

    def _ev(event_type: str, step: int, ts: float, payload: dict) -> dict:
        return {
            "event_type": event_type,
            "run_id": run_id,
            "agent_id": agent_id,
            "agent_version": version,
            "step_index": step,
            "timestamp": ts,
            "payload": payload,
            # Raw OTel trace_id, not the lossy _trace_to_uuid() conversion
            # used for run_id — external evaluation integrations (Langfuse/
            # LangSmith/Braintrust) correlate against the real trace_id.
            "trace_id": trace_id,
        }

    if has_root:
        events.append(
            _ev(
                "run.started",
                0,
                started_ts,
                {
                    "model": root_model,
                    "tools": [],
                    "source": "otlp",
                },
            )
        )

    step = 1
    for span in spans:
        ad = _attrs(span.get("attributes", []))
        name = span.get("name", "")
        kind = _classify(name, ad)

        # The root span usually just bounds the run (an agent/chain container) and
        # is skipped. But many real emitters (a bare chat.completions.create with
        # no surrounding agent span) emit a single span that IS the LLM call and
        # has no parent. When the root classifies as a real operation, translate
        # it too so that LLM call isn't lost; when it's a lifecycle span, skip it.
        if span is root and kind not in ("llm", "tool", "retrieval"):
            continue

        start_ts = _ns(span.get("startTimeUnixNano"))
        end_ts = _ns(span.get("endTimeUnixNano")) or time.time()
        lat_ms = _latency_ms(span.get("startTimeUnixNano"), span.get("endTimeUnixNano"))
        span_ok = span.get("status", {}).get("code") != 2
        start_ts = _ns(span.get("startTimeUnixNano"))
        end_ts = _ns(span.get("endTimeUnixNano")) or time.time()
        lat_ms = _latency_ms(span.get("startTimeUnixNano"), span.get("endTimeUnixNano"))
        span_ok = span.get("status", {}).get("code") != 2

        if kind == "llm":
            # Model resolution: the requested model, then the response model
            # (differs on a fallback), then OpenLLMetry's llm.request.model, then
            # the root span's. gen_ai.system is the PROVIDER (openai, anthropic),
            # not the model — it must never be used as the model value.
            model = (
                ad.get("gen_ai.request.model")
                or ad.get("gen_ai.response.model")
                or ad.get("llm.request.model")
                or root_model
                or ""
            )
            # Accept both Gen AI semconv (input/output) and OpenLLMetry (prompt/completion)
            prompt_tok = int(
                ad.get("gen_ai.usage.input_tokens") or ad.get("llm.usage.prompt_tokens") or 0
            )
            completion_tok = int(
                ad.get("gen_ai.usage.output_tokens") or ad.get("llm.usage.completion_tokens") or 0
            )
            finish_reasons = ad.get("gen_ai.response.finish_reasons") or []
            finish_reason = (
                finish_reasons[0]
                if isinstance(finish_reasons, list) and finish_reasons
                else ad.get("llm.response.finish_reason") or "stop"
            )
            output_text = _llm_output_text(ad)

            events.append(
                _ev(
                    "llm.called",
                    step,
                    start_ts,
                    {
                        "model": model,
                        "prompt_tokens": prompt_tok,
                    },
                )
            )
            responded = {
                "model": model,
                "prompt_tokens": prompt_tok,
                "completion_tokens": completion_tok,
                "finish_reason": finish_reason,
                "latency_ms": lat_ms,
                # Character length of the output when we captured the text; fall
                # back to the token count when the emitter sent no output text.
                "output_length": len(output_text) if output_text else completion_tok,
            }
            if output_text:
                responded["output"] = output_text
            events.append(_ev("llm.responded", step, end_ts, responded))

        elif kind == "tool":
            tool_name = (
                ad.get("tool.name")
                or ad.get("gen_ai.tool.name")
                or ad.get("traceloop.entity.name")
                or name
            )
            tool_args = _tool_args(ad)
            tool_output = _tool_output(ad)

            called = {"tool_name": tool_name}
            if tool_args:
                # Real args matter: TOOL_LOOP dedups on (tool, args), so an empty
                # args string across repeated calls can false-fire the loop
                # detector. Populating it keeps that detection honest.
                called["args"] = tool_args
                # The stored string is capped at OTLP_MAX_ATTR_CHARS; this is how
                # long it actually was. OVERSIZED_TOOL_ARGUMENTS reads it.
                called["args_length"] = _tool_args_raw_length(ad)
            events.append(_ev("tool.called", step, start_ts, called))

            responded = {
                "tool_name": tool_name,
                "success": span_ok,
                "latency_ms": lat_ms,
                "output_length": len(tool_output),
            }
            if tool_output:
                responded["output"] = tool_output
            # Same key the SDK sends: RETRY_STORM and UNREAD_TOOL_ERROR report it
            # as the reason the call failed.
            error_text = "" if span_ok else _as_text(span.get("status", {}).get("message"))
            if error_text:
                responded["error"] = _truncate(error_text)
            events.append(_ev("tool.responded", step, end_ts, responded))

        elif kind == "retrieval":
            index = (
                ad.get("retrieval.index_name")
                or ad.get("vector_db.collection_name")
                or ad.get("db.name")
                or name
            )
            result_count = int(ad.get("retrieval.result_count") or ad.get("db.result_count") or 0)
            top_score = ad.get("retrieval.top_score")
            content = _retrieval_content(ad)

            events.append(
                _ev(
                    "retrieval.called",
                    step,
                    start_ts,
                    {
                        "index_name": index,
                    },
                )
            )
            responded = {
                "index_name": index,
                "result_count": result_count,
                "top_score": top_score,
                "latency_ms": lat_ms,
            }
            if content:
                responded["content"] = content
            events.append(_ev("retrieval.responded", step, end_ts, responded))

        else:
            # lifecycle / skip — not a distinct Dunetrace event type
            step -= 1  # don't consume a step slot

        step += 1

    if has_root:
        events.append(
            _ev(
                "run.errored" if errored else "run.completed",
                step,
                ended_ts,
                {"exit_reason": "error" if errored else "completed"},
            )
        )

    return events
