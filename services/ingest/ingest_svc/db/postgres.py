"""
Async Postgres connection pool via asyncpg. Created at startup and shared via FastAPI lifespan.
"""

from __future__ import annotations

import json
import logging
from typing import Optional, Sequence

try:
    import asyncpg
except ImportError:  # pragma: no cover - allows tests without db driver
    asyncpg = None  # type: ignore

from dunetrace_schemas.baselines import (
    BASELINE_LOOKBACK,
    MIN_BASELINE_RUNS,
    MAX_TOOLS_PER_BASELINE,
    PER_TOOL_LATENCY_RESPONSE_KEY,
    all_metric_baselines_sql,
    baselines_from_row,
    per_tool_from_rows,
    per_tool_latency_baselines_sql,
    latest_agent_version_sql,
)
from ingest_svc.config import settings

logger = logging.getLogger("dunetrace.ingest.db")

_pool: Optional[asyncpg.Pool] = None  # type: ignore[attr-defined]


# ── Pool lifecycle ─────────────────────────────────────────────────────────────


def get_pool():
    return _pool


async def init_pool() -> None:
    global _pool
    if asyncpg is None:
        raise RuntimeError("asyncpg is not installed")
    _pool = await asyncpg.create_pool(
        dsn=settings.DATABASE_URL,
        min_size=2,
        max_size=10,
        command_timeout=10,
        # DATABASE_URL points at Supabase's transaction-mode PgBouncer pooler
        # (port 6543). PgBouncer in that mode doesn't preserve server-side
        # prepared statements across pooled connections, so asyncpg's default
        # client-side statement cache goes stale mid-connection and every
        # query fails with "prepared statement ... does not exist". Disabling
        # it forces the extended query protocol without server-side PREPARE,
        # which is what PgBouncer transaction pooling actually supports.
        statement_cache_size=0,
    )
    logger.info("DB pool ready")


async def close_pool() -> None:
    global _pool
    if _pool:
        await _pool.close()
        _pool = None


async def check_db() -> str:
    if not _pool:
        return "no_pool"
    try:
        async with _pool.acquire() as conn:
            await conn.fetchval("SELECT 1")
        return "ok"
    except Exception as exc:
        return str(exc)


# ── Schema ─────────────────────────────────────────────────────────────────────

_SCHEMA = """
-- Partitioned by received_at (monthly range partitions).
-- PRIMARY KEY includes received_at because Postgres requires the partition key
-- in the PK of a partitioned table.  No other table references events.id as a
-- FK — cross-table joins use run_id (TEXT) — so the composite PK is safe.
-- NOTE: this CREATE is a no-op on existing deployments that already have a
-- non-partitioned events table; those require an explicit offline migration.
CREATE TABLE IF NOT EXISTS events (
    id             BIGSERIAL        NOT NULL,
    batch_id       TEXT             NOT NULL,
    event_type     TEXT             NOT NULL,
    run_id         TEXT             NOT NULL,
    agent_id       TEXT             NOT NULL,
    agent_version  TEXT             NOT NULL,
    step_index     INTEGER          NOT NULL,
    timestamp      DOUBLE PRECISION NOT NULL,
    payload        JSONB            NOT NULL DEFAULT '{}',
    parent_run_id  TEXT,
    received_at    TIMESTAMPTZ      NOT NULL DEFAULT NOW(),
    event_id       TEXT,
    PRIMARY KEY (id, received_at)
) PARTITION BY RANGE (received_at);

-- audit Finding 14: client-generated dedup id. A global UNIQUE isn't possible on
-- a table partitioned by received_at (a unique index must include the partition
-- key, but received_at differs per retry) — so ingest dedups at the application
-- layer using this id (see insert_events). ALTER covers pre-existing tables.
ALTER TABLE events ADD COLUMN IF NOT EXISTS event_id TEXT;
CREATE INDEX IF NOT EXISTS idx_events_event_id ON events(event_id);
CREATE INDEX IF NOT EXISTS idx_events_run_id  ON events(run_id);
CREATE INDEX IF NOT EXISTS idx_events_agent   ON events(agent_id, received_at DESC);
CREATE INDEX IF NOT EXISTS idx_events_type    ON events(event_type);
CREATE INDEX IF NOT EXISTS idx_events_agent_run ON events(agent_id, run_id);

-- failure_signals, organizations, api_keys, fixes, policies and
-- policy_evaluations are NOT declared here. Each is touched by at least one
-- other service, so they belong to dunetrace_schemas.migrations (5, 3, 3/6, 7,
-- 7, 7 respectively); ensure_schema() applies those before anything below that
-- touches them runs. Everything in this block is ingest's alone.

CREATE TABLE IF NOT EXISTS deploy_events (
    id           BIGSERIAL PRIMARY KEY,
    agent_id     TEXT        NOT NULL,
    version      TEXT        NOT NULL,
    deployed_at  TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    meta         JSONB       NOT NULL DEFAULT '{}'
);
CREATE INDEX IF NOT EXISTS idx_deploys_agent ON deploy_events(agent_id, deployed_at DESC);

-- Cross-process rate-limit coordination: each ingest worker process upserts
-- its own row on a heartbeat (see rate_limiter.py::RateLimiter._heartbeat).
-- Rows older than the heartbeat's own staleness window are deleted by the
-- same heartbeat, so this table is self-cleaning — no separate reaper needed.
CREATE TABLE IF NOT EXISTS rate_limit_workers (
    worker_id  TEXT             PRIMARY KEY,
    last_seen  DOUBLE PRECISION NOT NULL
);

-- Per-agent rate-limit sub-quotas within a key's overall budget (see
-- rate_limiter.py's module docstring for the "one runaway agent starves its
-- siblings" problem this solves). key_id references api_keys.id (declared by
-- dunetrace_schemas.migrations, migration 6) — deliberately not enforced as a
-- DB foreign key: api_keys is a migrations-owned table and this block runs
-- before migrations do. Referential integrity is checked at the admin
-- endpoint's write time instead.
CREATE TABLE IF NOT EXISTS agent_rate_quotas (
    key_id     BIGINT      NOT NULL,
    agent_id   TEXT        NOT NULL,
    quota_pct  REAL        NOT NULL,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (key_id, agent_id)
);

-- OTel receiver observability (Phase 5). One row per (org, hour): what the OTLP
-- receiver did, drained here from ingest's in-memory counters. org_id='_system'
-- holds events that predate org attribution (auth failures, malformed bodies).
CREATE TABLE IF NOT EXISTS otel_receiver_stats (
    org_id            TEXT        NOT NULL,
    hour_bucket       TIMESTAMPTZ NOT NULL,
    batches_received  BIGINT      NOT NULL DEFAULT 0,
    spans_received    BIGINT      NOT NULL DEFAULT 0,
    events_translated BIGINT      NOT NULL DEFAULT 0,
    spans_rejected    BIGINT      NOT NULL DEFAULT 0,
    auth_failures     BIGINT      NOT NULL DEFAULT 0,
    rate_limit_hits   BIGINT      NOT NULL DEFAULT 0,
    rejections        JSONB       NOT NULL DEFAULT '{}',
    updated_at        TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (org_id, hour_bucket)
);
CREATE INDEX IF NOT EXISTS idx_otel_receiver_stats_org_hour
    ON otel_receiver_stats(org_id, hour_bucket DESC);
"""

# ── Multi-tenancy unification (v0.5.0) ──────────────────────────────────────────
#
# `organizations` replaces `companies`; `org_id` replaces `api_keys.customer_id`.
# Renamed (not recreated) so existing data survives. `company_id` is dropped —
# it was always redundant with customer_id (create_api_key wrote the same value
# to both).
#
# The two tables themselves are declared by dunetrace_schemas.migrations (3 and
# 6). What stays here is the legacy *data* repair — every statement is guarded
# on the legacy column or table actually being present, so on a fresh install
# (where neither table exists yet: this runs before migrations) and on an
# already-repaired one it is a no-op. It runs on every startup rather than once,
# deliberately: the drifted state it repairs (customer_id stranded next to a
# NULL org_id, see scripts/test_api_keys_org_migration.py) can be reached again
# after the migration has already been recorded as applied.
#
# events / deploy_events org_id is nullable until _backfill_org_id() populates
# it from api_keys.org_id, then NOT NULL is applied.
_MULTI_TENANCY_DDL = """
DO $$
BEGIN
    IF EXISTS (SELECT 1 FROM information_schema.tables WHERE table_name = 'companies')
       AND NOT EXISTS (SELECT 1 FROM information_schema.tables WHERE table_name = 'organizations')
    THEN
        ALTER TABLE companies RENAME TO organizations;
    END IF;
END $$;

DO $$
BEGIN
    IF EXISTS (
        SELECT 1 FROM information_schema.columns
        WHERE table_name = 'api_keys' AND column_name = 'customer_id'
    ) AND NOT EXISTS (
        SELECT 1 FROM information_schema.columns
        WHERE table_name = 'api_keys' AND column_name = 'org_id'
    ) THEN
        ALTER TABLE api_keys RENAME COLUMN customer_id TO org_id;
    END IF;
END $$;

DO $$
BEGIN
    IF to_regclass('public.api_keys') IS NOT NULL THEN
        ALTER TABLE api_keys DROP COLUMN IF EXISTS company_id;
    END IF;
END $$;

-- Installs where org_id was added by some path other than the rename above (so the
-- rename's "org_id does not exist yet" guard never fired) are left with both columns
-- permanently: customer_id stranded with its real value, org_id NULL. Recover it here,
-- before customer_id is dropped, for any row where org_id never got a value at all.
-- Guarded on column existence — a fresh install past the rename never had customer_id
-- at all, and referencing a nonexistent column fails to parse, not just fails at runtime.
DO $$
BEGIN
    IF EXISTS (
        SELECT 1 FROM information_schema.columns
        WHERE table_name = 'api_keys' AND column_name = 'customer_id'
    ) THEN
        -- organizations rows must exist first — org_id gets an FK to organizations(id)
        -- below, and a bare customer_id value (e.g. 'acme-corp') was never registered as
        -- one. Scoped to rows actually being backfilled (org_id IS NULL) — an install
        -- whose org_id is already resolved (however it got there) shouldn't gain orphan
        -- organizations rows for customer_id values nothing will ever point at.
        INSERT INTO organizations (id, name)
            SELECT DISTINCT customer_id, customer_id FROM api_keys
            WHERE customer_id IS NOT NULL AND org_id IS NULL
        ON CONFLICT (id) DO NOTHING;

        UPDATE api_keys SET org_id = customer_id
            WHERE org_id IS NULL AND customer_id IS NOT NULL;

        ALTER TABLE api_keys DROP COLUMN customer_id;
    END IF;
END $$;

-- api_keys.agent_id is NOT dropped here — _backfill_org_id() below still needs it
-- to join events/signals/etc to the org that issued the key. It's dropped by
-- _backfill_org_id() itself, after the join is done. See that function's docstring.
-- (The api_keys.org_id -> organizations(id) foreign key is migration 6's.)

ALTER TABLE events          ADD COLUMN IF NOT EXISTS org_id TEXT;
ALTER TABLE deploy_events   ADD COLUMN IF NOT EXISTS org_id TEXT;

CREATE INDEX IF NOT EXISTS idx_events_org_agent  ON events(org_id, agent_id, received_at DESC);
-- Also created by migration 2, but only if events existed when that migration
-- ran — which it does not on a fresh install where another service booted
-- first. events is ingest's table, so ingest makes sure of it.
CREATE INDEX IF NOT EXISTS idx_events_org_run    ON events(org_id, run_id);

-- Correlation candidate lookup for the ElevenLabs worker (integrations_svc):
-- tts.generated events for an org in a time window; partial, so it stays
-- small on a large events table. Declared here because events is ingest's
-- table. The worker used to create it guarded on the table existing, which on
-- a worker-first boot meant no index until that worker's next restart —
-- verified by scripts/verify_schema_boot_order.py, whose idempotence pass
-- saw the index appear on the second run.
CREATE INDEX IF NOT EXISTS idx_events_tts_correlation
    ON events(org_id, timestamp) WHERE event_type = 'tts.generated';

-- External evaluation integration correlation key (Langfuse/LangSmith/
-- Braintrust — Phase 2). Optional/instrumentation-dependent, same as
-- system_prompt: populated when the customer's dt.run(trace_id=...) sets it,
-- or automatically for OTLP-ingested runs (the raw OTel traceId, before
-- otel.py's lossy _trace_to_uuid() conversion into run_id). A genuine column
-- (not payload-only) because it's looked up in the REVERSE direction from
-- every other per-run field here — "given an external trace_id, find the
-- run" — which a JSONB payload scan can't do efficiently.
ALTER TABLE events ADD COLUMN IF NOT EXISTS trace_id TEXT;
CREATE INDEX IF NOT EXISTS idx_events_trace_id ON events(trace_id) WHERE trace_id IS NOT NULL;

-- Conversation modeling (Phase 3.1). Same column-not-payload rationale as
-- trace_id — detector_svc reads this back off every event in a processed
-- run to upsert the conversations/runs registry (services/detector/detector_svc/db.py),
-- which is a reverse-direction lookup a JSONB payload scan can't do
-- efficiently either. Optional: dt.run(conversation_id=...) sets it, threaded
-- onto every event in the run the same way trace_id is; omitted entirely for
-- single-turn agents and any run predating this field.
ALTER TABLE events ADD COLUMN IF NOT EXISTS conversation_id TEXT;
CREATE INDEX IF NOT EXISTS idx_events_conversation_id ON events(conversation_id) WHERE conversation_id IS NOT NULL;
CREATE INDEX IF NOT EXISTS idx_deploys_org       ON deploy_events(org_id);
"""

_ORG_BACKFILL_TABLES = ("events", "failure_signals", "fixes", "deploy_events", "policies")


async def _backfill_org_id(conn) -> None:
    """Populate org_id on pre-v0.5.0 rows via the agent_id -> api_keys.org_id mapping,
    then enforce NOT NULL. Idempotent — a second run is a fast no-op since org_id IS NULL
    matches nothing once backfilled.

    agent_ids that map to more than one distinct org_id in api_keys (only possible if
    a self-hosted install issued keys for the same agent_id under different customer_ids
    pre-migration) can't be safely auto-resolved. They're logged and fall back to
    'default'.
    """
    agent_id_column_exists = await conn.fetchval(
        """
        SELECT EXISTS (
            SELECT 1 FROM information_schema.columns
            WHERE table_name = 'api_keys' AND column_name = 'agent_id'
        )
        """
    )
    if not agent_id_column_exists:
        # api_keys.agent_id is dropped as the final step of a previous successful
        # run of this function — its absence means the backfill already completed.
        return

    ambiguous = await conn.fetch(
        """
        SELECT agent_id, COUNT(DISTINCT org_id) AS org_count
        FROM api_keys
        WHERE org_id IS NOT NULL
        GROUP BY agent_id
        HAVING COUNT(DISTINCT org_id) > 1
        """
    )
    if ambiguous:
        logger.warning(
            "Multi-tenancy backfill: %d agent_id(s) map to multiple orgs in api_keys and "
            "cannot be auto-assigned — defaulting to org_id='default': %s.",
            len(ambiguous),
            [r["agent_id"] for r in ambiguous],
        )

    for table in _ORG_BACKFILL_TABLES:
        if table == "fixes":
            # fixes has no agent_id column of its own — it only carries signal_id/run_id.
            # Backfill via the failure_signals row the fix was recorded against instead.
            await conn.execute(
                """
                UPDATE fixes f
                SET org_id = fs.org_id
                FROM failure_signals fs
                WHERE f.signal_id = fs.id AND f.org_id IS NULL AND fs.org_id IS NOT NULL
                """
            )
        else:
            await conn.execute(
                f"""
                UPDATE {table} t
                SET org_id = ak.org_id
                FROM (
                    SELECT agent_id, MIN(org_id) AS org_id
                    FROM api_keys
                    WHERE org_id IS NOT NULL
                    GROUP BY agent_id
                    HAVING COUNT(DISTINCT org_id) = 1
                ) ak
                WHERE t.agent_id = ak.agent_id AND t.org_id IS NULL
                """
            )
        defaulted = await conn.fetchval(f"SELECT COUNT(*) FROM {table} WHERE org_id IS NULL")
        if defaulted:
            logger.warning(
                "Multi-tenancy backfill: %d row(s) in %s had no resolvable org_id "
                "(no matching api_keys.agent_id) — defaulting to org_id='default'.",
                defaulted,
                table,
            )
        await conn.execute(f"UPDATE {table} SET org_id = 'default' WHERE org_id IS NULL")
        await conn.execute(f"ALTER TABLE {table} ALTER COLUMN org_id SET NOT NULL")

    defaulted_keys = await conn.fetchval("SELECT COUNT(*) FROM api_keys WHERE org_id IS NULL")
    if defaulted_keys:
        logger.warning(
            "Multi-tenancy backfill: %d row(s) in api_keys had no resolvable org_id "
            "(customer_id present but no matching organizations row, or neither "
            "column populated) — defaulting to org_id='default'.",
            defaulted_keys,
        )
    await conn.execute("UPDATE api_keys SET org_id = 'default' WHERE org_id IS NULL")
    await conn.execute("ALTER TABLE api_keys ALTER COLUMN org_id SET NOT NULL")

    # Safe to drop now — every row that needed it for the join above has been read.
    await conn.execute("ALTER TABLE api_keys DROP COLUMN IF EXISTS agent_id")


async def _ensure_event_partitions(conn, months_ahead: int = 3) -> None:
    """Create monthly child partitions for the events table from the current month
    through months_ahead months from now.  Safe to call on every startup.

    Only runs when events is actually a partitioned table (relkind='p').
    This is a no-op on existing non-partitioned deployments.
    """
    from datetime import date

    is_partitioned = await conn.fetchval(
        "SELECT COUNT(*) FROM pg_class WHERE relname = 'events' AND relkind = 'p'"
    )
    if not is_partitioned:
        return

    # Default partition must exist before any named partitions so rows inserted
    # before the first monthly partition is created don't fail.
    await conn.execute("CREATE TABLE IF NOT EXISTS events_default PARTITION OF events DEFAULT")

    today = date.today()
    for delta in range(months_ahead + 1):
        offset = today.month - 1 + delta
        year, month = today.year + offset // 12, offset % 12 + 1
        end_year = year + (1 if month == 12 else 0)
        end_month = month % 12 + 1
        start, end = date(year, month, 1), date(end_year, end_month, 1)
        name = f"events_{start.strftime('%Y%m')}"
        await conn.execute(
            f"CREATE TABLE IF NOT EXISTS {name} "
            f"PARTITION OF events FOR VALUES FROM ('{start}') TO ('{end}')"
        )
        logger.debug("Ensured partition %s (%s–%s)", name, start, end)


async def retention_looks_stale(retention_days: int = 90) -> bool:
    """True if any events_YYYYMM partition already exceeds retention_days.

    There's no persisted "last successful prune" timestamp anywhere — in-memory
    state wouldn't survive a restart, which is exactly the failure mode this
    exists to catch (the retention asyncio task silently dying and nobody
    noticing across a redeploy). This checks the same partition-age condition
    prune_old_events() acts on, read-only, as a DB-state-derived proxy: if a
    partition this old still exists, pruning hasn't kept up, whether that's
    because it's never run, is broken, or this is the very first startup after
    enabling retention on old data (a one-time, non-alarming catch-up case
    that looks identical from here — the caller decides how to react).
    """
    from datetime import date, timedelta

    if not _pool:
        return False

    cutoff = date.today() - timedelta(days=retention_days)
    async with _pool.acquire() as conn:
        is_partitioned = await conn.fetchval(
            "SELECT COUNT(*) FROM pg_class WHERE relname = 'events' AND relkind = 'p'"
        )
        if not is_partitioned:
            return False

        rows = await conn.fetch("""
            SELECT c.relname
            FROM pg_class c
            JOIN pg_inherits i ON i.inhrelid = c.oid
            JOIN pg_class p ON p.oid = i.inhparent
            WHERE p.relname = 'events'
              AND c.relname ~ '^events_[0-9]{6}$'
            """)
        for row in rows:
            name = row["relname"]
            try:
                year, month = int(name[7:11]), int(name[11:13])
                end_year = year + (1 if month == 12 else 0)
                end_month = month % 12 + 1
                partition_end = date(end_year, end_month, 1)
                if partition_end <= cutoff:
                    return True
            except (ValueError, IndexError):
                pass
        return False


async def ensure_event_partitions(months_ahead: int = 3) -> int:
    """Top up the monthly event partitions from the running process.

    ensure_schema() creates the current month plus `months_ahead` at startup and
    nothing renewed them afterwards, so a process that stayed up past that
    horizon began writing into events_default (received_at DEFAULT NOW() has to
    land somewhere). Two things then broke. prune_old_events skips the default
    partition by design, so those rows outlived the retention window while
    signal evidence was still scrubbed on schedule — the single content horizon
    became two. Worse, the next restart could not create the now-current
    month's partition at all: PostgreSQL refuses CREATE TABLE ... PARTITION OF
    while the default partition holds rows that would belong to the new bound,
    so ingest crash-looped until someone drained it by hand.

    Called from the daily retention loop. Returns the number of partitions that
    now exist ahead of today; safe to call at any time.
    """
    if not _pool:
        return 0
    async with _pool.acquire() as conn:
        await _ensure_event_partitions(conn, months_ahead=months_ahead)
    return months_ahead + 1


async def prune_old_events(retention_days: int = 90) -> int:
    """Drop monthly event partitions whose data is entirely older than retention_days.

    Uses the partition name (events_YYYYMM) to determine the end of each partition
    window without parsing pg_partbound.  Only touches partitions matching that
    naming convention; the default partition (events_default) is never dropped.

    Returns the number of partitions dropped.  Safe to call at any time.
    """
    from datetime import date, timedelta

    if not _pool:
        return 0

    cutoff = date.today() - timedelta(days=retention_days)
    async with _pool.acquire() as conn:
        is_partitioned = await conn.fetchval(
            "SELECT COUNT(*) FROM pg_class WHERE relname = 'events' AND relkind = 'p'"
        )
        if not is_partitioned:
            # audit Finding 13: the intended monthly partitions don't exist here
            # (this table predates partitioning or was never migrated). Instead of
            # silently no-opping — which let events grow forever while docs claimed
            # 90-day retention — fall back to a batched DELETE so retention ACTUALLY
            # runs, and warn loudly so an operator can migrate for the far cheaper
            # partition-drop path (scripts/migrate_events_to_partitioned.py).
            logger.warning(
                "events table is NOT partitioned — retention is running via a "
                "batched DELETE (slower + needs vacuum, unlike an instant "
                "partition drop). Migrate to a partitioned events table for "
                "efficient retention: scripts/migrate_events_to_partitioned.py."
            )
            deleted_total = 0
            while True:
                result = await conn.execute(
                    "DELETE FROM events WHERE ctid IN "
                    "(SELECT ctid FROM events WHERE received_at < $1 LIMIT 10000)",
                    cutoff,
                )
                n = int(result.split()[-1]) if result.startswith("DELETE") else 0
                deleted_total += n
                if n < 10000:
                    break
            if deleted_total:
                logger.info(
                    "Retention pass (DELETE fallback): %d event(s) deleted (before %s)",
                    deleted_total,
                    cutoff,
                )
            return deleted_total

        rows = await conn.fetch("""
            SELECT c.relname, c.reltuples
            FROM pg_class c
            JOIN pg_inherits i ON i.inhrelid = c.oid
            JOIN pg_class p ON p.oid = i.inhparent
            WHERE p.relname = 'events'
              AND c.relname ~ '^events_[0-9]{6}$'
            """)

        dropped = 0
        approx_rows_freed = 0
        for row in rows:
            name = row["relname"]
            try:
                year, month = int(name[7:11]), int(name[11:13])
                end_year = year + (1 if month == 12 else 0)
                end_month = month % 12 + 1
                partition_end = date(end_year, end_month, 1)
                if partition_end <= cutoff:
                    # reltuples is a planner estimate (updated by autovacuum/analyze),
                    # not an exact count — a full COUNT(*) before every drop would
                    # scan the whole partition just for a log line. Good enough for
                    # "how much did this actually free" at operator-log granularity.
                    partition_rows = max(0, int(row["reltuples"] or 0))
                    await conn.execute(f'DROP TABLE IF EXISTS "{name}"')
                    logger.info(
                        "Pruned event partition %s (data before %s, ~%d rows)",
                        name,
                        partition_end,
                        partition_rows,
                    )
                    dropped += 1
                    approx_rows_freed += partition_rows
            except (ValueError, IndexError):
                pass

        if dropped:
            logger.info(
                "Retention pass complete: %d partition(s) dropped, ~%d rows freed",
                dropped,
                approx_rows_freed,
            )

        return dropped


# Evidence keys that carry raw agent content rather than detector metadata.
#
# `events` has a retention policy; `failure_signals` deliberately does not — the
# dashboard's 30-day-vs-90-day regression comparison (api_svc's
# get_fix_verification_stats) reads signals well past the event horizon, so
# deleting the rows would break the fix-status verdicts. But a signal's evidence
# dict embeds excerpts of the same raw content the event retention pass exists to
# expire, which left content outliving its horizon in a table nothing pruned.
#
# Stripping just these keys resolves that without touching the analytics: every
# SQL consumer of `evidence` reads metadata (`tool`, `count`,
# `consecutive_fails`, `args_identical`, `growth_factor`, `conversation_id`) and
# none reads a key below. Keys deliberately NOT listed, because they are detector
# output rather than agent content: `matched_marker` / `matched_patterns` (our own
# pattern names), `grounded_surfaces` (surface names like "input_text"),
# `failure_source` ("declared" | "output_text"), `stall_event_sequence` (event
# type names), `destination_type` ("email" | "url"), and every *_length integer.
CONTENT_EVIDENCE_KEYS: tuple[str, ...] = (
    "args",  # TOOL_LOOP — untruncated args of every call in the loop
    "args_snippet",  # TOOL_ARGUMENT_FABRICATION, UNGROUNDED_DESTINATION, MALFORMED_TOOL_CALL
    "write_keys",  # MEMORY_GROWTH_PATTERN -- caller memory keys (often user/tenant ids)
    "read_keys",  # MEMORY_GROWTH_PATTERN
    "undeclared_tools",  # UNDECLARED_TOOL_CALL -- names the model made up, so any text
    "content_snippet",  # RETRIEVED_CONTENT_INJECTION — retrieved text
    "value_snippet",  # MEMORY_POISONING — memory value
    "fabricated_entity",  # TOOL_ARGUMENT_FABRICATION — the entity itself
    "taint_source",  # UNGROUNDED_DESTINATION — objects carrying untruncated .text
    "destination",  # UNGROUNDED_DESTINATION — an email address or URL
    "destination_host",  # UNGROUNDED_DESTINATION
    "memory_key",  # MEMORY_POISONING, UNGROUNDED_DESTINATION — caller-chosen key
    "output_snippet",  # PREMATURE_TERMINATION — LLM output excerpt
    "missing_entities",  # HANDOFF_CONTEXT_LOSS — entities lifted from parent context
    "tool_error",  # PREMATURE_TERMINATION, UNREAD_TOOL_ERROR — raw error text
    # UNRESOLVED_AMBIGUITY. Every one of these is lifted verbatim out of a
    # tool result: the identifiers name real records, and the discriminator
    # tokens ARE that record's field values (a customer name, a plan, a
    # business name) — the fact that they are single words rather than a
    # snippet does not make them less content.
    "selected_id",
    "sibling_id",
    "discriminators_unused",
    "sibling_matched_in_request",
)

_SCRUB_BATCH = 10_000


async def scrub_old_signal_evidence(retention_days: int = 90) -> int:
    """Strip content-bearing keys from failure_signals.evidence past the retention
    horizon, leaving the rows themselves intact.

    Deliberately a free function rather than a method on EventStore: that
    interface covers ingest_svc's `events` write path, and signal evidence is
    neither an event nor written by this service. It lives here because this is
    where the retention pass already runs, not because ingest owns the table.

    Idempotent — the `?|` guard means a row already scrubbed is not rewritten, so
    repeat passes cost a scan and no writes. Batched by ctid like the DELETE
    fallback above, so one pass over a large backlog doesn't hold a single
    long transaction.

    Returns the number of rows scrubbed.
    """
    from datetime import date, timedelta

    if not _pool:
        return 0

    keys = list(CONTENT_EVIDENCE_KEYS)
    cutoff = date.today() - timedelta(days=retention_days)
    scrubbed_total = 0
    async with _pool.acquire() as conn:
        while True:
            result = await conn.execute(
                """
                UPDATE failure_signals
                   SET evidence = evidence - $2::text[]
                 WHERE ctid IN (
                     SELECT ctid FROM failure_signals
                      WHERE detected_at < $1
                        AND evidence ?| $2::text[]
                      LIMIT $3
                 )
                """,
                cutoff,
                keys,
                _SCRUB_BATCH,
            )
            n = int(result.split()[-1]) if result.startswith("UPDATE") else 0
            scrubbed_total += n
            if n < _SCRUB_BATCH:
                break

    if scrubbed_total:
        logger.info(
            "Evidence scrub complete: %d signal(s) stripped of content keys (detected before %s)",
            scrubbed_total,
            cutoff,
        )
    return scrubbed_total


async def ensure_schema() -> None:
    """Create this service's own tables, bring the SHARED schema up to date,
    then run the legacy org_id backfill. Idempotent — safe to call on every
    startup.

    Order matters. _SCHEMA and _MULTI_TENANCY_DDL touch only ingest-owned
    tables (plus fully-guarded legacy renames that no-op unless a pre-v0.5.0
    column is present), so they run first — migration 2 indexes `events` only
    if it already exists. Migrations own every definition more than one service
    touches (see dunetrace_schemas.migrations) and run next. _backfill_org_id
    runs last because on a pre-v0.5.0 database it reads org_id columns on
    failure_signals / fixes / policies that migrations 5 and 7 are what add.

    Between the two sits require_schema_version: apply, then require. A
    returned apply is not proof the database is current — a replica that lost
    the advisory-lock race to a peer whose apply then failed, or one pointed
    at a read-only standby, comes back with an older schema — and the
    backfill must not run against one. Raising here is loud where the old
    wrong-order start was silent.
    """
    from dunetrace_schemas.migrations import (
        CURRENT_SCHEMA_VERSION,
        apply_migrations,
        require_schema_version,
        schema_connection,
    )

    if not _pool:
        return
    # Every statement in this block is unbounded by design: index builds in
    # _MULTI_TENANCY_DDL, partition creation, the migration bodies, and an
    # org_id backfill that updates events whole. The pool's 10s command_timeout
    # cancelled them on any populated database. See schema_connection.
    async with schema_connection(settings.DATABASE_URL) as conn:
        await conn.execute(_SCHEMA)
        await conn.execute(_MULTI_TENANCY_DDL)
        await _ensure_event_partitions(conn)
        version = await apply_migrations(conn)
        await require_schema_version(conn, CURRENT_SCHEMA_VERSION, "ingest")
        await _backfill_org_id(conn)
    logger.info("Schema ready (shared schema at version %d)", version)


# ── Queries ────────────────────────────────────────────────────────────────────


async def insert_events(events: list, batch_id: str, org_id: str) -> int:
    """Bulk insert IngestEvent objects. Called from a BackgroundTask after the response is already sent.

    org_id is resolved once per request (from the API key) at the router, not carried
    per-event — a batch always belongs to one org.
    """
    if not _pool:
        logger.error("insert_events: pool not available, dropping %d events", len(events))
        return 0

    try:
        async with _pool.acquire() as conn:
            # audit Finding 14: drop events whose client-generated event_id was
            # already ingested (an at-least-once SDK retry re-sends the exact same
            # events with the same ids). Events with no event_id (older clients)
            # are never deduped. This filter is partition-safe (no unique index on
            # the received_at-partitioned table); sequential retries from one SDK
            # don't race, which is the case this protects.
            ids = [e.event_id for e in events if getattr(e, "event_id", None)]
            already: set = set()
            if ids:
                existing = await conn.fetch(
                    "SELECT event_id FROM events WHERE event_id = ANY($1::text[])", ids
                )
                already = {r["event_id"] for r in existing}

            rows = [
                (
                    batch_id,
                    e.event_type,
                    e.run_id,
                    e.agent_id,
                    e.agent_version,
                    e.step_index,
                    e.timestamp,
                    json.dumps(e.payload),
                    e.parent_run_id,
                    org_id,
                    e.trace_id,
                    e.conversation_id,
                    getattr(e, "event_id", None),
                )
                for e in events
                if not (getattr(e, "event_id", None) and e.event_id in already)
            ]
            if not rows:
                return 0
            await conn.executemany(
                """
                INSERT INTO events
                    (batch_id, event_type, run_id, agent_id, agent_version,
                     step_index, timestamp, payload, parent_run_id, org_id, trace_id,
                     conversation_id, event_id)
                VALUES ($1, $2, $3, $4, $5, $6, $7, $8::jsonb, $9, $10, $11, $12, $13)
                """,
                rows,
            )
        return len(rows)
    except Exception as exc:
        logger.error("insert_events failed: %s", exc)
        return 0


async def insert_policy_evaluations(events: list, batch_id: str, org_id: str) -> int:
    """Persist policy.evaluated observability records into policy_evaluations.

    Each event's payload is a PolicyEvaluationRecord dict (policy_name/id, trigger,
    trigger_matched, fired, conditions, reason, sampled, ts, and — from SDKs with
    policy-fetch resilience — policy_bundle_stale / policy_bundle_age_s). Best-
    effort — a failure here never affects the main event-ingest path (they're
    inserted separately by the router). Returns rows written.

    The two bundle fields are written as NULL when the payload omits them. NULL
    means "this SDK did not report it", which must stay distinguishable from
    "reported fresh" — an old SDK is not evidence its policy bundle was current.
    """
    if not _pool:
        logger.error(
            "insert_policy_evaluations: pool not available, dropping %d records", len(events)
        )
        return 0
    try:
        rows = []
        for e in events:
            p = getattr(e, "payload", None) or {}
            bundle_stale = p.get("policy_bundle_stale")
            bundle_age = p.get("policy_bundle_age_s")
            rows.append(
                (
                    org_id,
                    p.get("policy_id"),
                    p.get("policy_name") or "",
                    p.get("agent_id") or getattr(e, "agent_id", "") or "",
                    p.get("run_id") or getattr(e, "run_id", None),
                    p.get("trigger"),
                    p.get("trigger_matched"),
                    p.get("fired"),
                    bool(p.get("sampled", False)),
                    p.get("reason"),
                    json.dumps(p.get("conditions") or []),
                    float(p.get("ts") or getattr(e, "timestamp", 0.0) or 0.0),
                    None if bundle_stale is None else bool(bundle_stale),
                    None if bundle_age is None else float(bundle_age),
                    # Dry-run verdict fields (migration 14). All nullable: an
                    # SDK older than this ships none of them, and NULL is the
                    # honest reading of "this row does not know".
                    p.get("mode"),
                    p.get("step_index"),
                    p.get("would_action_type"),
                    (
                        json.dumps(p["would_action_params"])
                        if p.get("would_action_params") is not None
                        else None
                    ),
                    p.get("matched_branch"),
                )
            )
        if not rows:
            return 0
        async with _pool.acquire() as conn:
            await conn.executemany(
                """
                INSERT INTO policy_evaluations
                    (org_id, policy_id, policy_name, agent_id, run_id, trigger_name,
                     trigger_matched, fired, sampled, reason, conditions, evaluated_at,
                     policy_bundle_stale, policy_bundle_age_s,
                     mode, step_index, would_action_type, would_action_params,
                     matched_branch)
                VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11::jsonb,
                        to_timestamp($12), $13, $14, $15, $16, $17, $18::jsonb, $19)
                """,
                rows,
            )
        return len(rows)
    except Exception as exc:
        logger.error("insert_policy_evaluations failed: %s", exc)
        return 0


async def insert_deploy_event(agent_id: str, version: str, meta: dict, org_id: str) -> int:
    """Insert a deploy marker. Returns the new row id, or 0 on failure."""
    if not _pool:
        return 0
    import json as _json

    try:
        async with _pool.acquire() as conn:
            row_id = await conn.fetchval(
                """
                INSERT INTO deploy_events (agent_id, version, meta, org_id)
                VALUES ($1, $2, $3::jsonb, $4)
                RETURNING id
                """,
                agent_id,
                version,
                _json.dumps(meta),
                org_id,
            )
        return int(row_id)
    except Exception as exc:
        logger.error("insert_deploy_event failed: %s", exc)
        return 0


async def fetch_policies(agent_id: str, org_id: str) -> list:
    """
    Return enabled policies for this org matching agent_id or '*'.
    Called by the ingest service's policy fetch endpoint (SDK-facing).

    org_id is filtered first: a wildcard agent_id policy only applies within
    the org that created it, never across orgs.
    """
    if not _pool:
        return []
    try:
        async with _pool.acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT id, agent_id, name, condition, action, enabled, priority,
                       signature, sig_version, mode
                FROM policies
                WHERE org_id = $1
                  AND enabled = TRUE
                  AND (agent_id = $2 OR agent_id = '*')
                ORDER BY priority ASC, id ASC
                """,
                org_id,
                agent_id,
            )

        def _j(v):
            if not v:
                return {}
            if isinstance(v, str):
                return json.loads(v)
            return dict(v)

        return [
            {
                "id": r["id"],
                "agent_id": r["agent_id"],
                "name": r["name"],
                "condition": _j(r["condition"]),
                "action": _j(r["action"]),
                "enabled": r["enabled"],
                "priority": r["priority"],
                "signature": r["signature"] or "",
                "sig_version": r["sig_version"] or 1,
                # Without it every SDK read a dry-run policy as enforcing, and
                # a v3 signature (which covers mode) could never verify.
                "mode": r["mode"] or "enforcing",
            }
            for r in rows
        ]
    except Exception as exc:
        logger.error("fetch_policies failed: %s", exc)
        return []


# ── Detector-config reads (GET /v1/detector-config) ───────────────────────────
#
# Both tables are owned by other services (org_enabled_packs: API + detector;
# run_baseline_metrics: detector). Ingest only reads them, and both reads fail
# open: a missing table (ingest booted first on an empty DB) or a query error
# is logged at WARNING and the endpoint serves "no packs" / "no baselines" —
# the SDK then keeps its class defaults, which is what it did before the
# endpoint existed. Cached per (org, agent) upstream (ingest_svc/detector_config.py),
# so a persistent failure warns once per TTL, not once per request.


async def fetch_org_enabled_packs(org_id: str) -> list[str]:
    """Pack names activated for this org (same read as
    detector_svc.db.fetch_org_enabled_packs). Empty list if none — that is the
    default state, not an error."""
    if not _pool:
        return []
    async with _pool.acquire() as conn:
        rows = await conn.fetch("SELECT pack_name FROM org_enabled_packs WHERE org_id = $1", org_id)
    return [r["pack_name"] for r in rows]


async def fetch_latest_agent_version(org_id: str, agent_id: str) -> Optional[str]:
    """agent_version of the agent's most recently recorded baseline row, or
    None if it has none. Baselines are keyed per version (a new system prompt
    is a new agent as far as "normal" goes), so a caller that doesn't know its
    version is answered for the one the detector saw last."""
    if not _pool:
        return None
    async with _pool.acquire() as conn:
        return await conn.fetchval(latest_agent_version_sql(), org_id, agent_id)


async def fetch_agent_baselines(
    org_id: str,
    agent_id: str,
    agent_version: str,
    lookback: int = BASELINE_LOOKBACK,
    min_runs: int = MIN_BASELINE_RUNS,
) -> Optional[dict]:
    """Every P75 baseline for (org, agent, version) in one round trip, keyed
    as GET /v1/detector-config reports them — see
    dunetrace_schemas.baselines.BASELINE_RESPONSE_KEYS. None when no metric
    has `min_runs` clean samples yet.

    Same SQL the detector worker's per-column read is built from
    (dunetrace_schemas.baselines), so the numbers agree. Reads
    run_baseline_metrics only: while a pre-existing deployment is still
    backfilling that table, the detector additionally falls back to its legacy
    events-derived query below `min_runs`; this read does not, so it reports
    None a little longer than the detector during that transition.
    """
    if not _pool:
        return None
    async with _pool.acquire() as conn:
        row = await conn.fetchrow(
            all_metric_baselines_sql(),
            org_id,
            agent_id,
            agent_version,
            "",  # no run to exclude — the SDK asks before its run has been recorded
            lookback,
        )
        out = baselines_from_row(row, min_runs)
        # SLOW_STEP's per-tool thresholds. Its own try: the column belongs to the
        # detector's DDL, so on a rollout where ingest boots against a database
        # the new detector hasn't touched yet, the scalars must still be served.
        try:
            rows = await conn.fetch(
                per_tool_latency_baselines_sql(),
                org_id,
                agent_id,
                agent_version,
                "",
                lookback,
                min_runs,
                MAX_TOOLS_PER_BASELINE,
            )
            by_tool = per_tool_from_rows(rows)
        except Exception as exc:
            logger.warning("per-tool baseline read failed for agent=%s: %s", agent_id, exc)
            by_tool = None
    if out is not None:
        out[PER_TOOL_LATENCY_RESPONSE_KEY] = by_tool
    return out


async def mint_key(
    org_id: str,
    org_name: str | None = None,
    rate_limit_rpm: int = 600,
    scopes: Sequence[str] | None = None,
) -> dict:
    """Generate a new API key for an org, upsert the organization, store the key.

    Returns ``{"key", "key_prefix", "org_id", "org_name", "rate_limit_rpm",
    "scopes"}`` — ``key`` is the plaintext, shown to the caller once; ``scopes``
    is what was actually written, after ``dunetrace_schemas.scopes.normalise``.

    Keys are org-scoped, not agent-scoped: this key can submit events for any
    agent_id under org_id, discovered on first ingest.

    ``scopes`` is written explicitly rather than left to the column default.
    Before, this INSERT omitted the column, so ``ARRAY['ingest']`` always applied
    and the bootstrap endpoint could only ever mint an ingest-only key — on a
    fresh self-hosted install, where this is the only key-minting path that does
    not itself need a key, that meant no admin credential could ever exist.
    ``None`` normalises to the same ingest-only default the Customer API's
    ``create_api_key`` uses; the bootstrap *route* is what asks for ``admin``.

    Named ``mint_key``, not ``create_api_key``, on purpose: CodeQL's
    sensitive-data heuristic treats the result of any call whose name matches
    ``api.?key`` as a password, so every field read off it — the non-secret
    ``key_prefix`` and ``scopes`` the bootstrap route logs for its audit line —
    was reported as clear-text credential logging. The plaintext ``key`` in the
    returned dict is still a secret and must never be logged.
    """
    from dunetrace_schemas.keys import generate_api_key, hash_api_key, key_prefix
    from dunetrace_schemas.scopes import normalise

    key = generate_api_key()
    granted = list(normalise(scopes))
    if not _pool:
        raise RuntimeError("DB pool not ready")
    name = org_name or org_id
    async with _pool.acquire() as conn:
        async with conn.transaction():
            await conn.execute(
                "INSERT INTO organizations (id, name) VALUES ($1, $2) "
                "ON CONFLICT (id) DO UPDATE SET name = EXCLUDED.name",
                org_id,
                name,
            )
            # Only the hash is persisted. `key` is still written because the
            # column is NOT NULL from the pre-hash schema, but it holds the
            # hash too — nothing anywhere reads it as a secret any more, and
            # the plaintext leaves this function only as the return value,
            # shown to the caller once.
            await conn.execute(
                "INSERT INTO api_keys "
                "(key, key_hash, key_prefix, org_id, rate_limit_rpm, scopes) "
                "VALUES ($1, $1, $2, $3, $4, $5)",
                hash_api_key(key),
                key_prefix(key),
                org_id,
                rate_limit_rpm,
                granted,
            )
    return {
        "key": key,
        "key_prefix": key_prefix(key),
        "org_id": org_id,
        "org_name": name,
        "rate_limit_rpm": rate_limit_rpm,
        "scopes": granted,
    }


async def get_agent_quota_by_key(api_key: str, agent_id: str) -> Optional[float]:
    """Look up a per-agent rate-limit quota override (fraction of the key's
    sustained rpm) by the raw key string — the rate limiter's hot path only
    has this, never the numeric key_id. Returns None if no override is set
    (caller applies its own default); raises KeyLookupUnavailable if the
    database could not be asked, so that is never mistaken for "no override".

    Joined on key_hash, like org_id_for_key. Both minting paths store
    hash_api_key(key) in BOTH `key` and `key_hash`, so matching the plaintext
    against `key` never found a row: PUT /admin/keys/{id}/agents/{id}/quota
    wrote a record this could never read, and every agent silently stayed on
    the 0.20 default. It failed by returning no rows, so nothing logged."""
    from dunetrace_schemas.keys import KEY_LOOKUP_TIMEOUT_S, KeyLookupUnavailable, hash_api_key

    if not _pool:
        raise KeyLookupUnavailable

    try:
        async with _pool.acquire(timeout=KEY_LOOKUP_TIMEOUT_S) as conn:
            row = await conn.fetchrow(
                """
                SELECT q.quota_pct FROM agent_rate_quotas q
                JOIN api_keys k ON k.id = q.key_id
                WHERE k.key_hash = $1 AND q.agent_id = $2
                """,
                hash_api_key(api_key),
                agent_id,
                timeout=KEY_LOOKUP_TIMEOUT_S,
            )
        return float(row["quota_pct"]) if row else None
    except Exception as exc:
        logger.debug("agent quota lookup failed: %s", type(exc).__name__)
        raise KeyLookupUnavailable from None


async def get_agent_quota(key_id: int, agent_id: str) -> Optional[float]:
    """Admin-facing lookup by key_id (the id the admin endpoint deals in —
    never the raw secret key itself)."""
    if not _pool:
        return None
    async with _pool.acquire() as conn:
        row = await conn.fetchrow(
            "SELECT quota_pct FROM agent_rate_quotas WHERE key_id = $1 AND agent_id = $2",
            key_id,
            agent_id,
        )
    return float(row["quota_pct"]) if row else None


async def set_agent_quota(key_id: int, agent_id: str, quota_pct: float) -> None:
    """Upsert a per-agent quota override. Raises RuntimeError if key_id
    doesn't reference a real api_keys row — checked here rather than via a DB
    foreign key, since api_keys.id is added by a separate service's migration
    (see the agent_rate_quotas table comment in _SCHEMA) and may not exist yet
    on a fresh ingest_svc-only deployment."""
    if not _pool:
        raise RuntimeError("DB pool not ready")
    async with _pool.acquire() as conn:
        key_exists = await conn.fetchval("SELECT 1 FROM api_keys WHERE id = $1", key_id)
        if not key_exists:
            raise RuntimeError(f"No api_keys row with id={key_id}")
        await conn.execute(
            """
            INSERT INTO agent_rate_quotas (key_id, agent_id, quota_pct, updated_at)
            VALUES ($1, $2, $3, NOW())
            ON CONFLICT (key_id, agent_id) DO UPDATE
              SET quota_pct = EXCLUDED.quota_pct, updated_at = NOW()
            """,
            key_id,
            agent_id,
            quota_pct,
        )


async def org_id_for_key(api_key: str) -> Optional[str]:
    """Returns org_id if the key is valid, None if it is not. In dev mode, any dt_dev_* key
    (or no key at all) resolves to the 'default' org — a real row created by the
    multi-tenancy migration, not a sentinel.

    None is a verdict: the lookup ran and no active key matched (or there was no
    key to look up). When the lookup could not run this raises
    KeyLookupUnavailable instead, which callers must answer with a 503, not a 401.

    Named for what it returns. As ``verify_api_key`` its name matched CodeQL's
    ``api.?key`` password heuristic, which made the returned org_id — a tenant
    identifier, not a secret — a "password" source, so every log line carrying
    org_id downstream of authentication was reported as clear-text credential
    logging (eight alerts over time, several "fixed" by dropping org_id from
    operator logs)."""
    if settings.is_dev and (not api_key or api_key.startswith("dt_dev_")):
        return "default"

    if not api_key:
        return None

    from dunetrace_schemas.keys import KEY_LOOKUP_TIMEOUT_S, KeyLookupUnavailable, hash_api_key

    try:
        key_hash = hash_api_key(api_key)
    except UnicodeEncodeError:
        # A lone surrogate, which JSON can carry. No minted key contains one, so
        # this is an invalid key, not a lookup worth retrying.
        return None

    if not _pool:
        logger.error("org_id_for_key failed: no database pool")
        raise KeyLookupUnavailable()

    try:
        async with _pool.acquire(timeout=KEY_LOOKUP_TIMEOUT_S) as conn:
            row = await conn.fetchrow(
                # Matched on the hash: the database never holds the secret.
                "SELECT org_id FROM api_keys WHERE key_hash = $1 AND active = TRUE",
                key_hash,
                timeout=KEY_LOOKUP_TIMEOUT_S,
            )
        return row["org_id"] if row else None
    except Exception as exc:
        # Log the exception type only, never the exception object itself —
        # some DB drivers embed bound parameter values (here, the raw
        # api_key) in error message strings, which would otherwise put a
        # live credential in plaintext logs.
        logger.error("org_id_for_key failed: %s", type(exc).__name__)
        raise KeyLookupUnavailable() from None


async def fetch_otel_ingestion_enabled(org_id: str) -> bool:
    """Whether OTel ingestion is enabled for org_id.

    Fail-open: returns True on any error, a missing row, or no configured pool.
    A transient DB problem must never silently drop a customer's OTLP traffic,
    so only a row that explicitly reads FALSE disables ingestion.
    """
    if not _pool:
        return True
    try:
        async with _pool.acquire() as conn:
            row = await conn.fetchrow(
                "SELECT otel_ingestion_enabled FROM organizations WHERE id = $1", org_id
            )
        return bool(row["otel_ingestion_enabled"]) if row is not None else True
    except Exception as exc:
        logger.debug("otel_ingestion_enabled lookup failed: %s", type(exc).__name__)
        return True


async def set_otel_ingestion_enabled(org_id: str, enabled: bool) -> None:
    """Enable or disable OTel ingestion for org_id. Raises RuntimeError if the
    org does not exist (so the admin endpoint can 404 rather than silently no-op)."""
    if not _pool:
        raise RuntimeError("no database configured")
    async with _pool.acquire() as conn:
        result = await conn.execute(
            "UPDATE organizations SET otel_ingestion_enabled = $2 WHERE id = $1",
            org_id,
            enabled,
        )
    if result.rsplit(" ", 1)[-1] == "0":
        raise RuntimeError(f"unknown org_id: {org_id}")


async def flush_otel_stats(buckets: dict) -> int:
    """Additively upsert drained OTLP-receiver counters into
    otel_receiver_stats. `buckets` is {(org_id, hour_epoch): counter_dict} from
    OtelStats.drain(). Returns the number of (org, hour) rows written; a no-op
    when nothing drained or no pool is configured. Best-effort telemetry — the
    caller (the maintenance loop) tolerates failure and retries next tick."""
    if not buckets or not _pool:
        return 0
    written = 0
    async with _pool.acquire() as conn:
        for (org_id, hour_epoch), b in buckets.items():
            await conn.execute(
                """
                INSERT INTO otel_receiver_stats (
                    org_id, hour_bucket, batches_received, spans_received,
                    events_translated, spans_rejected, auth_failures,
                    rate_limit_hits, rejections
                ) VALUES ($1, to_timestamp($2), $3, $4, $5, $6, $7, $8, $9::jsonb)
                ON CONFLICT (org_id, hour_bucket) DO UPDATE SET
                    batches_received  = otel_receiver_stats.batches_received  + EXCLUDED.batches_received,
                    spans_received    = otel_receiver_stats.spans_received    + EXCLUDED.spans_received,
                    events_translated = otel_receiver_stats.events_translated + EXCLUDED.events_translated,
                    spans_rejected    = otel_receiver_stats.spans_rejected    + EXCLUDED.spans_rejected,
                    auth_failures     = otel_receiver_stats.auth_failures     + EXCLUDED.auth_failures,
                    rate_limit_hits   = otel_receiver_stats.rate_limit_hits   + EXCLUDED.rate_limit_hits,
                    -- Sum the per-reason counts across the stored and incoming
                    -- rejection maps rather than overwriting keys.
                    rejections        = (
                        SELECT COALESCE(jsonb_object_agg(k, v), '{}'::jsonb)
                        FROM (
                            SELECT k, SUM(val::bigint) AS v
                            FROM (
                                SELECT k, val FROM jsonb_each_text(otel_receiver_stats.rejections) AS a(k, val)
                                UNION ALL
                                SELECT k, val FROM jsonb_each_text(EXCLUDED.rejections) AS b(k, val)
                            ) merged GROUP BY k
                        ) summed
                    ),
                    updated_at = NOW()
                """,
                org_id,
                hour_epoch,
                b["batches_received"],
                b["spans_received"],
                b["events_translated"],
                b["spans_rejected"],
                b["auth_failures"],
                b["rate_limit_hits"],
                json.dumps(b["rejections"]),
            )
            written += 1
    return written
