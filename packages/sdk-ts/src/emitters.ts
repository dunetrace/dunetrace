/**
 * Pluggable batch-shipping strategies. Port of packages/sdk-py/dunetrace/emitters.py —
 * see that file's module docstring for the full design rationale; this keeps the same
 * shape (BatchEmitter interface, HttpBatchEmitter default, DurableRetryEmitter wrapper)
 * so behavior stays comparable across both SDKs, adjusted only where a language
 * difference forces it (ship() is async here — Node's fetch has no synchronous
 * equivalent to Python's urllib.request.urlopen; better-sqlite3 is a peer dependency,
 * not a stdlib module like Python's sqlite3, so it's loaded lazily and optionally —
 * see DurableRetryEmitter's constructor).
 */

import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";
import type { AgentEvent } from "./models.js";

/**
 * What one delivery attempt concluded about a batch. Port of Python's
 * ShipOutcome (emitters.py).
 *
 * A boolean cannot carry the one thing a retry layer needs to know: whether
 * another attempt could succeed. A 503 and a 401 both used to be `false`, so
 * DurableRetryEmitter queued the 401 batch and re-sent it every 30s forever,
 * and because the backlog drains strictly oldest-first and stops at the first
 * failure, every batch behind it waited too.
 *
 * - `"delivered"`: accepted, deliberately discarded (NoopBatchEmitter), or
 *   durably queued by a layer that owns the retry. The caller can let go of it.
 * - `"retryable"`: another attempt could succeed: a network error, a timeout,
 *   5xx, 408, 429.
 * - `"rejected"`: the destination refused the batch itself, any other non-2xx
 *   (400, 401, 403, 413, 422 ...). A retry sends the same bytes to the same
 *   endpoint and is refused the same way, so the batch is dropped.
 */
export type ShipOutcome = "delivered" | "retryable" | "rejected";

const RETRYABLE_4XX = new Set([408, 429]);

/** 5xx, 408 (request timeout) and 429 (rate limited) are transient. Any other
 *  non-2xx is the server saying the request itself is wrong (bad key,
 *  oversized body, malformed events), and a retry would fail the same way. */
function isRetryableStatus(status: number): boolean {
  return status >= 500 || RETRYABLE_4XX.has(status);
}

/**
 * Normalise an emitter's answer. `emitter` is a public extension point whose
 * contract was a boolean, so a plain ship() result keeps its old meaning:
 * truthy is delivered. Anything else is retryable, never rejected: an emitter
 * that cannot say a batch is permanently refused must not have it dropped on
 * its behalf.
 */
function asShipOutcome(value: unknown): ShipOutcome {
  if (value === "delivered" || value === "retryable" || value === "rejected") return value;
  return value && typeof value !== "string" ? "delivered" : "retryable";
}

const WARN_INTERVAL_NS = 60_000_000_000n; // 60s

/**
 * Strategy for delivering one drained batch of events.
 *
 * ship() must never throw — catch and log internally, resolving false on
 * failure so a caller (e.g. DurableRetryEmitter) can react without needing to
 * parse errors. Resolving true means "handled" — for NoopBatchEmitter that
 * means "intentionally discarded," not "delivered."
 *
 * Everything else is optional, so an emitter that implements only ship()
 * keeps working unchanged.
 */
export interface BatchEmitter {
  ship(batch: AgentEvent[]): Promise<boolean>;
  /** The same delivery as ship(), saying why a batch failed, so a retry layer
   *  can drop a batch the destination will never accept rather than re-send
   *  it forever. Without it, ship()'s true reads as "delivered" and false as
   *  "retryable". An emitter that answers "rejected" should log why:
   *  DurableRetryEmitter drops the batch without a second line. Must never
   *  reject. */
  shipWithOutcome?(batch: AgentEvent[]): Promise<ShipOutcome>;
  /** Deliver a batch before returning, for the one moment async work cannot
   *  run: an uncaught exception, after which Node exits without firing
   *  `beforeExit`. Optional; an emitter without it loses the crash's events. */
  shipSync?(batch: AgentEvent[], timeoutMs?: number): boolean;
  /** Attempt whatever this emitter holds for retry, with no new batch to
   *  send. The client calls it from its drain tick when the buffer is empty,
   *  so a backlog that comes due while the agent is idle is not stuck until
   *  the next event. Resolves to the number of batches delivered. The client
   *  never starts a second call while one is running. Must never reject. */
  retryPending?(): Promise<number>;
}

/** POSTs each batch to the ingest API. The default emitter — same behavior
 * client.ts's private _ship() had before this became pluggable.
 *
 * It never retries on its own: a failed batch is dropped, unless a wrapper
 * such as DurableRetryEmitter owns the retry. shipWithOutcome() says which
 * failures are worth retrying (network errors, timeouts, 5xx, 408, 429) and
 * which are refusals that would fail again (every other non-2xx). A refusal
 * is logged with its status and event count, at most once a minute. */
export class HttpBatchEmitter implements BatchEmitter {
  private readonly _ingestUrl: string;
  private readonly _apiKey: string;
  private readonly _timeoutMs: number;

  // Rate-limited rejection warning. null, not 0, for "never warned": see
  // DurableRetryEmitter._lastEvictionWarningNs.
  private _lastRejectionWarningNs: bigint | null = null;
  private _rejectedSinceWarning = 0;
  private _rejectedEventsSinceWarning = 0;

  constructor(endpoint: string, apiKey = "", timeoutMs = 5000) {
    this._ingestUrl = endpoint.replace(/\/$/, "") + "/v1/ingest";
    this._apiKey = apiKey;
    this._timeoutMs = timeoutMs;
  }

  /**
   * POST a batch synchronously by running a short-lived child Node process and
   * waiting for it (bounded by `timeoutMs`). Only the crash hook uses this: the
   * process is about to exit, the event loop will not run again, and a
   * synchronous child is the only way left to put the run.errored on the wire.
   * The API key goes to the child through its environment, not its argv.
   */
  shipSync(batch: AgentEvent[], timeoutMs = 2000): boolean {
    if (batch.length === 0) return true;
    try {
      // eslint-disable-next-line @typescript-eslint/no-require-imports
      const { execFileSync } = require("node:child_process") as typeof import("node:child_process");
      const headers: Record<string, string> = {
        "Content-Type": "application/json",
        "X-Dunetrace-Agent": batch[0]?.agent_id ?? "",
        ...(this._apiKey ? { Authorization: `Bearer ${this._apiKey}` } : {}),
      };
      const body = JSON.stringify({ api_key: this._apiKey, agent_id: batch[0]?.agent_id ?? "", events: batch });
      const script =
        "const c=[];process.stdin.on('data',d=>c.push(d));process.stdin.on('end',async()=>{" +
        "try{const r=await fetch(process.env.DT_URL,{method:'POST',headers:JSON.parse(process.env.DT_HEADERS)," +
        "body:Buffer.concat(c)});process.exit(r.ok?0:1)}catch{process.exit(1)}})";
      execFileSync(process.execPath, ["-e", script], {
        input: body,
        env: { DT_URL: this._ingestUrl, DT_HEADERS: JSON.stringify(headers) },
        timeout: timeoutMs,
        stdio: ["pipe", "ignore", "ignore"],
      });
      return true;
    } catch {
      return false;
    }
  }

  /** Resolves true for a 2xx and false for anything else, as it always has. */
  async ship(batch: AgentEvent[]): Promise<boolean> {
    return (await this.shipWithOutcome(batch)) === "delivered";
  }

  async shipWithOutcome(batch: AgentEvent[]): Promise<ShipOutcome> {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), this._timeoutMs);
    try {
      const resp = await fetch(this._ingestUrl, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          "X-Dunetrace-Agent": batch[0]?.agent_id ?? "",
          ...(this._apiKey ? { Authorization: `Bearer ${this._apiKey}` } : {}),
        },
        body: JSON.stringify({
          api_key: this._apiKey,
          agent_id: batch[0]?.agent_id ?? "",
          events: batch,
        }),
        signal: controller.signal,
      });
      if (resp.ok) return "delivered";
      if (isRetryableStatus(resp.status)) return "retryable";
      this._warnRejected(resp.status, batch.length);
      return "rejected";
    } catch (err) {
      const msg = String(err);
      const isConnRefused = msg.includes("ECONNREFUSED") || msg.includes("fetch failed");
      if (isConnRefused) {
        process.stderr.write(
          `[dunetrace] Backend unreachable at ${this._ingestUrl} — is it running? To start one locally (needs Docker):\n` +
          "    git clone https://github.com/dunetrace/dunetrace && cd dunetrace\n" +
          "    docker compose -f docker-compose.ghcr.yml up -d\n",
        );
      } else {
        process.stderr.write(`[dunetrace] Failed to ship ${batch.length} events: ${err}\n`);
      }
      // Connection errors and timeouts land here. An exception says nothing
      // against the batch itself, so it is the outcome that loses nothing.
      return "retryable";
    } finally {
      clearTimeout(timer);
    }
  }

  /** Status and event count only. Never the response body (a 422 from
   *  FastAPI echoes the offending input back) and never the key. */
  private _warnRejected(status: number, events: number): void {
    const now = process.hrtime.bigint();
    if (this._lastRejectionWarningNs !== null && now - this._lastRejectionWarningNs < WARN_INTERVAL_NS) {
      this._rejectedSinceWarning += 1;
      this._rejectedEventsSinceWarning += events;
      return;
    }
    const held = this._rejectedSinceWarning;
    const heldEvents = this._rejectedEventsSinceWarning;
    this._rejectedSinceWarning = 0;
    this._rejectedEventsSinceWarning = 0;
    this._lastRejectionWarningNs = now;
    const hint = status === 401 || status === 403 ? " Check the API key." : "";
    const since = held > 0
      ? ` ${held} more batch(es) (${heldEvents} event(s)) were rejected since the last warning.`
      : "";
    console.warn(
      `[dunetrace] ingest rejected a batch of ${events} event(s) with HTTP ${status}. ` +
        `Dropped, not retried: a retry would be refused the same way.${hint}${since}`,
    );
  }
}

/** Discards every batch. The explicit way to disable HTTP shipping. */
export class NoopBatchEmitter implements BatchEmitter {
  async ship(_batch: AgentEvent[]): Promise<boolean> {
    return true;
  }
}

function batchToJson(batch: AgentEvent[]): string {
  return JSON.stringify(batch);
}

function batchFromJson(payload: string): AgentEvent[] {
  const batch: unknown = JSON.parse(payload);
  if (!Array.isArray(batch)) throw new TypeError("queued payload is not a batch");
  return batch as AgentEvent[];
}

export const DEFAULT_QUEUE_PATH = path.join(os.homedir(), ".dunetrace", "queue-ts.db");

interface QueueRow {
  id: number;
  enqueued_at: number;
  size_bytes: number;
  payload: string;
}

// better-sqlite3's own type (`Database.Database`). Kept as an alias rather than
// importing the type unconditionally — the import itself is dynamic (see
// _initDb) so the whole package still loads without better-sqlite3 installed
// for anyone who never constructs a DurableRetryEmitter.
type SqliteDatabase = {
  prepare(sql: string): {
    run(...params: unknown[]): unknown;
    get(...params: unknown[]): unknown;
    all(...params: unknown[]): unknown[];
  };
  close(): void;
};

/**
 * Wraps any BatchEmitter to survive a backend outage across process restarts.
 * On ship() failure, the batch is persisted to a local SQLite queue instead of
 * dropped; on every ship() call, any due backlog is retried first (oldest
 * batch first), before the current new batch.
 *
 * Requires the optional peer dependency `better-sqlite3` (synchronous API —
 * matches this class's own single-threaded, lock-guarded access pattern, the
 * same tradeoff Python's threading.Lock-guarded synchronous sqlite3 makes).
 * Not a required dependency of the `dunetrace` package: the default emitter
 * (HttpBatchEmitter alone) has zero runtime dependencies, and durable retry is
 * opt-in, same as Python's design (see client.py — DurableRetryEmitter is
 * never the default there either). If better-sqlite3 isn't installed, or the
 * queue file can't be created, this degrades to "failed batches are dropped,
 * same as no retry at all" rather than throwing — a missing optional
 * dependency should never crash the host application.
 *
 * Queue location: `queuePath` constructor option, else `DUNETRACE_QUEUE_PATH`
 * env var, else `~/.dunetrace/queue-ts.db` — deliberately a different filename
 * from Python's `queue.db`, so a mixed Python+TypeScript deployment sharing
 * `~/.dunetrace/` (e.g. a monorepo running both SDKs) can't have one process
 * corrupt the other's queue file.
 *
 * One queue file per process. Two live processes on the same file would both
 * drain it and send the same batches twice (deduplicated server-side by
 * event_id, but still wasted). Point each worker at its own path, one that
 * stays the same across that worker's restarts.
 *
 * Bounded: evicts the oldest queued batch(es) once either maxQueueEvents or
 * maxQueueBytes is exceeded. Eviction is logged at warning level, rate-limited
 * to once per minute (with the count evicted since the last warning).
 *
 * Only *retryable* failures are queued. A batch the destination refuses
 * outright ("rejected": 400/401/403/413/422 ...) is dropped, and a queued
 * batch that comes back rejected is deleted and the drain moves on: a retry
 * re-sends identical bytes to the identical endpoint, and since the drain
 * stops at the first retryable failure, one such batch at the head would
 * block every deliverable batch behind it until the cap evicted them.
 *
 * Retry cadence is decoupled from the normal flush interval (default every
 * 200ms) — draining the backlog every cycle would hammer a still-down backend
 * with a full-timeout connection attempt every 200ms. Default: every 30s ± 5s
 * jitter (prevents a thundering herd if many SDK instances come back online
 * together after a shared outage). A retry attempt stops at the first
 * retryable failure rather than skipping ahead — preserving order matters more
 * than attempting all of them once the backend is confirmed still down. The
 * backlog is retried from ship() and from retryPending(), which the client
 * calls on its drain tick when there is nothing new to send, so an idle agent
 * still empties its queue once the backend is back. Never two drains at once.
 *
 * On a crash, shipSync() tries the inner emitter's own synchronous delivery
 * and otherwise writes the batch to the queue for the next process to send.
 */
export class DurableRetryEmitter implements BatchEmitter {
  private readonly _inner: BatchEmitter;
  private readonly _path: string;
  private readonly _maxQueueEvents: number;
  private readonly _maxQueueBytes: number;
  private readonly _retryIntervalMs: number;
  private readonly _retryJitterMs: number;
  private readonly _maxBatchesPerRetry: number;

  private _db: SqliteDatabase | null = null;
  private _dbOk = false;
  private _nextRetryAt = 0; // process.hrtime.bigint() ns; 0 == due immediately
  private _evictedSinceWarning = 0;
  // Never a 0 sentinel for "not yet warned" — process.hrtime.bigint() starts
  // near zero at process start (it measures time since an arbitrary point,
  // typically process start on Node), so comparing against 0 would make the
  // very first eviction warning of every process's lifetime silently
  // disappear for the first ~60s, every time. Same bug class fixed in
  // emitters.py this same sprint (there via time.monotonic()'s epoch being
  // boot-time on Linux) — null here for the identical reason, made worse by
  // hrtime's guaranteed-near-zero start.
  private _lastEvictionWarningNs: bigint | null = null;
  /** The backlog drain in flight, if any. See _maybeRetryBacklog. */
  private _draining: Promise<number> | null = null;

  constructor(
    inner: BatchEmitter,
    opts: {
      queuePath?: string;
      maxQueueEvents?: number;
      maxQueueBytes?: number;
      retryIntervalMs?: number;
      retryJitterMs?: number;
      maxBatchesPerRetry?: number;
    } = {},
  ) {
    this._inner = inner;
    this._path = opts.queuePath ?? process.env.DUNETRACE_QUEUE_PATH ?? DEFAULT_QUEUE_PATH;
    this._maxQueueEvents = opts.maxQueueEvents ?? 100_000;
    this._maxQueueBytes = opts.maxQueueBytes ?? 100 * 1024 * 1024;
    this._retryIntervalMs = opts.retryIntervalMs ?? 30_000;
    this._retryJitterMs = opts.retryJitterMs ?? 5_000;
    this._maxBatchesPerRetry = opts.maxBatchesPerRetry ?? 50;

    this._dbOk = this._initDb();
  }

  private _initDb(): boolean {
    let Database: new (path: string) => SqliteDatabase;
    try {
      // Dynamic require, not a static import: the whole emitters module (and
      // therefore the whole dunetrace package) must still load for consumers
      // who never construct a DurableRetryEmitter and never installed this
      // optional peer dependency.
      Database = require("better-sqlite3");
    } catch {
      console.warn(
        "[dunetrace] DurableRetryEmitter requires the optional peer dependency " +
          "'better-sqlite3' (npm install better-sqlite3). Failed batches will be " +
          "dropped instead of queued until it's installed.",
      );
      return false;
    }

    try {
      const dir = path.dirname(this._path);
      if (dir) fs.mkdirSync(dir, { recursive: true });
      this._db = new Database(this._path);
      this._db.prepare(
        `CREATE TABLE IF NOT EXISTS queue (
          id INTEGER PRIMARY KEY AUTOINCREMENT,
          enqueued_at REAL NOT NULL,
          size_bytes INTEGER NOT NULL,
          payload TEXT NOT NULL
        )`,
      ).run();
      return true;
    } catch (err) {
      console.warn(
        `[dunetrace] DurableRetryEmitter: could not initialize queue at ${this._path}: ${err}. ` +
          "Failed batches will be dropped instead of queued.",
      );
      return false;
    }
  }

  /** True once the batch is delivered or durably queued. False when it was
   *  rejected (and dropped), or could be neither delivered nor queued. */
  async ship(batch: AgentEvent[]): Promise<boolean> {
    return (await this.shipWithOutcome(batch)) === "delivered";
  }

  async shipWithOutcome(batch: AgentEvent[]): Promise<ShipOutcome> {
    // Backlog first, then the new batch. A drain already in flight is joined,
    // not skipped, so the new batch still goes out after the older ones.
    await this._maybeRetryBacklog();
    const outcome = await this._innerOutcome(batch);
    if (outcome === "delivered") return "delivered";
    // Refused for good: a stale key, an oversized body, malformed events. The
    // inner emitter has logged it; queueing it would only wedge the queue.
    if (outcome === "rejected") return "rejected";
    // Queued to disk is as good as delivered from the buffer's point of view:
    // this layer now owns getting it there.
    return this._enqueue(batch) ? "delivered" : "retryable";
  }

  /**
   * The crash path: Node is about to exit after an uncaught exception, and no
   * async work will run again. Tries the inner emitter's own shipSync; when it
   * is missing, fails or throws, writes the batch to the queue instead (a
   * synchronous SQLite insert, so it lands before the process dies), for the
   * next process to deliver. event_ids are kept as they are, so a batch that
   * did reach the server before a timeout is deduplicated there. Never throws.
   */
  shipSync(batch: AgentEvent[], timeoutMs?: number): boolean {
    if (batch.length === 0) return true;
    try {
      const innerShipSync = this._inner.shipSync;
      if (typeof innerShipSync === "function") {
        try {
          if (innerShipSync.call(this._inner, batch, timeoutMs)) return true;
        } catch {
          /* fall through to the queue */
        }
      }
      return this._enqueue(batch);
    } catch {
      return false;
    }
  }

  /**
   * The client's idle hook: drains any backlog that is due (on the same
   * retryIntervalMs ± retryJitterMs cadence as ship()) with no new batch to
   * send, so an agent that goes quiet after an outage still empties its
   * queue. Also gives the inner emitter its turn, for anything it holds
   * itself. Resolves to the number of batches delivered. Never rejects.
   */
  async retryPending(): Promise<number> {
    let delivered = await this._maybeRetryBacklog();
    const innerRetry = this._inner.retryPending;
    if (typeof innerRetry === "function") {
      try {
        delivered += Number(await innerRetry.call(this._inner)) || 0;
      } catch {
        /* never reject */
      }
    }
    return delivered;
  }

  /** The inner emitter's verdict on one batch. Never rejects: an inner
   *  emitter that throws reads as "retryable", the outcome that loses nothing. */
  private async _innerOutcome(batch: AgentEvent[]): Promise<ShipOutcome> {
    try {
      const inner = this._inner;
      if (typeof inner.shipWithOutcome === "function") {
        return asShipOutcome(await inner.shipWithOutcome(batch));
      }
      return asShipOutcome(await inner.ship(batch));
    } catch {
      return "retryable";
    }
  }

  private _enqueue(batch: AgentEvent[]): boolean {
    if (!this._dbOk || !this._db) return false;
    try {
      // Inside the try: a payload JSON.stringify cannot encode (a cycle, a
      // BigInt) must cost this batch, not reject ship() or throw from the
      // crash path.
      const payload = batchToJson(batch);
      const size = Buffer.byteLength(payload, "utf8");
      this._db.prepare(
        "INSERT INTO queue (enqueued_at, size_bytes, payload) VALUES (?, ?, ?)",
      ).run(Date.now() / 1000, size, payload);
      this._evictIfOverBounds();
      return true;
    } catch (err) {
      console.warn(`[dunetrace] DurableRetryEmitter: failed to queue batch: ${err}`);
      return false;
    }
  }

  private _evictIfOverBounds(): void {
    if (!this._db) return;
    const row = this._db
      .prepare("SELECT COUNT(*) as count, COALESCE(SUM(size_bytes), 0) as total FROM queue")
      .get() as { count: number; total: number };
    let count = row.count;
    let totalBytes = row.total;
    let evicted = 0;

    while (count > this._maxQueueEvents || totalBytes > this._maxQueueBytes) {
      const oldest = this._db
        .prepare("SELECT id, size_bytes FROM queue ORDER BY id ASC LIMIT 1")
        .get() as { id: number; size_bytes: number } | undefined;
      if (!oldest) break;
      this._db.prepare("DELETE FROM queue WHERE id = ?").run(oldest.id);
      count -= 1;
      totalBytes -= oldest.size_bytes;
      evicted += 1;
    }

    if (evicted > 0) {
      this._evictedSinceWarning += evicted;
      const now = process.hrtime.bigint();
      const sixtySecondsNs = 60_000_000_000n;
      if (
        this._lastEvictionWarningNs === null ||
        now - this._lastEvictionWarningNs >= sixtySecondsNs
      ) {
        console.warn(
          `[dunetrace] DurableRetryEmitter: evicted ${this._evictedSinceWarning} oldest ` +
            `batch(es) from the disk queue at ${this._path} (over the ` +
            `${this._maxQueueEvents}-event / ${this._maxQueueBytes}-byte cap) — this is ` +
            "silent data loss during a long outage.",
        );
        this._evictedSinceWarning = 0;
        this._lastEvictionWarningNs = now;
      }
    }
  }

  /**
   * Retries due backlog, oldest first, if a retry is due. Resolves to the
   * number of batches this call delivered (0 when not due). Never rejects.
   * Awaited by ship() before it attempts the new batch, matching Python's
   * "retry backlog first, then ship the new batch" sequencing; the difference
   * forced by TypeScript is that this is a Promise instead of a blocking call,
   * since inner.ship() has no synchronous form (fetch is async-only).
   *
   * At most one drain runs at a time. Python gets that for free from its one
   * drain thread; here the client's tick fires ship() without awaiting the
   * last one, and retryPending() from the same tick, so a drain that outlasts
   * the retry interval (a slow backend, a long backlog) would overlap the
   * next and both would send the same rows. A call that finds a drain running
   * waits for it and reports 0 of its own.
   */
  private _maybeRetryBacklog(): Promise<number> {
    if (this._draining !== null) return this._draining.then(() => 0);
    const now = Number(process.hrtime.bigint() / 1_000_000n); // ms
    if (now < this._nextRetryAt) return Promise.resolve(0);
    const jitter = (Math.random() * 2 - 1) * this._retryJitterMs;
    this._nextRetryAt = now + this._retryIntervalMs + jitter;

    if (!this._dbOk || !this._db) return Promise.resolve(0);

    const drain = this._drainBacklog(this._db);
    this._draining = drain;
    // Registered before any caller's await, so `_draining` is clear by the
    // time the caller that started this drain carries on.
    const clear = (): void => {
      if (this._draining === drain) this._draining = null;
    };
    drain.then(clear, clear);
    return drain;
  }

  /** One pass over the backlog, stopping at the first retryable failure — same
   * ordering guarantee as Python's version. Never rejects. */
  private async _drainBacklog(db: SqliteDatabase): Promise<number> {
    let delivered = 0;
    let undecodable = 0;
    try {
      const rows = db
        .prepare("SELECT id, payload FROM queue ORDER BY id ASC LIMIT ?")
        .all(this._maxBatchesPerRetry) as QueueRow[];
      for (const row of rows) {
        let batch: AgentEvent[];
        try {
          batch = batchFromJson(row.payload);
        } catch {
          // A row this build cannot decode (a truncated write, a payload from
          // another version) can never be delivered, and the loop stops at
          // the first failure, so leaving it would block the queue for good.
          db.prepare("DELETE FROM queue WHERE id = ?").run(row.id);
          undecodable += 1;
          continue;
        }
        const outcome = await this._innerOutcome(batch);
        if (outcome === "retryable") break; // still down — stop rather than skip ahead out of order
        // Delivered, or refused for good (already logged by the inner
        // emitter). Either way it leaves the queue: keeping a rejected batch
        // would retry it every interval and hold up everything behind it.
        db.prepare("DELETE FROM queue WHERE id = ?").run(row.id);
        if (outcome === "delivered") delivered += 1;
      }
    } catch (err) {
      console.warn(`[dunetrace] DurableRetryEmitter: retry attempt failed: ${err}`);
    }
    if (undecodable > 0) {
      console.warn(
        `[dunetrace] DurableRetryEmitter: discarded ${undecodable} queued batch(es) from ` +
          `${this._path} that could not be decoded.`,
      );
    }
    return delivered;
  }
}
