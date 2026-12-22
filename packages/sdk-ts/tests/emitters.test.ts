/**
 * Tests for DurableRetryEmitter — the disk-backed queue wrapping any
 * BatchEmitter so failed batches survive a backend outage across process
 * restarts, rather than being dropped. Ported from
 * packages/sdk-py/tests/test_durable_retry_emitter.py — same coverage,
 * adapted for ship() being async here (Node's fetch has no synchronous form).
 *
 * No network required. Uses a real SQLite file per test (a temp path), not a
 * mock — this is exactly the kind of persistence-correctness logic that's
 * worth verifying against the real thing.
 */

import * as fs from "node:fs";
import * as http from "node:http";
import * as net from "node:net";
import * as os from "node:os";
import * as path from "node:path";
import { spawn, type ChildProcess } from "node:child_process";
import { randomUUID } from "node:crypto";
import { fileURLToPath } from "node:url";
import { describe, it, expect, beforeEach, afterEach, vi } from "vitest";
import {
  DurableRetryEmitter,
  DEFAULT_QUEUE_PATH,
  HttpBatchEmitter,
  NoopBatchEmitter,
  type BatchEmitter,
  type ShipOutcome,
} from "../src/emitters.js";
import { Dunetrace } from "../src/client.js";
import type { AgentEvent, EventType } from "../src/models.js";

const PKG_ROOT = path.join(path.dirname(fileURLToPath(import.meta.url)), "..");

function event(runId = "run-1", eventType: EventType = "run.started"): AgentEvent {
  return {
    event_id: randomUUID(),
    event_type: eventType,
    run_id: runId,
    agent_id: "agent-1",
    agent_version: "v1",
    step_index: 0,
    timestamp: Date.now() / 1000,
    payload: { k: "v" },
  };
}

/** Returns canned true/false results in order; records every batch it saw. */
class ScriptedEmitter implements BatchEmitter {
  private _results: boolean[];
  received: string[][] = [];

  constructor(results: boolean[]) {
    this._results = [...results];
  }

  async ship(batch: AgentEvent[]): Promise<boolean> {
    this.received.push(batch.map((e) => e.run_id));
    if (this._results.length === 0) return true;
    return this._results.shift()!;
  }
}

class AlwaysFails implements BatchEmitter {
  callCount = 0;
  async ship(_batch: AgentEvent[]): Promise<boolean> {
    this.callCount += 1;
    return false;
  }
}

class AlwaysSucceeds implements BatchEmitter {
  received: AgentEvent[] = [];
  async ship(batch: AgentEvent[]): Promise<boolean> {
    this.received.push(...batch);
    return true;
  }
}

let queuePath: string;

beforeEach(() => {
  queuePath = path.join(os.tmpdir(), `dunetrace-test-queue-${process.pid}-${Math.random()}.db`);
});

afterEach(() => {
  for (const p of [queuePath, queuePath + "-journal", queuePath + "-wal", queuePath + "-shm"]) {
    if (fs.existsSync(p)) fs.unlinkSync(p);
  }
});

function rowCount(dbPath: string): number {
  // eslint-disable-next-line @typescript-eslint/no-var-requires
  const Database = require("better-sqlite3");
  const db = new Database(dbPath);
  try {
    return (db.prepare("SELECT COUNT(*) as c FROM queue").get() as { c: number }).c;
  } finally {
    db.close();
  }
}

/** Every queued batch, oldest first, decoded. */
function queuedBatches(dbPath: string): AgentEvent[][] {
  // eslint-disable-next-line @typescript-eslint/no-var-requires
  const Database = require("better-sqlite3");
  const db = new Database(dbPath);
  try {
    return (db.prepare("SELECT payload FROM queue ORDER BY id").all() as { payload: string }[])
      .map((r) => JSON.parse(r.payload) as AgentEvent[]);
  } finally {
    db.close();
  }
}

function queuedRunIds(dbPath: string): string[][] {
  return queuedBatches(dbPath).map((b) => b.map((e) => e.run_id));
}

/** Answers through shipWithOutcome with scripted outcomes, then "delivered". */
class OutcomeEmitter implements BatchEmitter {
  private _outcomes: ShipOutcome[];
  received: string[][] = [];

  constructor(outcomes: ShipOutcome[] = []) {
    this._outcomes = [...outcomes];
  }

  async ship(batch: AgentEvent[]): Promise<boolean> {
    return (await this.shipWithOutcome(batch)) === "delivered";
  }

  async shipWithOutcome(batch: AgentEvent[]): Promise<ShipOutcome> {
    this.received.push(batch.map((e) => e.run_id));
    return this._outcomes.shift() ?? "delivered";
  }
}

/** A backend that is down until `up` is set. ship() only, like a custom emitter. */
class SwitchableBackend implements BatchEmitter {
  up = false;
  delivered: AgentEvent[] = [];
  async ship(batch: AgentEvent[]): Promise<boolean> {
    if (!this.up) return false;
    this.delivered.push(...batch);
    return true;
  }
}

function deferred(): { promise: Promise<void>; resolve: () => void } {
  let resolve!: () => void;
  const promise = new Promise<void>((r) => { resolve = r; });
  return { promise, resolve };
}

const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));

/** Polls `cond` until it holds or `timeoutMs` passes; returns its last value. */
async function waitFor(cond: () => boolean, timeoutMs = 3000): Promise<boolean> {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    if (cond()) return true;
    await sleep(10);
  }
  return cond();
}

function countBy(values: string[]): Map<string, number> {
  const counts = new Map<string, number>();
  for (const v of values) counts.set(v, (counts.get(v) ?? 0) + 1);
  return counts;
}

/** Silences console.warn / stderr for a test that provokes them on purpose. */
function muteLogs(): { warn: ReturnType<typeof vi.spyOn>; restore: () => void } {
  const warn = vi.spyOn(console, "warn").mockImplementation(() => {});
  const stderr = vi.spyOn(process.stderr, "write").mockImplementation(() => true);
  return { warn, restore: () => { warn.mockRestore(); stderr.mockRestore(); } };
}

// ── Basic ship() delegation and queuing on failure ──────────────────────────

describe("DurableRetryEmitter — ship() delegation", () => {
  it("passes through inner success", async () => {
    const inner = new AlwaysSucceeds();
    const emitter = new DurableRetryEmitter(inner, { queuePath });
    const result = await emitter.ship([event()]);
    expect(result).toBe(true);
    expect(inner.received.length).toBe(1);
    expect(rowCount(queuePath)).toBe(0); // nothing queued — it succeeded
  });

  it("queues inner failure and ship() still resolves true", async () => {
    // Once durably queued, ship() reports success — the caller's ring buffer
    // doesn't need to hold onto it anymore.
    const inner = new AlwaysFails();
    const emitter = new DurableRetryEmitter(inner, { queuePath });
    const result = await emitter.ship([event()]);
    expect(result).toBe(true);
    expect(rowCount(queuePath)).toBe(1);
  });

  it("persists the queue across emitter instances (simulated restart)", async () => {
    const inner1 = new AlwaysFails();
    const emitter1 = new DurableRetryEmitter(inner1, { queuePath });
    await emitter1.ship([event("r1")]);
    expect(rowCount(queuePath)).toBe(1);

    const inner2 = new AlwaysSucceeds();
    const emitter2 = new DurableRetryEmitter(inner2, { queuePath });
    (emitter2 as any)._nextRetryAt = 0; // force the backlog check to run immediately
    await emitter2.ship([event("r2")]);

    expect(rowCount(queuePath)).toBe(0); // backlog drained
    const runIds = inner2.received.map((e) => e.run_id);
    expect(runIds).toContain("r1");
    expect(runIds).toContain("r2");
  });
});

// ── Backlog retry ordering and cadence ──────────────────────────────────────

describe("DurableRetryEmitter — backlog retry", () => {
  it("drains the backlog oldest first", async () => {
    const inner = new AlwaysFails();
    const emitter = new DurableRetryEmitter(inner, { queuePath });
    await emitter.ship([event("r1")]);
    await emitter.ship([event("r2")]);
    await emitter.ship([event("r3")]);
    expect(rowCount(queuePath)).toBe(3);

    const recording = new ScriptedEmitter([true, true, true]);
    (emitter as any)._inner = recording;
    (emitter as any)._nextRetryAt = 0;
    await emitter.ship([event("r4")]); // triggers backlog drain, then ships r4

    // First three ship() calls on the inner emitter are the backlog, in order.
    expect(recording.received[0]).toEqual(["r1"]);
    expect(recording.received[1]).toEqual(["r2"]);
    expect(recording.received[2]).toEqual(["r3"]);
    expect(rowCount(queuePath)).toBe(0);
  });

  it("stops retrying at the first failure, preserving order", async () => {
    const inner = new AlwaysFails();
    const emitter = new DurableRetryEmitter(inner, { queuePath });
    await emitter.ship([event("r1")]);
    await emitter.ship([event("r2")]);
    expect(rowCount(queuePath)).toBe(2);

    // r1 (backlog) succeeds, r2 (backlog) fails again -> retry stops, doesn't
    // skip ahead. r3 (the new ship() call's own batch) also fails -> queued.
    const recording = new ScriptedEmitter([true, false, false]);
    (emitter as any)._inner = recording;
    (emitter as any)._nextRetryAt = 0;
    await emitter.ship([event("r3")]);

    expect(rowCount(queuePath)).toBe(2); // r2 (still queued) and r3 (newly queued)
  });

  it("does not retry before the interval elapses", async () => {
    const inner = new AlwaysFails();
    const emitter = new DurableRetryEmitter(inner, {
      queuePath,
      retryIntervalMs: 30_000,
      retryJitterMs: 5_000,
    });
    await emitter.ship([event("r1")]);
    expect(rowCount(queuePath)).toBe(1);

    const recording = new AlwaysSucceeds();
    (emitter as any)._inner = recording;
    // _nextRetryAt was set in the future by the first ship() call — don't reset it.
    await emitter.ship([event("r2")]);

    // r1 must still be queued — the retry interval hasn't elapsed.
    expect(rowCount(queuePath)).toBe(1);
    const runIds = recording.received.map((e) => e.run_id);
    expect(runIds).toEqual(["r2"]);
  });

  it("jitters the next retry time around the configured interval", async () => {
    const emitter = new DurableRetryEmitter(new AlwaysSucceeds(), {
      queuePath,
      retryIntervalMs: 30_000,
      retryJitterMs: 5_000,
    });
    const before = Number(process.hrtime.bigint() / 1_000_000n);
    await emitter.ship([event()]);
    const after = Number(process.hrtime.bigint() / 1_000_000n);
    // nextRetryAt should land within [25s, 35s] from "now"
    expect((emitter as any)._nextRetryAt).toBeGreaterThanOrEqual(before + 25_000);
    expect((emitter as any)._nextRetryAt).toBeLessThanOrEqual(after + 35_000);
  });
});

// ── Bounded queue + eviction ─────────────────────────────────────────────────

describe("DurableRetryEmitter — bounded queue eviction", () => {
  it("evicts the oldest batch when the event cap is exceeded", async () => {
    const inner = new AlwaysFails();
    const emitter = new DurableRetryEmitter(inner, { queuePath, maxQueueEvents: 2 });
    await emitter.ship([event("r1")]);
    await emitter.ship([event("r2")]);
    await emitter.ship([event("r3")]); // should evict r1

    // eslint-disable-next-line @typescript-eslint/no-var-requires
    const Database = require("better-sqlite3");
    const db = new Database(queuePath);
    const payloads = (
      db.prepare("SELECT payload FROM queue ORDER BY id").all() as { payload: string }[]
    ).map((r) => r.payload);
    db.close();

    expect(payloads.length).toBe(2);
    expect(payloads[0]).not.toContain('"r1"');
    expect(payloads[0]).toContain("r2");
    expect(payloads[1]).toContain("r3");
  });

  it("evicts the oldest batch when the byte cap is exceeded", async () => {
    const oneBatchSize = Buffer.byteLength(JSON.stringify([event("r1")]), "utf8");
    const inner = new AlwaysFails();
    // Cap large enough for exactly one batch, too small for two.
    const emitter = new DurableRetryEmitter(inner, {
      queuePath,
      maxQueueBytes: oneBatchSize + 10,
    });
    await emitter.ship([event("r1")]);
    expect(rowCount(queuePath)).toBe(1);
    await emitter.ship([event("r2")]);
    expect(rowCount(queuePath)).toBe(1); // r1 evicted, only r2 (the newest) survives
  });

  it("logs a warning on eviction", async () => {
    const inner = new AlwaysFails();
    const emitter = new DurableRetryEmitter(inner, { queuePath, maxQueueEvents: 1 });
    await emitter.ship([event("r1")]);
    const warnSpy = vi.spyOn(console, "warn").mockImplementation(() => {});
    await emitter.ship([event("r2")]);
    expect(warnSpy).toHaveBeenCalled();
    expect(warnSpy.mock.calls.some((c) => String(c[0]).includes("evicted"))).toBe(true);
    warnSpy.mockRestore();
  });

  it("still warns when hrtime starts near zero (freshly started process)", async () => {
    // Regression for the same bug class fixed in emitters.py this sprint:
    // comparing "now" against a 0 sentinel for "never warned" silently
    // suppresses the very first warning when the clock itself starts near
    // zero — which for process.hrtime.bigint() is the *normal* case at
    // process start, not a rare edge case like Python's boot-time uptime.
    const realHrtime = process.hrtime.bigint;
    let callCount = 0;
    vi.spyOn(process.hrtime, "bigint").mockImplementation(() => {
      callCount += 1;
      return BigInt(5_000_000); // 5ms since an arbitrary origin — deliberately tiny
    });
    try {
      const inner = new AlwaysFails();
      const emitter = new DurableRetryEmitter(inner, { queuePath, maxQueueEvents: 1 });
      await emitter.ship([event("r1")]);
      const warnSpy = vi.spyOn(console, "warn").mockImplementation(() => {});
      await emitter.ship([event("r2")]);
      expect(warnSpy.mock.calls.some((c) => String(c[0]).includes("evicted"))).toBe(true);
      warnSpy.mockRestore();
    } finally {
      process.hrtime.bigint = realHrtime;
      expect(callCount).toBeGreaterThan(0);
    }
  });

  it("rate-limits the eviction warning to once per minute", async () => {
    const inner = new AlwaysFails();
    const emitter = new DurableRetryEmitter(inner, { queuePath, maxQueueEvents: 1 });
    await emitter.ship([event("r1")]); // fills the single slot, no eviction yet

    // Simulate the rate-limit window already being "fresh" (just warned).
    (emitter as any)._lastEvictionWarningNs = process.hrtime.bigint();

    const warnSpy = vi.spyOn(console, "warn").mockImplementation(() => {});
    await emitter.ship([event("r2")]); // evicts r1 — but warning is rate-limited
    expect(warnSpy.mock.calls.some((c) => String(c[0]).includes("evicted"))).toBe(false);
    warnSpy.mockRestore();

    // The eviction still happened even though the warning was suppressed.
    expect(rowCount(queuePath)).toBe(1);
  });
});

// ── Graceful degradation ─────────────────────────────────────────────────────

describe("DurableRetryEmitter — graceful degradation", () => {
  it("does not crash when the queue path is unwritable", async () => {
    const inner = new AlwaysFails();
    const emitter = new DurableRetryEmitter(inner, {
      queuePath: "/nonexistent-root-xyz/queue.db",
    });
    expect((emitter as any)._dbOk).toBe(false);
    const result = await emitter.ship([event()]);
    expect(result).toBe(false); // can't queue, can't deliver — honest failure, no crash
  });
});

// ── Path resolution ───────────────────────────────────────────────────────────

describe("DurableRetryEmitter — queue path resolution", () => {
  it("prefers the explicit constructor path", () => {
    const emitter = new DurableRetryEmitter(new AlwaysSucceeds(), { queuePath });
    expect((emitter as any)._path).toBe(queuePath);
  });

  it("falls back to DUNETRACE_QUEUE_PATH when no explicit path is given", () => {
    const prev = process.env.DUNETRACE_QUEUE_PATH;
    process.env.DUNETRACE_QUEUE_PATH = queuePath;
    try {
      const emitter = new DurableRetryEmitter(new AlwaysSucceeds());
      expect((emitter as any)._path).toBe(queuePath);
    } finally {
      if (prev === undefined) delete process.env.DUNETRACE_QUEUE_PATH;
      else process.env.DUNETRACE_QUEUE_PATH = prev;
    }
  });

  it("defaults to ~/.dunetrace/queue-ts.db", () => {
    expect(DEFAULT_QUEUE_PATH).toBe(path.join(os.homedir(), ".dunetrace", "queue-ts.db"));
  });

  it("uses a filename distinct from the Python SDK's queue.db", () => {
    // The whole point of the distinct name — a mixed Python+TS deployment
    // sharing ~/.dunetrace/ must not have one SDK's queue corrupt the other's.
    expect(path.basename(DEFAULT_QUEUE_PATH)).not.toBe("queue.db");
  });
});

// ── Missing optional dependency (TS-specific — Python has no equivalent   ──
// since sqlite3 is stdlib there, not an optional peer dependency here)     ──

describe("DurableRetryEmitter — missing better-sqlite3", () => {
  it("degrades gracefully when better-sqlite3 cannot be required", async () => {
    // Patching the resolved better-sqlite3 module's own export to throw when
    // constructed reaches the same code path (_initDb's try/catch around the
    // require + `new Database(...)` call) as the module being entirely
    // absent, without fighting Vite's module graph over what "not installed"
    // means under its own SSR transform.
    const betterSqlite3 = require("better-sqlite3");
    const realDefault = betterSqlite3;
    const throwingCtor = function () {
      throw new Error("Cannot find module 'better-sqlite3'");
    };
    require.cache[require.resolve("better-sqlite3")]!.exports = throwingCtor;
    const warnSpy = vi.spyOn(console, "warn").mockImplementation(() => {});
    try {
      const inner = new AlwaysFails();
      const emitter = new DurableRetryEmitter(inner, { queuePath });
      expect((emitter as any)._dbOk).toBe(false);
      const result = await emitter.ship([event()]);
      expect(result).toBe(false); // honest failure, no crash
      expect(
        warnSpy.mock.calls.some((c) => String(c[0]).toLowerCase().includes("better-sqlite3")),
      ).toBe(true);
    } finally {
      require.cache[require.resolve("better-sqlite3")]!.exports = realDefault;
      warnSpy.mockRestore();
    }
  });
});

// ── HttpBatchEmitter / NoopBatchEmitter — needed as the "inner" for the   ──
// tests above to be meaningful, and to confirm the extraction from        ──
// client.ts's old private _ship() preserved behavior.                     ──

describe("HttpBatchEmitter", () => {
  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it("resolves true on a 2xx response", async () => {
    vi.stubGlobal("fetch", async () => new Response("{}", { status: 200 }));
    const emitter = new HttpBatchEmitter("http://localhost:8001", "key");
    expect(await emitter.ship([event()])).toBe(true);
  });

  it("resolves false on a non-2xx response", async () => {
    vi.stubGlobal("fetch", async () => new Response("{}", { status: 500 }));
    const emitter = new HttpBatchEmitter("http://localhost:8001", "key");
    expect(await emitter.ship([event()])).toBe(false);
  });

  it("resolves false, never throws, on a network error", async () => {
    vi.stubGlobal("fetch", async () => {
      throw new Error("network error");
    });
    const emitter = new HttpBatchEmitter("http://localhost:8001", "key");
    await expect(emitter.ship([event()])).resolves.toBe(false);
  });
});

describe("NoopBatchEmitter", () => {
  it("always resolves true and ships nowhere", async () => {
    const emitter = new NoopBatchEmitter();
    expect(await emitter.ship([event()])).toBe(true);
  });
});

// ── Local HTTP ingest stand-in, for the end-to-end tests below ───────────────

/** Records every event POSTed to it and answers 202, like ingest. */
function ingestServer(onEvents: (events: AgentEvent[]) => void): http.Server {
  return http.createServer((req, res) => {
    const chunks: Buffer[] = [];
    req.on("data", (c: Buffer) => chunks.push(c));
    req.on("end", () => {
      try {
        const body = JSON.parse(Buffer.concat(chunks).toString("utf8")) as { events?: AgentEvent[] };
        onEvents(body.events ?? []);
      } catch {
        /* a malformed body records nothing */
      }
      res.writeHead(202, { "Content-Type": "application/json" }).end("{}");
    });
  });
}

function listen(server: http.Server, port = 0): Promise<number> {
  return new Promise((resolve, reject) => {
    server.once("error", reject);
    server.listen(port, "127.0.0.1", () => resolve((server.address() as net.AddressInfo).port));
  });
}

/** Stops listening and drops kept-alive sockets, so the port refuses at once. */
function closeServer(server: http.Server): Promise<void> {
  return new Promise((resolve) => {
    server.closeAllConnections();
    server.close(() => resolve());
  });
}

/** A port nothing is listening on: a backend that is down. */
async function freePort(): Promise<number> {
  const probe = net.createServer();
  const port = await new Promise<number>((resolve) => {
    probe.listen(0, "127.0.0.1", () => resolve((probe.address() as net.AddressInfo).port));
  });
  await new Promise((r) => probe.close(r));
  return port;
}

// ── Problem 1: shipSync, the crash path ──────────────────────────────────────

describe("DurableRetryEmitter — shipSync (crash path)", () => {
  it("delivers through the inner emitter's shipSync", () => {
    const seen: AgentEvent[][] = [];
    const inner: BatchEmitter = {
      ship: async () => false,
      shipSync: (batch) => { seen.push(batch); return true; },
    };
    const emitter = new DurableRetryEmitter(inner, { queuePath });
    const batch = [event("r1")];
    expect(emitter.shipSync!(batch)).toBe(true);
    expect(seen).toEqual([batch]);
    expect(rowCount(queuePath)).toBe(0);
  });

  it.each([
    ["returns false", (): boolean => false],
    ["throws", (): boolean => { throw new Error("spawn failed"); }],
  ])("queues the batch when the inner shipSync %s", (_label, impl) => {
    const inner: BatchEmitter = { ship: async () => false, shipSync: impl };
    const emitter = new DurableRetryEmitter(inner, { queuePath });
    expect(emitter.shipSync!([event("r1")])).toBe(true);
    expect(queuedRunIds(queuePath)).toEqual([["r1"]]);
  });

  it("queues the batch when the inner emitter has no shipSync", () => {
    const emitter = new DurableRetryEmitter(new AlwaysFails(), { queuePath });
    expect(emitter.shipSync!([event("r1")])).toBe(true);
    expect(queuedRunIds(queuePath)).toEqual([["r1"]]);
  });

  it("queues every event_id unchanged", () => {
    const emitter = new DurableRetryEmitter(new AlwaysFails(), { queuePath });
    const batch = [event("r1"), event("r1", "run.errored")];
    emitter.shipSync!(batch);
    expect(queuedBatches(queuePath)[0]!.map((e) => e.event_id)).toEqual(batch.map((e) => e.event_id));
  });

  it("never throws, even with no queue to fall back on", () => {
    const logs = muteLogs();
    try {
      const inner: BatchEmitter = {
        ship: async () => false,
        shipSync: () => { throw new Error("spawn failed"); },
      };
      const emitter = new DurableRetryEmitter(inner, { queuePath: "/nonexistent-root-xyz/queue.db" });
      expect(() => emitter.shipSync!([event()])).not.toThrow();
      expect(emitter.shipSync!([event()])).toBe(false);
    } finally {
      logs.restore();
    }
  });

  it("the client's crash hook leaves run.errored in the queue", async () => {
    const dt = new Dunetrace({
      emitter: new DurableRetryEmitter(new AlwaysFails(), { queuePath }),
      implicitRuns: true,
      flushIntervalMs: 60_000,
      flushOnExit: false,
    });
    try {
      expect(dt._recordCrash(new Error("boom"))).toBe(1);
      const types = queuedBatches(queuePath).flat().map((e) => e.event_type);
      expect(types).toEqual(["run.started", "run.errored"]);
    } finally {
      await dt.shutdown();
    }
  });
});

describe("DurableRetryEmitter — crash in a real process", () => {
  const tsx = path.join(PKG_ROOT, "node_modules", ".bin", "tsx");

  // One probe, two roles. "crash": an uncaught exception with the backend
  // down. "deliver": a fresh process, backend back up, nothing of its own to
  // send, so only the idle drain tick can deliver the backlog. The parent
  // kills it once the queue is empty.
  const PROBE = `
import { Dunetrace } from "./src/client.js";
import { DurableRetryEmitter, HttpBatchEmitter } from "./src/emitters.js";
const endpoint = process.env.DT_ENDPOINT as string;
const emitter = new DurableRetryEmitter(new HttpBatchEmitter(endpoint), {
  queuePath: process.env.DT_QUEUE, retryIntervalMs: 50, retryJitterMs: 0,
});
if (process.env.DT_MODE === "crash") {
  new Dunetrace({ endpoint, emitter, implicitRuns: true, defaultAgentId: "crash-agent", flushIntervalMs: 60000 });
  setTimeout(() => { throw new Error("boom"); }, 0);
} else {
  new Dunetrace({ endpoint, emitter, implicitRuns: false, flushIntervalMs: 25 });
  setInterval(() => {}, 1000);
}
`;

  function start(probe: string, env: Record<string, string>): {
    child: ChildProcess;
    exited: Promise<{ code: number | null; stderr: string }>;
  } {
    const child = spawn(path.join(PKG_ROOT, "node_modules", ".bin", "tsx"), [probe], {
      cwd: PKG_ROOT,
      env: { ...process.env, ...env },
      stdio: ["ignore", "ignore", "pipe"],
    });
    let stderr = "";
    child.stderr!.on("data", (d: Buffer) => { stderr += d.toString(); });
    const exited = new Promise<{ code: number | null; stderr: string }>((resolve) => {
      child.on("close", (code) => resolve({ code, stderr }));
    });
    return { child, exited };
  }

  it("an uncaught exception with the server down leaves run.errored in the queue, and a new process delivers it", async () => {
    if (!fs.existsSync(tsx)) return; // devDependency missing; nothing to assert
    const probe = path.join(PKG_ROOT, `durable-crash-probe-${process.pid}.ts`);
    fs.writeFileSync(probe, PROBE);
    const received: AgentEvent[] = [];
    const server = ingestServer((events) => received.push(...events));
    try {
      const port = await freePort();
      const endpoint = `http://127.0.0.1:${port}`;

      const crash = await start(probe, { DT_MODE: "crash", DT_ENDPOINT: endpoint, DT_QUEUE: queuePath }).exited;
      expect(crash.code).not.toBe(0); // it really crashed
      expect(crash.stderr).toContain("boom");
      const queued = queuedBatches(queuePath).flat();
      expect(queued.map((e) => e.event_type)).toContain("run.errored");

      await listen(server, port);
      const deliver = start(probe, { DT_MODE: "deliver", DT_ENDPOINT: endpoint, DT_QUEUE: queuePath });
      try {
        expect(await waitFor(() => rowCount(queuePath) === 0, 20_000)).toBe(true);
      } finally {
        deliver.child.kill();
        await deliver.exited;
      }
      expect(received.map((e) => e.event_id).sort()).toEqual(queued.map((e) => e.event_id).sort());
      expect(received.map((e) => e.event_type)).toContain("run.errored");
    } finally {
      fs.rmSync(probe, { force: true });
      await closeServer(server);
    }
  }, 60_000);
});

// ── Problem 2: rejected vs retryable ─────────────────────────────────────────

describe("DurableRetryEmitter — rejected vs retryable failures", () => {
  afterEach(() => {
    vi.unstubAllGlobals();
  });

  function respond(status: number): void {
    vi.stubGlobal("fetch", async () => new Response("{}", { status }));
  }

  function durableHttp(timeoutMs = 5000): DurableRetryEmitter {
    return new DurableRetryEmitter(new HttpBatchEmitter("http://localhost:8001", "key", timeoutMs), { queuePath });
  }

  it.each([400, 401, 403, 413, 422])("HTTP %i is rejected: not queued, ship() resolves false", async (status) => {
    respond(status);
    const logs = muteLogs();
    try {
      expect(await durableHttp().ship([event("r1")])).toBe(false);
      expect(rowCount(queuePath)).toBe(0);
    } finally {
      logs.restore();
    }
  });

  it.each([408, 429, 500, 503])("HTTP %i is retryable: queued", async (status) => {
    respond(status);
    expect(await durableHttp().ship([event("r1")])).toBe(true);
    expect(queuedRunIds(queuePath)).toEqual([["r1"]]);
  });

  it("a network error is retryable: queued", async () => {
    vi.stubGlobal("fetch", async () => { throw new TypeError("fetch failed"); });
    const logs = muteLogs();
    try {
      expect(await durableHttp().ship([event("r1")])).toBe(true);
      expect(queuedRunIds(queuePath)).toEqual([["r1"]]);
    } finally {
      logs.restore();
    }
  });

  it("a timeout is retryable: queued", async () => {
    vi.stubGlobal("fetch", (_url: string, init: RequestInit) =>
      new Promise((_resolve, reject) => {
        init.signal!.addEventListener("abort", () => reject(new DOMException("aborted", "AbortError")));
      }));
    const logs = muteLogs();
    try {
      expect(await durableHttp(20).ship([event("r1")])).toBe(true);
      expect(queuedRunIds(queuePath)).toEqual([["r1"]]);
    } finally {
      logs.restore();
    }
  });
});

describe("HttpBatchEmitter — ship outcomes", () => {
  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it.each([
    [200, "delivered"], [202, "delivered"],
    [400, "rejected"], [401, "rejected"], [403, "rejected"], [404, "rejected"],
    [413, "rejected"], [422, "rejected"],
    [408, "retryable"], [429, "retryable"], [500, "retryable"], [502, "retryable"], [503, "retryable"],
  ] as const)("HTTP %i -> %s", async (status, outcome) => {
    vi.stubGlobal("fetch", async () => new Response("{}", { status }));
    const logs = muteLogs();
    try {
      const emitter = new HttpBatchEmitter("http://localhost:8001", "key");
      expect(await emitter.shipWithOutcome!([event()])).toBe(outcome);
    } finally {
      logs.restore();
    }
  });

  it("a network error -> retryable", async () => {
    vi.stubGlobal("fetch", async () => { throw new TypeError("fetch failed"); });
    const logs = muteLogs();
    try {
      const emitter = new HttpBatchEmitter("http://localhost:8001", "key");
      expect(await emitter.shipWithOutcome!([event()])).toBe("retryable");
    } finally {
      logs.restore();
    }
  });

  it.each([200, 202, 400, 401, 408, 429, 500, 503])("ship() still resolves true only for 2xx (HTTP %i)", async (status) => {
    vi.stubGlobal("fetch", async () => new Response("{}", { status }));
    const logs = muteLogs();
    try {
      const emitter = new HttpBatchEmitter("http://localhost:8001", "key");
      expect(await emitter.ship([event()])).toBe(status < 300);
    } finally {
      logs.restore();
    }
  });

  it("logs a rejection with its status and event count, never the key or contents, once a minute", async () => {
    // The body echoes the request, as a 422 from FastAPI does.
    vi.stubGlobal("fetch", async () => new Response('{"detail":"TOP-SECRET-CONTENT"}', { status: 401 }));
    const logs = muteLogs();
    try {
      const emitter = new HttpBatchEmitter("http://localhost:8001", "dt_live_SECRETKEY");
      const secret = { ...event(), payload: { prompt: "TOP-SECRET-CONTENT" } };
      const batch = [secret, event()];
      await emitter.ship(batch);
      await emitter.ship(batch);
      await emitter.ship(batch);
      const lines = () => logs.warn.mock.calls.map((c: unknown[]) => c.map(String).join(" "));
      expect(lines()).toHaveLength(1);
      expect(lines()[0]).toContain("401");
      expect(lines()[0]).toContain("2 event");

      // A minute on, the next rejection logs again and counts the ones held back.
      (emitter as any)._lastRejectionWarningNs -= 61_000_000_000n;
      await emitter.ship(batch);
      expect(lines()).toHaveLength(2);
      expect(lines()[1]).toContain("2 more");
      for (const line of lines()) {
        expect(line).not.toContain("SECRETKEY");
        expect(line).not.toContain("TOP-SECRET-CONTENT");
      }
    } finally {
      logs.restore();
    }
  });
});

describe("DurableRetryEmitter — a rejected batch at the front of the queue", () => {
  afterEach(() => {
    vi.unstubAllGlobals();
  });

  async function queueOf(runIds: string[]): Promise<DurableRetryEmitter> {
    const emitter = new DurableRetryEmitter(new AlwaysFails(), { queuePath });
    for (const id of runIds) await emitter.ship([event(id)]);
    expect(queuedRunIds(queuePath)).toEqual(runIds.map((id) => [id]));
    return emitter;
  }

  it("is deleted, and the batches behind it are delivered", async () => {
    const emitter = await queueOf(["r1", "r2", "r3"]);
    const inner = new OutcomeEmitter(["rejected", "delivered", "delivered", "delivered"]);
    (emitter as any)._inner = inner;
    (emitter as any)._nextRetryAt = 0;
    await emitter.ship([event("r4")]);
    expect(inner.received).toEqual([["r1"], ["r2"], ["r3"], ["r4"]]);
    expect(rowCount(queuePath)).toBe(0);
  });

  it("the same against a real HTTP 422", async () => {
    const emitter = await queueOf(["r1", "r2", "r3"]);
    const delivered: string[] = [];
    vi.stubGlobal("fetch", async (_url: string, init: RequestInit) => {
      const runId = (JSON.parse(String(init.body)) as { events: AgentEvent[] }).events[0]!.run_id;
      if (runId === "r1") return new Response("{}", { status: 422 });
      delivered.push(runId);
      return new Response("{}", { status: 202 });
    });
    const logs = muteLogs();
    try {
      (emitter as any)._inner = new HttpBatchEmitter("http://localhost:8001", "key");
      (emitter as any)._nextRetryAt = 0;
      expect(await emitter.ship([event("r4")])).toBe(true);
      expect(delivered).toEqual(["r2", "r3", "r4"]);
      expect(rowCount(queuePath)).toBe(0);
    } finally {
      logs.restore();
    }
  });

  it("a retryable failure while draining still stops, to keep order", async () => {
    const emitter = await queueOf(["r1", "r2", "r3"]);
    const inner = new OutcomeEmitter(["delivered", "retryable", "retryable"]);
    (emitter as any)._inner = inner;
    (emitter as any)._nextRetryAt = 0;
    await emitter.ship([event("r4")]);
    // r1 out, r2 failed again so r3 was never tried, r4 queued behind them.
    expect(inner.received).toEqual([["r1"], ["r2"], ["r4"]]);
    expect(queuedRunIds(queuePath)).toEqual([["r2"], ["r3"], ["r4"]]);
  });

  it("a queued row that cannot be decoded is discarded rather than blocking the queue", async () => {
    const emitter = new DurableRetryEmitter(new AlwaysFails(), { queuePath });
    (emitter as any)._nextRetryAt = Number.MAX_SAFE_INTEGER; // no drain until we ask
    // eslint-disable-next-line @typescript-eslint/no-var-requires
    const Database = require("better-sqlite3");
    const db = new Database(queuePath);
    db.prepare("INSERT INTO queue (enqueued_at, size_bytes, payload) VALUES (?, ?, ?)").run(0, 9, "{truncat");
    db.close();
    await emitter.ship([event("r1")]);
    expect(rowCount(queuePath)).toBe(2);

    const inner = new AlwaysSucceeds();
    (emitter as any)._inner = inner;
    (emitter as any)._nextRetryAt = 0;
    const logs = muteLogs();
    try {
      await emitter.ship([event("r2")]);
    } finally {
      logs.restore();
    }
    expect(inner.received.map((e) => e.run_id)).toEqual(["r1", "r2"]);
    expect(rowCount(queuePath)).toBe(0);
  });
});

// ── Problem 3: retry while idle, never two drains at once ────────────────────

describe("DurableRetryEmitter — retry while idle", () => {
  it("an idle client delivers its backlog once the server returns", async () => {
    const backend = new SwitchableBackend();
    const emitter = new DurableRetryEmitter(backend, { queuePath, retryIntervalMs: 30, retryJitterMs: 0 });
    const dt = new Dunetrace({ emitter, flushIntervalMs: 10, implicitRuns: false, flushOnExit: false });
    try {
      await dt.run("idle-agent", {}, async () => {});
      expect(await waitFor(() => queuedBatches(queuePath).flat().length === 2)).toBe(true);

      // The server is back. The agent sends nothing more, so only the drain
      // tick can deliver the backlog.
      backend.up = true;
      expect(await waitFor(() => rowCount(queuePath) === 0)).toBe(true);
      expect(backend.delivered.map((e) => e.event_type)).toEqual(["run.started", "run.completed"]);
    } finally {
      await dt.shutdown();
    }
  });

  it("retryPending() honours the retry interval", async () => {
    const emitter = new DurableRetryEmitter(new AlwaysFails(), { queuePath, retryIntervalMs: 30_000, retryJitterMs: 0 });
    await emitter.ship([event("r1")]); // schedules the next retry 30s out
    const inner = new AlwaysSucceeds();
    (emitter as any)._inner = inner;
    expect(await emitter.retryPending!()).toBe(0);
    expect(inner.received).toEqual([]);
    (emitter as any)._nextRetryAt = 0;
    expect(await emitter.retryPending!()).toBe(1);
    expect(inner.received.map((e) => e.run_id)).toEqual(["r1"]);
  });

  it("retryPending() gives the inner emitter its turn too", async () => {
    const inner = Object.assign(new AlwaysSucceeds(), { retryPending: vi.fn(async () => 2) });
    const emitter = new DurableRetryEmitter(inner, { queuePath });
    expect(await emitter.retryPending!()).toBe(2);
    expect(inner.retryPending).toHaveBeenCalledTimes(1);
  });

  it("overlapping drains never send a queued batch twice", async () => {
    const emitter = new DurableRetryEmitter(new AlwaysFails(), { queuePath });
    for (const id of ["r1", "r2", "r3"]) await emitter.ship([event(id)]);

    const gate = deferred();
    const sent: string[] = [];
    (emitter as any)._inner = {
      ship: async (batch: AgentEvent[]) => {
        sent.push(...batch.map((e) => e.run_id));
        await gate.promise; // a slow backend: the drain outlasts the retry interval
        return true;
      },
    } satisfies BatchEmitter;

    (emitter as any)._nextRetryAt = 0;
    const first = emitter.ship([event("n1")]);
    (emitter as any)._nextRetryAt = 0; // as if the interval elapsed mid-drain
    const second = emitter.ship([event("n2")]);
    (emitter as any)._nextRetryAt = 0;
    const third = emitter.retryPending!();
    gate.resolve();
    await Promise.all([first, second, third]);

    for (const [id, n] of countBy(sent)) expect(n, id).toBe(1);
    expect(sent.slice(0, 3)).toEqual(["r1", "r2", "r3"]); // backlog first, in order
    expect(new Set(sent)).toEqual(new Set(["r1", "r2", "r3", "n1", "n2"]));
    expect(rowCount(queuePath)).toBe(0);
  });

  it("the drain tick does not start retryPending() while one is still running", async () => {
    let calls = 0;
    const gate = deferred();
    const emitter: BatchEmitter = {
      ship: async () => true,
      retryPending: async () => { calls += 1; await gate.promise; return 0; },
    };
    const dt = new Dunetrace({ emitter, flushIntervalMs: 5, implicitRuns: false, flushOnExit: false });
    try {
      await sleep(60); // a dozen idle ticks
      expect(calls).toBe(1);
      gate.resolve();
      expect(await waitFor(() => calls > 1)).toBe(true); // ticks resume once it settles
    } finally {
      await dt.shutdown();
    }
  });
});

// ── Custom emitters that only implement ship() ───────────────────────────────

describe("a custom emitter that only implements ship()", () => {
  it("still receives every batch, and idle ticks leave it alone", async () => {
    const batches: AgentEvent[][] = [];
    const emitter: BatchEmitter = { ship: async (b) => { batches.push(b); return true; } };
    const dt = new Dunetrace({ emitter, flushIntervalMs: 5, implicitRuns: false, flushOnExit: false });
    try {
      await dt.run("plain-agent", {}, async () => {});
      expect(await waitFor(() => batches.length === 1)).toBe(true);
      await sleep(40); // idle ticks, with no retryPending to call
      expect(batches.flat().map((e) => e.event_type)).toEqual(["run.started", "run.completed"]);
    } finally {
      await dt.shutdown();
    }
  });

  it("a ship() that throws synchronously never reaches the agent", async () => {
    let calls = 0;
    const emitter = { ship: () => { calls += 1; throw new Error("bug in a custom emitter"); } } as unknown as BatchEmitter;
    const dt = new Dunetrace({ emitter, flushIntervalMs: 5, implicitRuns: false, flushOnExit: false });
    try {
      await dt.run("plain-agent", {}, async () => {});
      expect(await waitFor(() => calls >= 1)).toBe(true);
      await sleep(20);
    } finally {
      await dt.shutdown().catch(() => {});
    }
  });

  it("DurableRetryEmitter reads its false as retryable, never rejected", async () => {
    const emitter = new DurableRetryEmitter(new AlwaysFails(), { queuePath });
    expect(await emitter.ship([event("r1")])).toBe(true); // queued, not dropped
    (emitter as any)._nextRetryAt = 0;
    expect(await emitter.ship([event("r2")])).toBe(true);
    // r1 was retried, failed again, and stayed at the head: never deleted.
    expect(queuedRunIds(queuePath)).toEqual([["r1"], ["r2"]]);
  });

  it("DurableRetryEmitter reads its true as delivered", async () => {
    const inner = new AlwaysSucceeds();
    const emitter = new DurableRetryEmitter(inner, { queuePath });
    expect(await emitter.ship([event("r1")])).toBe(true);
    expect(inner.received.map((e) => e.run_id)).toEqual(["r1"]);
    expect(rowCount(queuePath)).toBe(0);
  });
});

// ── End to end: an outage, a restart, exactly-once delivery ──────────────────

describe("DurableRetryEmitter — outage across a client restart", () => {
  it("every event_id arrives exactly once", async () => {
    const received: string[] = [];
    const sent = new Set<string>();
    const recordSent = { handle: (e: AgentEvent) => { sent.add(e.event_id!); } };

    // Nothing listens on this port until the restart below: the outage.
    const port = await freePort();
    const endpoint = `http://127.0.0.1:${port}`;
    const client = () => new Dunetrace({
      endpoint,
      emitter: new DurableRetryEmitter(new HttpBatchEmitter(endpoint, "", 1000), {
        queuePath,
        retryIntervalMs: 40,
        retryJitterMs: 0,
      }),
      exporter: recordSent,
      flushIntervalMs: 10,
      implicitRuns: false,
      flushOnExit: false,
    });

    const logs = muteLogs(); // every failed attempt says the backend is unreachable
    let server: http.Server | null = null;
    let b: Dunetrace | null = null;
    try {
      const a = client();
      for (let i = 0; i < 5; i++) {
        await a.run("outage-agent", {}, async (run) => {
          run.toolCalled("search", { q: `query ${i}` });
          run.toolResponded("search", true, 10);
        });
      }
      await a.shutdown();

      // The restart: a new client on the same queue, still in the outage.
      b = client();
      await b.run("outage-agent", {}, async (run) => { run.toolCalled("search", { q: "after restart" }); });
      await b.flush();
      // Drain ticks ship without being awaited, so poll until all of it is on disk.
      const queuedIds = () => queuedBatches(queuePath).flat().map((e) => e.event_id!);
      expect(await waitFor(() => queuedIds().length === sent.size)).toBe(true);
      expect(new Set(queuedIds())).toEqual(sent);

      // The server comes back. Nothing new is sent: the idle tick drains it.
      server = ingestServer((events) => received.push(...events.map((e) => e.event_id!)));
      await listen(server, port);
      expect(await waitFor(() => rowCount(queuePath) === 0, 10_000)).toBe(true);
      await sleep(200); // a few more ticks, to catch a late duplicate

      expect(new Set(received)).toEqual(sent);
      for (const [id, n] of countBy(received)) expect(n, id).toBe(1);
    } finally {
      logs.restore();
      await b?.shutdown();
      if (server) await closeServer(server);
    }
  }, 30_000);
});
