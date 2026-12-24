/**
 * Delivery across an ingest auth-store outage, over a real local HTTP server
 * and a real better-sqlite3 queue. Port of
 * packages/sdk-py/tests/test_auth_outage_delivery.py.
 *
 * Ingest answers 503 + Retry-After when it could not check the API key, and 401
 * only when it checked and found no match. The first must keep the batch, with
 * its event ids, until the server recovers; the second must not.
 */

import * as fs from "node:fs";
import * as http from "node:http";
import type { AddressInfo } from "node:net";
import * as os from "node:os";
import * as path from "node:path";
import { randomUUID } from "node:crypto";
import Database from "better-sqlite3";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { DurableRetryEmitter, HttpBatchEmitter } from "../src/emitters.js";
import type { AgentEvent } from "../src/models.js";

function batch(runId: string): AgentEvent[] {
  return [0, 1].map((step) => ({
    event_id: randomUUID(),
    event_type: "run.started",
    run_id: runId,
    agent_id: "agent-1",
    agent_version: "v1",
    step_index: step,
    timestamp: Date.now() / 1000,
    payload: {},
  }));
}

describe("delivery across an ingest auth outage", () => {
  let dir: string;
  let queuePath: string;
  let server: http.Server;
  let url: string;
  let status: number;
  let requests: { status: number; ids: string[] }[];

  beforeEach(async () => {
    dir = fs.mkdtempSync(path.join(os.tmpdir(), "dt-auth-outage-"));
    queuePath = path.join(dir, "queue.db");
    status = 202;
    requests = [];
    server = http.createServer((req, res) => {
      const chunks: Buffer[] = [];
      req.on("data", (c: Buffer) => chunks.push(c));
      req.on("end", () => {
        const body = JSON.parse(Buffer.concat(chunks).toString()) as { events: AgentEvent[] };
        requests.push({ status, ids: body.events.map((e) => e.event_id!) });
        res.writeHead(status, status === 503 ? { "Retry-After": "5" } : {});
        res.end("{}");
      });
    });
    await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
    url = `http://127.0.0.1:${(server.address() as AddressInfo).port}`;
  });

  afterEach(async () => {
    vi.restoreAllMocks();
    server.closeAllConnections();
    await new Promise((resolve) => server.close(resolve));
    fs.rmSync(dir, { recursive: true, force: true });
  });

  const durable = () =>
    new DurableRetryEmitter(new HttpBatchEmitter(url, "dt_synthetic"), { queuePath });

  function queued(): number {
    const db = new Database(queuePath, { readonly: true });
    try {
      return (db.prepare("SELECT COUNT(*) AS n FROM queue").get() as { n: number }).n;
    } finally {
      db.close();
    }
  }

  it("a batch survives a 503 and a restart with the same event ids", async () => {
    const events = batch("during-outage");
    const ids = events.map((e) => e.event_id!);

    status = 503;
    await durable().ship(events);
    expect(queued()).toBe(1);

    status = 202;
    // A new emitter on the same file stands in for a restarted process.
    expect(await durable().retryPending()).toBe(1);
    expect(requests).toEqual([{ status: 503, ids }, { status: 202, ids }]);
    expect(queued()).toBe(0);
  });

  it("a 401 is dropped and never sent again", async () => {
    vi.spyOn(console, "warn").mockImplementation(() => {});
    status = 401;
    expect(await durable().shipWithOutcome(batch("bad-key"))).toBe("rejected");
    expect(queued()).toBe(0);

    status = 202;
    expect(await durable().retryPending()).toBe(0);
    expect(requests).toHaveLength(1);
  });
});
