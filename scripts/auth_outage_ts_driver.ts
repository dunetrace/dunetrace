/**
 * One TypeScript SDK delivery attempt, for scripts/verify_auth_outage.py.
 *
 * Each call is its own process on a persistent queue file, so a batch queued by
 * one call and delivered by the next has survived a restart. Prints one JSON
 * line: the HTTP emitter's outcomes and the event ids still queued.
 *
 *   DT_ENDPOINT=... DT_API_KEY=... DT_QUEUE=... tsx auth_outage_ts_driver.ts ship ID...
 *   DT_ENDPOINT=... DT_API_KEY=... DT_QUEUE=... tsx auth_outage_ts_driver.ts drain
 */

import { DurableRetryEmitter, HttpBatchEmitter, type ShipOutcome } from "../packages/sdk-ts/src/emitters";
import type { AgentEvent } from "../packages/sdk-ts/src/models";

async function main(): Promise<void> {
  const [action, ...ids] = process.argv.slice(2);
  const http = new HttpBatchEmitter(process.env.DT_ENDPOINT!, process.env.DT_API_KEY!);
  const outcomes: ShipOutcome[] = [];
  const recording = {
    ship: (batch: AgentEvent[]) => http.ship(batch),
    shipWithOutcome: async (batch: AgentEvent[]) => {
      const outcome = await http.shipWithOutcome(batch);
      outcomes.push(outcome);
      return outcome;
    },
  };
  const durable = new DurableRetryEmitter(recording, { queuePath: process.env.DT_QUEUE! });
  if (action === "ship") {
    await durable.ship(
      ids.map((id, step) => ({
        event_id: id,
        event_type: "run.started",
        run_id: `ts-${ids[0]}`,
        agent_id: "outage-agent-ts",
        agent_version: "v1",
        step_index: step,
        timestamp: Date.now() / 1000,
        payload: {},
      })),
    );
  } else {
    await durable.retryPending();
  }
  console.log(JSON.stringify({ outcomes }));
}

void main();
