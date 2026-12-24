/** Human approvals, over the Customer API (not the ingest endpoint). */

import { httpSuppression } from "./context.js";

export interface ApprovalRow {
  id?:         unknown;
  status?:     unknown;
  note?:       unknown;
  decided_by?: unknown;
}

export interface ApprovalApi {
  create(body: {
    run_id: string; agent_id: string; tool_name: string; tool_args: string | null; timeout_seconds: number;
  }): Promise<ApprovalRow>;
  get(id: number): Promise<ApprovalRow>;
  /** Record that the SDK stopped waiting. Null when a human decided first. */
  timeout(id: number): Promise<ApprovalRow | null>;
}

export function httpApprovalApi(apiUrl: string, apiKey: string): ApprovalApi {
  const call = async (path: string, body?: unknown): Promise<Response> => {
    if (!apiUrl || !apiKey) {
      throw new Error("approvals need an API key and the Customer API's URL (apiUrl or DUNETRACE_API_URL)");
    }
    // Suppressed so HTTP instrumentation does not record our request as the agent's.
    return httpSuppression.run(true, () => fetch(`${apiUrl}/v1/approvals${path}`, {
      method:  body === undefined ? "GET" : "POST",
      headers: { "Content-Type": "application/json", Authorization: `Bearer ${apiKey}` },
      body:    body === undefined ? undefined : JSON.stringify(body),
      signal:  AbortSignal.timeout(5_000),
    }));
  };
  const json = async (resp: Response): Promise<ApprovalRow> => {
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    return await resp.json() as ApprovalRow;
  };
  return {
    create:  async (body) => json(await call("", body)),
    get:     async (id) => json(await call(`/${id}`)),
    timeout: async (id) => {
      const resp = await call(`/${id}/timeout`, {});
      return resp.status === 409 ? null : json(resp);
    },
  };
}
