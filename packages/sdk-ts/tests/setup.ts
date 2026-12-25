/**
 * A run fetches its agent's policies in the background. Answer that here with an
 * empty bundle, so no test reaches a dev stack that happens to be running or logs
 * a failed fetch after it has finished. Tests of the fetch itself replace `fetch`.
 */
const realFetch = globalThis.fetch;

globalThis.fetch = (async (input: Parameters<typeof fetch>[0], init?: Parameters<typeof fetch>[1]) => {
  const url = typeof input === "string" ? input : input instanceof URL ? input.href : input.url;
  return new URL(url).pathname === "/v1/policies"
    ? new Response('{"policies": []}')
    : realFetch(input, init);
}) as typeof fetch;
