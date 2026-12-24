# Integrating a Vercel AI SDK Agent with Dunetrace

<!--dunetrace:instrument
framework: vercel-ai
language: typescript
install: npm install dunetrace ai
primary_symbol: dunetrace.wrapGenerateText
mechanism: option-injection
opens_own_run: true
requires_run_context: false
target_file: the module that calls generateText or streamText
target_example: `app/api/chat/route.ts`, `src/agent.ts`
target_hints: ["generateText(", "streamText(", "from 'ai'"]
emits: [run.started, run.completed, run.errored, llm.called, llm.responded, tool.called, tool.responded]
verify_cmd: curl http://localhost:8002/v1/agents/my-agent/runs
-->

> **Using plain OpenAI/Anthropic clients?** See [integrate-typescript-agent.md](./integrate-typescript-agent.md). **Using LangChain?** See [integrate-langchain-agent.md](./integrate-langchain-agent.md).

## Quick Start

```bash
npm install dunetrace ai
```

```typescript
import { Dunetrace, wrapGenerateText } from "dunetrace";
import { generateText } from "ai";
import { openai } from "@ai-sdk/openai";

const dt = new Dunetrace({ endpoint: "http://localhost:8001" });   // local stack, no API key needed
const instrumentedGenerateText = wrapGenerateText(generateText);   // patch once, at startup

await dt.run("my-agent", { model: "gpt-4o" }, async (run) => {
  const result = await instrumentedGenerateText({ model: openai("gpt-4o"), prompt: "Hi" });
  run.finalAnswer();
});

await dt.shutdown();
```

Start the backend once, locally, before running this: `docker compose up -d`. Requires Node 22+ and Vercel AI SDK v7+.

## Where this goes

`wrapGenerateText` / `wrapStreamText` are applied **once at startup**,
to the imported function. With no run open, each wrapped call opens its own
run and closes it when the call returns or the stream finishes; the agent id
is `new Dunetrace({ defaultAgentId })`, else `DUNETRACE_AGENT_ID`, else `ai`.
`DUNETRACE_IMPLICIT_RUNS=0` turns this off, and the wrappers then need a
`dt.run()` around them.
Put a `dt.run()` around the call site when one agent turn makes several calls
or you want to name the run there; the wrapped calls then join it.

Find it with:

```bash
grep -rn "generateText(\|streamText(" --include=*.ts --include=*.tsx src app
```

In a Next.js project that is almost always a route handler under `app/api/`.
Wrap the import at module scope and open the run inside the handler.

For `streamText` the run must stay open until the stream drains, because
`onStepEnd` fires as the stream is consumed. See [Next.js App
Router](#nextjs-app-router) for the shape that gets this right.

## What this does

`wrapGenerateText`/`wrapStreamText` hook into the AI SDK's step lifecycle (`onStepEnd`) — every LLM call and tool call is captured automatically, including multi-step tool loops, in the enclosing `dt.run()` or in the run the wrapper opens itself. Your own `onStepStart`/`onStepEnd`/`onEnd` callbacks are preserved and still run.

## Streaming

`wrapStreamText` works the same way — events fire as the stream is consumed:

```typescript
const instrumentedStreamText = wrapStreamText(streamText);
const result = instrumentedStreamText({ model: openai("gpt-4o"), prompt });
for await (const chunk of result.textStream) {
  process.stdout.write(chunk);
}
```

Runtime policies and approvals are Python-only today, so nothing is blocked or
gated here. See [Where policies are enforced](policies.md#where-policies-are-enforced).

## Policies and approvals

The wrappers check [policies](integrate-typescript-agent.md#policies-and-approvals)
too:

- **`require_approval`** holds the tool until a human decides. If they deny it,
  the tool does not run and the model sees a tool error.
- **`stop`** takes effect once the current step's tools have finished.
  `generateText` then rejects with `PolicyViolation`. A stream ends early and its
  run is recorded as errored.

Don't also wrap the same tool in `dt.tool()`: a gated call would ask twice.

## Verification

Run your agent, then open the dashboard at `http://localhost:3000` — the run should appear within ~15 seconds. To trigger a detector signal without a real LLM call:

```bash
SCENARIO=failures python packages/sdk-py/examples/decorator_agent.py
```


### If nothing arrives

Work down this list. The first two cover almost every case.

1. **Is the wrapped function the one being called?** The wrappers open their own run, so there is nothing else to wrap. Confirm `wrapGenerateText` / `wrapStreamText` ran at startup, a `new Dunetrace()` exists, and the call site uses the wrapped function rather than a direct `generateText` / `streamText` import.

2. **Did the process flush?** A normal exit flushes what is still buffered, but
   a process that is killed, exits through `process.exit()`, or is frozen (a
   serverless function after it returns) loses it. Call `await dt.shutdown()`
   before the process ends, or `await dt.flush()` before a handler returns. See
   [Troubleshooting](troubleshooting.md#14-did-the-process-flush-before-exit).

3. **Is the backend reachable?** Both should return `{"status":"ok",...}`:

   ```bash
   curl -s localhost:8001/ready   # ingest
   curl -s localhost:8002/ready   # customer API
   ```

4. **Did anything land?** If your agent id is listed here, instrumentation is
   working and the problem is downstream:

   ```bash
   curl -s localhost:8002/v1/agents
   curl -s "localhost:8002/v1/agents/<your-agent-id>/runs?limit=5"
   ```

5. **Watch the events.** `new Dunetrace({ emitAsJson: true })` also prints every
   event as a JSON line.

**Runs appear but no signals?** That is usually correct, not a fault. The
detector polls every 5 seconds, and a healthy run produces no signals. Only
`STEP_COUNT_INFLATION` waits for run history (20 clean runs); the other
detectors use static thresholds until a baseline exists. Check
`docker compose logs detector` if you expected one, and see
[Troubleshooting](troubleshooting.md#2-my-run-completed-but-i-see-no-signals).

---

## Advanced (optional)

### Manual option injection

If you'd rather not wrap the imports, merge Dunetrace's callbacks into your own options:

```typescript
import { instrumentGenerateTextOptions } from "dunetrace";
const result = await generateText(instrumentGenerateTextOptions({ model: openai("gpt-4o"), prompt }));
```

### Full run wrapper

`traceGenerateText`/`traceStreamText` open and close the run for you — useful for a single call with no other run-scoped logic:

```typescript
import { traceGenerateText } from "dunetrace";
const result = await traceGenerateText(dt, "my-agent", { userInput: prompt }, generateText, {
  model: openai("gpt-4o"), prompt,
});
```

`traceStreamText` drains the stream internally before closing the run — use it when you only need the final `result.text`/`result.usage`. For incremental streaming to a client, use `wrapStreamText` inside an explicit `dt.run()` instead.

### Next.js App Router

`onStepEnd` fires only while the stream is being consumed, so the run has to
stay open until the stream drains. Returning the stream out of the `dt.run()`
callback closes the run first, and the `llm.*` / `tool.*` events then land after
`run.completed`, where the detector has usually already claimed the run and will
not look at them again.

Keep the run open across the response by holding the `dt.run()` callback until
the stream's own `onFinish` fires. `onFinish` is preserved untouched by the
instrumentation, so it is safe to use for this:

```typescript
export async function POST(req: Request) {
  const { prompt } = await req.json();

  let resolveStream: (r: ReturnType<typeof streamText>) => void;
  const streamReady = new Promise<ReturnType<typeof streamText>>((r) => {
    resolveStream = r;
  });

  // Deliberately not awaited. The run stays open until onFinish fires, which
  // happens once the client has drained the stream, so the per-step llm.* and
  // tool.* events land inside the run boundary.
  void dt
    .run("chat-api", { model: "gpt-4o", userInput: prompt }, async (run) => {
      await new Promise<void>((done) => {
        const result = instrumentedStreamText({
          model: openai("gpt-4o"),
          prompt,
          onFinish: () => {
            run.finalAnswer();
            done();
          },
        });
        resolveStream(result);
      });
    })
    .catch((err) => console.error("dunetrace run failed", err));

  return (await streamReady).toTextStreamResponse();
}
```

If the client disconnects before draining, `onFinish` may never fire and that
run stays open until the process exits. Add an `AbortSignal` or a timeout that
calls `done()` if your traffic makes that likely.

If that shape does not suit your route, `traceStreamText` drains the stream
internally and is simpler, at the cost of no longer streaming incrementally to
the client:

```typescript
const result = await traceStreamText(dt, "chat-api", { userInput: prompt }, streamText, {
  model: openai("gpt-4o"), prompt,
});
return new Response(result.text);   // already drained
```

### Troubleshooting

- **No events in the dashboard** — confirm the call site uses the wrapped function, not a direct `generateText` / `streamText` import; call `await dt.shutdown()` before exit
- **No events from a streamed run** — `onStepEnd` only fires once the stream is consumed; make sure you read `result.textStream`
- **Type errors** — install a matching `ai` peer dependency (`npm install ai@^7`)
