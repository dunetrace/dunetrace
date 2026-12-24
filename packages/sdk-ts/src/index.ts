export { Dunetrace, MissingEndpointError } from "./client.js";
export { getCurrentRun, resolveRun, openEntryRun, type EntryRunHandle } from "./context.js";
export { parseDsn, dsnHost, type ParsedDsn } from "./dsn.js";
export {
  autoInstrument,
  instrumentHttp,
  registerOwnEndpoint,
  wrapOpenAIClient,
  wrapAnthropicClient,
  type AutoInstrumentOptions,
} from "./auto.js";
export { DunetraceRun } from "./run.js";
export { agentVersion } from "./hash.js";
export {
  ApprovalDenied,
  Policy,
  PolicyConfigError,
  PolicyViolation,
  type PolicyAction,
  type PolicyActionType,
  type PolicyCondition,
  type PolicyMode,
  type PolicyOptions,
  type PolicyTrigger,
} from "./policies.js";
// The OTel bootstrap (init/shutdown/isEnabled/forceFlush) is the "dunetrace/otel"
// subpath, not re-exported here: its declarations reference @opentelemetry/*
// types, which a core-only consumer does not have installed.
export { traceIdHex, rootSpanIdHex, runSampled } from "./otel-ids.js";
export {
  HttpBatchEmitter,
  NoopBatchEmitter,
  DurableRetryEmitter,
  DEFAULT_QUEUE_PATH,
  type BatchEmitter,
  type ShipOutcome,
} from "./emitters.js";
export {
  instrumentGenerateTextOptions,
  instrumentStreamTextOptions,
  wrapGenerateText,
  wrapStreamText,
  traceGenerateText,
  traceStreamText,
  modelId,
  toolNames,
  type GenerateTextOptions,
  type StreamTextOptions,
} from "./integrations/vercel-ai.js";
export type {
  AgentEvent,
  EventType,
  RunOptions,
  LlmRespondedOptions,
  ClientOptions,
  EventSink,
  MemorySource,
  VadType,
  TurnTakingAction,
  TranscriptionOptions,
  TtsOptions,
  RecordingOptions,
} from "./models.js";
export { MEMORY_SOURCES, VAD_TYPES, TURN_TAKING_ACTIONS } from "./models.js";
