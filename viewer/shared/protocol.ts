/** Types shared by the Electron main process and the renderer. */

import type { StreamFormat } from "./format";

export type Json = null | boolean | number | string | Json[] | { [key: string]: Json };
export type JsonObject = { [key: string]: Json };

export interface Endpoints {
  host: string;
  grpcPort: number;
  httpPort: number;
  adminPort: number;
  tls: boolean;
}

export interface ProbeResult {
  ok: boolean;
  ms: number;
  detail: string;
}

export interface Probe {
  grpc: ProbeResult;
  http: ProbeResult;
  admin: ProbeResult;
}

export interface ModelSummary {
  id: string;
  languages: string[];
  defaultLanguage: string;
}

export interface VoiceSummary {
  id: string;
  model: string;
}

export interface Catalog {
  models: ModelSummary[];
  voices: VoiceSummary[];
}

export interface Feature {
  id: string;
  implementation: string;
  detail: string;
}

export interface Capabilities {
  revision: string;
  features: Feature[];
  constraints: JsonObject;
}

/** One entry of the server's `models` configuration. */
export interface ModelConfig {
  id: string;
  model: string;
  path: string;
  device: string;
  max_batch: number;
  max_streams: number;
  settings: JsonObject;
  /** The command that makes a voice file from a recording; empty when voices cannot be added. */
  voice_tool: string[];
}

export interface Instance {
  instance: number;
  state: "ready" | "draining";
  streams: number;
  config: ModelConfig;
}

export interface AudioFormatSpec {
  codec?: string;
  container?: string;
  sampleRateHz?: number;
  channels?: number;
  sampleFormat?: string;
  bitRateBps?: number;
  framing?: string;
}

export interface ContextSpec {
  ssml?: string;
  generationIds?: string[];
}

/** speech.v1 Config, in the field names the proto loader uses. */
export interface GrpcConfig {
  model: string;
  defaultVoice?: string;
  previous?: ContextSpec;
  next?: ContextSpec;
  output?: AudioFormatSpec;
  annotations?: string[];
  seed?: number;
  manualFlush?: boolean;
  allowEmulation?: boolean;
  allowApproximation?: boolean;
  requiredFeatures?: string[];
  extensions?: JsonObject;
}

export type GrpcMethod = "unary" | "stream" | "incremental";

/** One input event of an incremental call, sent `delayMs` after the previous one. */
export interface IncrementalStep {
  kind: "chunk" | "flush";
  text: string;
  delayMs: number;
}

export interface GrpcRunSpec {
  transport: "grpc";
  endpoints: Endpoints;
  method: GrpcMethod;
  config: GrpcConfig;
  ssml: string;
  steps: IncrementalStep[];
}

export type HttpEndpoint = "full" | "stream" | "timestamps" | "stream-timestamps";

export interface HttpRunSpec {
  transport: "http";
  endpoints: Endpoints;
  endpoint: HttpEndpoint;
  voice: string;
  query: Record<string, string>;
  body: JsonObject;
}

export interface SocketMessage {
  payload: JsonObject;
  delayMs: number;
}

export interface SocketRunSpec {
  transport: "ws";
  endpoints: Endpoints;
  voice: string;
  query: Record<string, string>;
  messages: SocketMessage[];
}

export type RunSpec = GrpcRunSpec | HttpRunSpec | SocketRunSpec;

export interface SourceRange {
  /** Byte offsets into the UTF-8 SSML document; `end` is exclusive. */
  start: number;
  end: number;
  xmlId?: string;
}

/** One timed item as the server sends it: what it is comes with its group. */
export interface TimedItem {
  value: string;
  startUs?: number;
  endUs?: number;
  sources: SourceRange[];
}

export interface Annotation extends TimedItem {
  kind: string;
  provenance: string;
  timeOrigin: string;
}

/** Everything a run reports. `t` is milliseconds since the request was sent. */
export type RunEvent =
  | { type: "open"; t: number; detail: string }
  | { type: "sent"; t: number; label: string; bytes: number; message: Json }
  | { type: "response"; t: number; status: string }
  | { type: "ready"; t: number; config: JsonObject; applied: Feature[]; generationId: string }
  | { type: "audio"; t: number; bytes: Uint8Array }
  | { type: "annotations"; t: number; kind: string; provenance: string; timeOrigin: string; items: TimedItem[] }
  | { type: "alignment"; t: number; chars: string[]; startMs: number[]; endMs: number[] }
  | { type: "applied"; t: number; feature: Feature }
  | { type: "flushed"; t: number; sequence: number }
  | { type: "end"; t: number; cancelled: boolean; durationUs?: number; evidence: string; usage: Json; metadata: Json }
  | { type: "error"; t: number; code: string; message: string }
  | { type: "closed"; t: number };

export interface RunMessage {
  runId: number;
  event: RunEvent;
}

/** A request a simulated call may send at one step of its script. */
export interface CallPrompt {
  chars: number;
  spec: RunSpec;
}

/** Simulated phone calls: each sends the script's requests in order, one at a time. After a
 * request the agent's audio plays and then the caller talks, so the next request starts a
 * while after the audio's length; a call that ends its script starts over as a new call. */
export interface CallPlan {
  calls: number;
  seconds: number;
  /** The share of the time between two requests that is the caller's, after the agent's audio. */
  callerShare: number;
  /** How much the caller's time varies from one request to the next: the sigma of a log-normal
   * factor whose mean is one. Zero makes every caller take exactly their share. */
  callerSpread: number;
  /** Calls start at random moments within this long, so they do not arrive as one burst. */
  staggerMs: number;
  /** The format of the audio, to tell its length; null when the stream's Ready event says. */
  format: StreamFormat | null;
  /** Each step's prompts; a step with several sends one of them, picked at random. */
  script: CallPrompt[][];
  /** Where the server's log is read over HTTP, for its own measurements; empty reads none. */
  serverLog: string;
}

export interface CallSample {
  call: number;
  step: number;
  /** Milliseconds from the start of the simulation to the request. */
  at: number;
  chars: number;
  firstMs: number | null;
  totalMs: number;
  audioMs: number;
  /** How long a listener who plays the audio as it arrives would have waited for more. */
  stallMs: number;
  error: string | null;
}

/** `begin` when a call sends a request, `sample` when that request is over, `server` when the
 * server's log tells of a stream that ended: its sample is of no call or step. */
export type CallEvent =
  | { type: "begin"; call: number; step: number }
  | { type: "sample"; sample: CallSample }
  | { type: "server"; sample: CallSample }
  | { type: "done" };

export interface AdminResult<T> {
  ok: boolean;
  status: number;
  value?: T;
  error?: string;
}

/** The API the preload script exposes to the renderer as `window.tinfer`. */
export interface Bridge {
  platform: string;
  probe(endpoints: Endpoints): Promise<Probe>;
  catalog(endpoints: Endpoints): Promise<Catalog>;
  capabilities(endpoints: Endpoints, config: GrpcConfig): Promise<Capabilities>;
  instances(endpoints: Endpoints): Promise<AdminResult<Instance[]>>;
  loadModel(endpoints: Endpoints, config: ModelConfig): Promise<AdminResult<Instance[]>>;
  reloadModel(endpoints: Endpoints, config: ModelConfig, drainMs: number): Promise<AdminResult<Instance[]>>;
  unloadModel(endpoints: Endpoints, id: string, drainMs: number): Promise<AdminResult<null>>;
  addVoice(endpoints: Endpoints, model: string, voice: string, text: string, audio: Uint8Array): Promise<AdminResult<null>>;
  removeVoice(endpoints: Endpoints, model: string, voice: string): Promise<AdminResult<null>>;
  addVariant(endpoints: Endpoints, model: string, variant: string, weights: Uint8Array): Promise<AdminResult<null>>;
  removeVariant(endpoints: Endpoints, model: string, variant: string): Promise<AdminResult<null>>;
  startRun(spec: RunSpec): Promise<number>;
  cancelRun(runId: number): Promise<void>;
  onRunEvent(listener: (message: RunMessage) => void): () => void;
  startCalls(plan: CallPlan): Promise<void>;
  stopCalls(): Promise<void>;
  onCallEvent(listener: (event: CallEvent) => void): () => void;
  saveFile(name: string, bytes: Uint8Array): Promise<boolean>;
}
