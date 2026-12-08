/** Types shared by the Electron main process and the renderer. */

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
}

export interface Instance {
  instance: number;
  state: "ready" | "draining";
  streams: number;
  config: ModelConfig;
}

export interface VoiceSpec {
  id?: string;
  prompt?: string;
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
  speakers?: Record<string, VoiceSpec>;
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
  lexicons?: Record<string, string>;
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

export interface Annotation {
  kind: string;
  value: string;
  startUs?: number;
  endUs?: number;
  sources: SourceRange[];
  provenance: string;
  timeOrigin: string;
}

/** Everything a run reports. `t` is milliseconds since the request was sent. */
export type RunEvent =
  | { type: "open"; t: number; detail: string }
  | { type: "sent"; t: number; label: string; bytes: number }
  | { type: "ready"; t: number; config: JsonObject; applied: Feature[]; generationId: string }
  | { type: "audio"; t: number; bytes: Uint8Array }
  | { type: "annotations"; t: number; items: Annotation[] }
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
  startRun(spec: RunSpec): Promise<number>;
  cancelRun(runId: number): Promise<void>;
  onRunEvent(listener: (message: RunMessage) => void): () => void;
  saveFile(name: string, bytes: Uint8Array): Promise<boolean>;
}
