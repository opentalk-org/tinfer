import type { GrpcConfig, IncrementalStep, JsonObject, RunSpec, SocketMessage } from "../../shared/protocol";
import { parseWebFormat, type StreamFormat } from "../audio/format";
import { scan } from "../speech/scan";
import { PROVIDER, useConnection } from "./connection";
import { useRequest, type GrpcSettings, type WebSettings } from "./request";

/** A problem in the settings that stops a request from being built. */
export class SettingsError extends Error {
  constructor(
    readonly field: string,
    message: string,
  ) {
    super(message);
  }
}

function defined(object: Record<string, unknown>): JsonObject {
  return Object.fromEntries(Object.entries(object).filter(([, value]) => value !== undefined && value !== "")) as JsonObject;
}

export function grpcConfig(model: string, voice: string, grpc: GrpcSettings): GrpcConfig {
  const config: GrpcConfig = { model: PROVIDER + model, defaultVoice: PROVIDER + voice };
  if (grpc.speakers.length > 0) {
    config.speakers = Object.fromEntries(grpc.speakers.map((speaker) => [speaker.alias, { id: PROVIDER + speaker.voice }]));
  }
  if (grpc.annotations.length > 0) config.annotations = grpc.annotations;
  config.output = defined({
    codec: grpc.codec,
    container: grpc.container,
    sampleRateHz: grpc.sampleRateHz,
    channels: grpc.channels,
    sampleFormat: grpc.sampleFormat,
    bitRateBps: grpc.bitRateBps,
    framing: grpc.framing,
  });
  if (grpc.seed !== undefined) config.seed = grpc.seed;
  if (grpc.manualFlush) config.manualFlush = true;
  if (grpc.allowEmulation) config.allowEmulation = true;
  if (grpc.allowApproximation) config.allowApproximation = true;
  if (grpc.requiredFeatures.length > 0) config.requiredFeatures = grpc.requiredFeatures;
  if (grpc.previousSsml.trim()) config.previous = { ssml: grpc.previousSsml };
  if (grpc.nextSsml.trim()) config.next = { ssml: grpc.nextSsml };
  if (grpc.lexicons.length > 0) config.lexicons = Object.fromEntries(grpc.lexicons.map((lexicon) => [lexicon.key, lexicon.xml]));
  if (grpc.extensions.trim()) {
    try {
      config.extensions = JSON.parse(grpc.extensions) as JsonObject;
    } catch {
      throw new SettingsError("extensions", "Extensions must be a JSON object.");
    }
  }
  return config;
}

const ATOMIC = new Set(["say-as", "sub", "phoneme", "tts:native"]);

/** Positions where a flush is legal: after a sentence, outside tags and outside elements that render whole. */
function flushPoints(ssml: string): number[] {
  const { tags } = scan(ssml);
  const points: number[] = [];
  const open: boolean[] = [];
  let from = tags[0]?.to ?? ssml.length;
  for (const tag of tags.slice(1)) {
    if (!open.some(Boolean)) {
      for (const match of ssml.slice(from, tag.from).matchAll(/[.!?…]+\s+/g)) points.push(from + match.index + match[0].length);
    }
    if (tag.kind === "open") open.push(ATOMIC.has(tag.name) || tag.attributes.some((attribute) => attribute.name === "duration"));
    if (tag.kind === "close") open.pop();
    from = tag.to;
  }
  return points;
}

function incrementalSteps(ssml: string, grpc: GrpcSettings): IncrementalStep[] {
  const cuts = grpc.flushAfterSentences ? flushPoints(ssml) : [];
  const steps: IncrementalStep[] = [];
  let from = 0;
  for (const cut of [...cuts, ssml.length]) {
    const characters = Array.from(ssml.slice(from, cut));
    for (let index = 0; index < characters.length; index += grpc.chunkChars) {
      steps.push({ kind: "chunk", text: characters.slice(index, index + grpc.chunkChars).join(""), delayMs: grpc.chunkDelayMs });
    }
    if (cut < ssml.length) steps.push({ kind: "flush", text: "", delayMs: 0 });
    from = cut;
  }
  return steps;
}

function voiceSettings(web: WebSettings): JsonObject {
  return defined({
    speed: web.speed,
    stability: web.stability,
    similarity_boost: web.similarityBoost,
    style: web.style,
    alpha: web.alpha,
    beta: web.beta,
    use_speaker_boost: web.speakerBoost,
  });
}

function schedule(web: WebSettings): number[] | undefined {
  if (!web.chunkSchedule.trim()) return undefined;
  const values = web.chunkSchedule.split(/[\s,]+/).filter(Boolean).map(Number);
  if (values.some((value) => !Number.isInteger(value))) throw new SettingsError("chunk_length_schedule", "The chunk schedule is a list of whole numbers.");
  return values;
}

function socketMessages(text: string, web: WebSettings): SocketMessage[] {
  const chunks = schedule(web);
  const first = defined({ text: " ", voice_settings: nonEmpty(voiceSettings(web)), generation_config: chunks && { chunk_length_schedule: chunks } });
  const words = text.trim().split(/\s+/);
  const messages: SocketMessage[] = [{ payload: first, delayMs: 0 }];
  for (let index = 0; index < words.length; index += web.pieceWords) {
    const payload = defined({
      text: `${words.slice(index, index + web.pieceWords).join(" ")} `,
      try_trigger_generation: web.triggerGeneration || undefined,
      flush: web.flushEach || undefined,
    });
    messages.push({ payload, delayMs: web.pieceDelayMs });
  }
  messages.push({ payload: { text: "" }, delayMs: web.pieceDelayMs });
  return messages;
}

function nonEmpty(object: JsonObject): JsonObject | undefined {
  return Object.keys(object).length > 0 ? object : undefined;
}

export interface Built {
  spec: RunSpec;
  /** Known up front for HTTP and WebSocket; a gRPC run learns it from the Ready event. */
  format: StreamFormat | null;
}

/** The request the current settings describe, for the given document. */
export function buildRun(text: string): Built {
  const { endpoints, model, voice } = useConnection.getState();
  const { transport, grpc, web } = useRequest.getState();
  if (transport === "grpc") {
    const steps = grpc.method === "incremental" ? incrementalSteps(text, grpc) : [];
    return { spec: { transport, endpoints, method: grpc.method, config: grpcConfig(model, voice, grpc), ssml: text, steps }, format: null };
  }
  const shared = { language_code: web.languageCode, seed: web.seed, apply_text_normalization: web.normalization };
  if (transport === "ws") {
    const query = defined({
      model_id: model,
      output_format: web.wsFormat,
      ...shared,
      sync_alignment: web.syncAlignment ? "true" : undefined,
      auto_mode: web.autoMode ? "true" : undefined,
      inactivity_timeout: web.inactivityTimeout,
    });
    const stringified = Object.fromEntries(Object.entries(query).map(([key, value]) => [key, String(value)]));
    return { spec: { transport, endpoints, voice, query: stringified, messages: socketMessages(text, web) }, format: parseWebFormat(web.wsFormat) };
  }
  const chunks = schedule(web);
  const body = defined({
    text,
    model_id: model,
    ...shared,
    voice_settings: nonEmpty(voiceSettings(web)),
    generation_config: chunks && { chunk_length_schedule: chunks },
    previous_text: web.previousText,
    next_text: web.nextText,
  });
  const query: Record<string, string> = { output_format: web.httpFormat };
  if (web.latency !== undefined) query.optimize_streaming_latency = String(web.latency);
  return { spec: { transport, endpoints, endpoint: web.httpEndpoint, voice, query, body }, format: parseWebFormat(web.httpFormat) };
}
