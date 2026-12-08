import { create } from "zustand";

import type { GrpcMethod, HttpEndpoint } from "../../shared/protocol";
import { load, save } from "./persist";

export type Transport = "grpc" | "http" | "ws";

export interface Speaker {
  alias: string;
  voice: string;
}

export interface GrpcSettings {
  method: GrpcMethod;
  speakers: Speaker[];
  annotations: string[];
  allowApproximation: boolean;
  allowEmulation: boolean;
  manualFlush: boolean;
  requiredFeatures: string[];
  seed: number | undefined;
  container: string;
  codec: string;
  sampleRateHz: number | undefined;
  channels: number | undefined;
  sampleFormat: string;
  bitRateBps: number | undefined;
  framing: string;
  previousSsml: string;
  nextSsml: string;
  extensions: string;
  lexicons: { key: string; xml: string }[];
  /** How an incremental call feeds the document: characters per input event and the gap between them. */
  chunkChars: number;
  chunkDelayMs: number;
  flushAfterSentences: boolean;
}

/** Fields the HTTP and WebSocket endpoints share. */
export interface WebSettings {
  httpEndpoint: HttpEndpoint;
  httpFormat: string;
  wsFormat: string;
  languageCode: string;
  speed: number | undefined;
  stability: number | undefined;
  similarityBoost: number | undefined;
  style: number | undefined;
  alpha: number | undefined;
  beta: number | undefined;
  speakerBoost: boolean | undefined;
  chunkSchedule: string;
  seed: number | undefined;
  normalization: string;
  latency: number | undefined;
  previousText: string;
  nextText: string;
  syncAlignment: boolean;
  autoMode: boolean;
  inactivityTimeout: number | undefined;
  /** How the WebSocket client feeds text: words per message and the gap between messages. */
  pieceWords: number;
  pieceDelayMs: number;
  triggerGeneration: boolean;
  flushEach: boolean;
}

const GRPC: GrpcSettings = {
  method: "stream",
  speakers: [],
  annotations: ["word", "mark", "break"],
  allowApproximation: false,
  allowEmulation: false,
  manualFlush: false,
  requiredFeatures: [],
  seed: undefined,
  container: "raw",
  codec: "pcm",
  sampleRateHz: undefined,
  channels: undefined,
  sampleFormat: "",
  bitRateBps: undefined,
  framing: "",
  previousSsml: "",
  nextSsml: "",
  extensions: "",
  lexicons: [],
  chunkChars: 24,
  chunkDelayMs: 60,
  flushAfterSentences: false,
};

const WEB: WebSettings = {
  httpEndpoint: "stream-timestamps",
  httpFormat: "pcm_24000",
  wsFormat: "pcm_24000",
  languageCode: "",
  speed: undefined,
  stability: undefined,
  similarityBoost: undefined,
  style: undefined,
  alpha: undefined,
  beta: undefined,
  speakerBoost: undefined,
  chunkSchedule: "",
  seed: undefined,
  normalization: "",
  latency: undefined,
  previousText: "",
  nextText: "",
  syncAlignment: true,
  autoMode: false,
  inactivityTimeout: undefined,
  pieceWords: 3,
  pieceDelayMs: 80,
  triggerGeneration: false,
  flushEach: false,
};

interface RequestState {
  transport: Transport;
  grpc: GrpcSettings;
  web: WebSettings;
  /** The request field a server error named, so the inspector can point at it. */
  fieldError: { field: string; message: string } | null;
  setTransport: (transport: Transport) => void;
  setGrpc: (patch: Partial<GrpcSettings>) => void;
  setWeb: (patch: Partial<WebSettings>) => void;
  resetGrpc: () => void;
  resetWeb: () => void;
  setFieldError: (error: { field: string; message: string } | null) => void;
}

export const useRequest = create<RequestState>((set, get) => ({
  transport: load<Transport>("transport", "grpc"),
  grpc: load("grpc", GRPC),
  web: load("web", WEB),
  fieldError: null,
  setTransport: (transport) => {
    save("transport", transport);
    set({ transport, fieldError: null });
  },
  setGrpc: (patch) => {
    const grpc = { ...get().grpc, ...patch };
    save("grpc", grpc);
    set({ grpc, fieldError: null });
  },
  setWeb: (patch) => {
    const web = { ...get().web, ...patch };
    save("web", web);
    set({ web, fieldError: null });
  },
  resetGrpc: () => get().setGrpc(GRPC),
  resetWeb: () => get().setWeb(WEB),
  setFieldError: (fieldError) => set({ fieldError }),
}));

/** How many settings differ from their defaults, for the "modified" hint. */
export function changedCount<T extends object>(current: T, kind: "grpc" | "web"): number {
  const defaults = (kind === "grpc" ? GRPC : WEB) as unknown as Record<string, unknown>;
  return Object.entries(current).filter(([key, value]) => JSON.stringify(value) !== JSON.stringify(defaults[key])).length;
}
