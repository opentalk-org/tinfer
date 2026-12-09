import { create } from "zustand";

import type { Capabilities, Catalog, Endpoints, Probe } from "../../shared/protocol";
import { bridge } from "./bridge";
import { load, save } from "./persist";

export const DEFAULT_ENDPOINTS: Endpoints = { host: "127.0.0.1", grpcPort: 50051, httpPort: 8000, adminPort: 8001, tls: false };

type Status = "idle" | "connecting" | "connected" | "failed";

interface ConnectionState {
  endpoints: Endpoints;
  status: Status;
  probe: Probe | null;
  catalog: Catalog;
  /** Capabilities per model id, fetched for its first voice. */
  capabilities: Record<string, Capabilities>;
  recent: Endpoints[];
  model: string;
  voice: string;
  connect: (endpoints: Endpoints) => Promise<boolean>;
  refresh: () => Promise<void>;
  disconnect: () => void;
  setModel: (model: string) => void;
  setVoice: (voice: string) => void;
}

/** Protocol identifiers carry the provider prefix; the catalog lists bare ids. */
export const PROVIDER = "tinfer/";
/** The extension namespace whose object is a stream's model settings. */
export const MODEL_SETTINGS = "tinfer.model.v1";

function sameServer(a: Endpoints, b: Endpoints): boolean {
  return a.host === b.host && a.grpcPort === b.grpcPort && a.httpPort === b.httpPort;
}

async function describe(endpoints: Endpoints, catalog: Catalog): Promise<Record<string, Capabilities>> {
  const entries = await Promise.all(
    catalog.models.map(async (model) => {
      const voice = catalog.voices.find((candidate) => candidate.model === model.id);
      if (!voice) return null;
      try {
        return [model.id, await bridge.capabilities(endpoints, { model: PROVIDER + model.id, defaultVoice: PROVIDER + voice.id })] as const;
      } catch {
        return null;
      }
    }),
  );
  return Object.fromEntries(entries.filter((entry) => entry !== null));
}

export const useConnection = create<ConnectionState>((set, get) => ({
  endpoints: load("endpoints", DEFAULT_ENDPOINTS),
  status: "idle",
  probe: null,
  catalog: { models: [], voices: [] },
  capabilities: {},
  recent: load<Endpoints[]>("recent", []),
  model: load("model", ""),
  voice: load("voice", ""),

  connect: async (endpoints) => {
    set({ status: "connecting", endpoints, probe: null });
    const probe = await bridge.probe(endpoints);
    if (!probe.grpc.ok && !probe.http.ok) {
      set({ status: "failed", probe });
      return false;
    }
    const catalog = probe.http.ok ? await bridge.catalog(endpoints) : { models: [], voices: [] };
    const capabilities = probe.grpc.ok ? await describe(endpoints, catalog) : {};
    const recent = [endpoints, ...get().recent.filter((known) => !sameServer(known, endpoints))].slice(0, 5);
    save("endpoints", endpoints);
    save("recent", recent);
    set({ status: "connected", probe, catalog, capabilities, recent });
    const model = catalog.models.some((candidate) => candidate.id === get().model) ? get().model : (catalog.models[0]?.id ?? "");
    get().setModel(model);
    return true;
  },

  refresh: async () => {
    const { endpoints, status } = get();
    if (status !== "connected") return;
    const probe = await bridge.probe(endpoints);
    const catalog = probe.http.ok ? await bridge.catalog(endpoints) : get().catalog;
    const capabilities = probe.grpc.ok ? await describe(endpoints, catalog) : get().capabilities;
    set({ probe, catalog, capabilities });
    if (!catalog.models.some((candidate) => candidate.id === get().model)) get().setModel(catalog.models[0]?.id ?? "");
  },

  disconnect: () => set({ status: "idle", probe: null }),

  setModel: (model) => {
    const voices = get().catalog.voices.filter((voice) => voice.model === model);
    const voice = voices.some((candidate) => candidate.id === get().voice) ? get().voice : (voices[0]?.id ?? "");
    save("model", model);
    save("voice", voice);
    set({ model, voice });
  },

  setVoice: (voice) => {
    save("voice", voice);
    set({ voice });
  },
}));

/** The selected model's catalog entry and voices. */
export function useTarget() {
  const model = useConnection((state) => state.model);
  const voice = useConnection((state) => state.voice);
  const catalog = useConnection((state) => state.catalog);
  const capabilities = useConnection((state) => state.capabilities[model] ?? null);
  const summary = catalog.models.find((candidate) => candidate.id === model);
  const voices = catalog.voices.filter((candidate) => candidate.model === model).map((candidate) => candidate.id);
  return { model, voice, capabilities, voices, languages: summary?.languages ?? [], defaultLanguage: summary?.defaultLanguage ?? "" };
}
