import { create } from "zustand";

import type { AdminResult, Instance, ModelConfig } from "../../../shared/protocol";
import { bridge } from "../../state/bridge";
import { useConnection } from "../../state/connection";
import { toast } from "../../ui/Toast";

interface AdminState {
  instances: Instance[];
  /** Why the admin port gave no list; null while it answers. */
  unreachable: string | null;
  /** The action in flight, e.g. "reload magda". */
  busy: string | null;
  poll: () => Promise<void>;
  load: (config: ModelConfig) => Promise<boolean>;
  reload: (config: ModelConfig, drainMs: number) => Promise<boolean>;
  unload: (id: string, drainMs: number) => Promise<boolean>;
  addVoice: (model: string, voice: string, text: string, audio: Uint8Array) => Promise<boolean>;
  removeVoice: (model: string, voice: string) => Promise<boolean>;
  addVariant: (model: string, variant: string, weights: Uint8Array) => Promise<boolean>;
  removeVariant: (model: string, variant: string) => Promise<boolean>;
}

/** Runs one lifecycle call, reports its outcome and refreshes everything that depends on the model list. */
async function act<T>(label: string, call: () => Promise<AdminResult<T>>): Promise<boolean> {
  useAdmin.setState({ busy: label });
  const result = await call();
  useAdmin.setState({ busy: null });
  toast(result.ok ? "good" : "bad", result.ok ? `${label} · done` : `${label} · ${result.error}`);
  await Promise.all([useAdmin.getState().poll(), useConnection.getState().refresh()]);
  return result.ok;
}

export const useAdmin = create<AdminState>((set) => ({
  instances: [],
  unreachable: null,
  busy: null,
  poll: async () => {
    const result = await bridge.instances(useConnection.getState().endpoints);
    if (result.ok) set({ instances: result.value!, unreachable: null });
    else set({ unreachable: result.error ?? `HTTP ${result.status}` });
  },
  load: (config) => act(`Load ${config.id}`, () => bridge.loadModel(useConnection.getState().endpoints, config)),
  reload: (config, drainMs) => act(`Reload ${config.id}`, () => bridge.reloadModel(useConnection.getState().endpoints, config, drainMs)),
  unload: (id, drainMs) => act(`Unload ${id}`, () => bridge.unloadModel(useConnection.getState().endpoints, id, drainMs)),
  addVoice: (model, voice, text, audio) => act(`Add voice ${voice}`, () => bridge.addVoice(useConnection.getState().endpoints, model, voice, text, audio)),
  removeVoice: (model, voice) => act(`Remove voice ${voice}`, () => bridge.removeVoice(useConnection.getState().endpoints, model, voice)),
  addVariant: (model, variant, weights) => act(`Add variant ${variant}`, () => bridge.addVariant(useConnection.getState().endpoints, model, variant, weights)),
  removeVariant: (model, variant) => act(`Remove variant ${variant}`, () => bridge.removeVariant(useConnection.getState().endpoints, model, variant)),
}));

export const BLANK: ModelConfig = { id: "", model: "styletts2", path: "", device: "cuda:0", max_batch: 16, max_streams: 256, settings: {}, voice_tool: [] };
