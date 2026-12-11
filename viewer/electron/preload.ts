import { contextBridge, ipcRenderer } from "electron";

import type { Bridge, CallEvent, RunMessage } from "../shared/protocol";

const bridge: Bridge = {
  platform: process.platform,
  probe: (endpoints) => ipcRenderer.invoke("probe", endpoints),
  catalog: (endpoints) => ipcRenderer.invoke("catalog", endpoints),
  capabilities: (endpoints, config) => ipcRenderer.invoke("capabilities", endpoints, config),
  instances: (endpoints) => ipcRenderer.invoke("instances", endpoints),
  loadModel: (endpoints, config) => ipcRenderer.invoke("loadModel", endpoints, config),
  reloadModel: (endpoints, config, drainMs) => ipcRenderer.invoke("reloadModel", endpoints, config, drainMs),
  unloadModel: (endpoints, id, drainMs) => ipcRenderer.invoke("unloadModel", endpoints, id, drainMs),
  addVoice: (endpoints, model, voice, text, audio) => ipcRenderer.invoke("addVoice", endpoints, model, voice, text, audio),
  removeVoice: (endpoints, model, voice) => ipcRenderer.invoke("removeVoice", endpoints, model, voice),
  addVariant: (endpoints, model, variant, weights) => ipcRenderer.invoke("addVariant", endpoints, model, variant, weights),
  removeVariant: (endpoints, model, variant) => ipcRenderer.invoke("removeVariant", endpoints, model, variant),
  startRun: (spec) => ipcRenderer.invoke("startRun", spec),
  cancelRun: (runId) => ipcRenderer.invoke("cancelRun", runId),
  onRunEvent: (listener) => {
    const handler = (_event: unknown, message: RunMessage) => listener(message);
    ipcRenderer.on("run:event", handler);
    return () => ipcRenderer.removeListener("run:event", handler);
  },
  startCalls: (plan) => ipcRenderer.invoke("startCalls", plan),
  stopCalls: () => ipcRenderer.invoke("stopCalls"),
  onCallEvent: (listener) => {
    const handler = (_event: unknown, message: CallEvent) => listener(message);
    ipcRenderer.on("calls:event", handler);
    return () => ipcRenderer.removeListener("calls:event", handler);
  },
  saveFile: (name, bytes) => ipcRenderer.invoke("saveFile", name, bytes),
};

contextBridge.exposeInMainWorld("tinfer", bridge);
