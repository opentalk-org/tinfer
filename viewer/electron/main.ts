import { writeFile } from "node:fs/promises";
import path from "node:path";

import { app, BrowserWindow, dialog, ipcMain, shell } from "electron";

import type { CallPlan, RunSpec } from "../shared/protocol";
import { Calls } from "./calls";
import { capabilities, runGrpc } from "./grpc-run";
import { runHttp } from "./http-run";
import { catalog, instances, loadModel, probe, reloadModel, unloadModel, addVoice, removeVoice, addVariant, removeVariant } from "./rest";
import { Run } from "./runs";
import { runSocket } from "./ws-run";

const runs = new Map<number, Run>();
let nextRun = 1;

let calls: Calls | null = null;

function launch(run: Run, spec: RunSpec): void {
  if (spec.transport === "grpc") runGrpc(run, spec);
  else if (spec.transport === "http") runHttp(run, spec);
  else runSocket(run, spec);
}

function startRun(event: Electron.IpcMainInvokeEvent, spec: RunSpec): number {
  const target = event.sender;
  const run = new Run(nextRun++, 0, (message) => !target.isDestroyed() && target.send("run:event", message), (id) => runs.delete(id));
  runs.set(run.id, run);
  // The renderer learns the id from this call's reply, so events must not precede it.
  setImmediate(() => launch(run, spec));
  return run.id;
}

function startCalls(event: Electron.IpcMainInvokeEvent, plan: CallPlan): void {
  const target = event.sender;
  calls?.stop();
  calls = new Calls(plan, launch, (message) => !target.isDestroyed() && target.send("calls:event", message));
}

async function saveFile(name: string, bytes: Uint8Array): Promise<boolean> {
  const result = await dialog.showSaveDialog({ defaultPath: name });
  if (result.canceled || !result.filePath) return false;
  await writeFile(result.filePath, bytes);
  return true;
}

function register(): void {
  ipcMain.handle("probe", (_event, endpoints) => probe(endpoints));
  ipcMain.handle("catalog", (_event, endpoints) => catalog(endpoints));
  ipcMain.handle("capabilities", (_event, endpoints, config) => capabilities(endpoints, config));
  ipcMain.handle("instances", (_event, endpoints) => instances(endpoints));
  ipcMain.handle("loadModel", (_event, endpoints, config) => loadModel(endpoints, config));
  ipcMain.handle("reloadModel", (_event, endpoints, config, drainMs) => reloadModel(endpoints, config, drainMs));
  ipcMain.handle("unloadModel", (_event, endpoints, id, drainMs) => unloadModel(endpoints, id, drainMs));
  ipcMain.handle("addVoice", (_event, endpoints, model, voice, text, audio) => addVoice(endpoints, model, voice, text, audio));
  ipcMain.handle("removeVoice", (_event, endpoints, model, voice) => removeVoice(endpoints, model, voice));
  ipcMain.handle("addVariant", (_event, endpoints, model, variant, weights) => addVariant(endpoints, model, variant, weights));
  ipcMain.handle("removeVariant", (_event, endpoints, model, variant) => removeVariant(endpoints, model, variant));
  ipcMain.handle("startRun", startRun);
  ipcMain.handle("cancelRun", (_event, runId: number) => runs.get(runId)?.cancel());
  ipcMain.handle("startCalls", startCalls);
  ipcMain.handle("stopCalls", () => calls?.stop());
  ipcMain.handle("saveFile", (_event, name, bytes) => saveFile(name, bytes));
}

function createWindow(): void {
  const window = new BrowserWindow({
    width: 1560,
    height: 980,
    minWidth: 1180,
    minHeight: 720,
    backgroundColor: "#1b1a18",
    titleBarStyle: process.platform === "darwin" ? "hiddenInset" : "default",
    autoHideMenuBar: true,
    webPreferences: { preload: path.join(__dirname, "preload.cjs"), contextIsolation: true, sandbox: false },
  });
  window.webContents.setWindowOpenHandler(({ url }) => {
    void shell.openExternal(url);
    return { action: "deny" };
  });
  const devServer = process.env.TINFER_VIEWER_DEV_URL;
  if (devServer) void window.loadURL(devServer);
  else void window.loadFile(path.join(__dirname, "../renderer/index.html"));
}

void app.whenReady().then(() => {
  register();
  createWindow();
  app.on("activate", () => BrowserWindow.getAllWindows().length === 0 && createWindow());
});

app.on("window-all-closed", () => process.platform !== "darwin" && app.quit());
