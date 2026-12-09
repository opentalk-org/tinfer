import { create } from "zustand";

import type { Annotation, RunEvent } from "../../shared/protocol";
import { Assembler } from "../audio/assemble";
import { bytesPerSample, isLinear, type StreamFormat } from "../audio/format";
import { PcmStore } from "../audio/pcm-store";
import { player } from "../audio/player";
import { ByteMap } from "../speech/bytes";
import { toast } from "../ui/Toast";
import { bridge } from "./bridge";
import { buildRun, SettingsError } from "./build";
import { useConnection } from "./connection";
import { useDocument } from "./document";
import { useRequest } from "./request";
import { detailOf, summarise, type Run } from "./run-model";
import { useUi } from "./ui";

interface Audio {
  store: PcmStore;
  assembler: Assembler | null;
  /** Where the next plain-text alignment character is looked for in the source. */
  cursor: number;
  map: ByteMap;
}

const audio = new Map<number, Audio>();
const KEEP = 12;

interface RunsState {
  runs: Run[];
  activeId: number | null;
  start: () => Promise<void>;
  cancel: () => void;
  select: (id: number) => void;
  remove: (id: number) => void;
}

/** The audio of a run; it lives outside the store because it changes many times a second. */
export function runStore(id: number | null | undefined): PcmStore | null {
  return id == null ? null : (audio.get(id)?.store ?? null);
}

function labelOf(run: Pick<Run, "spec">): string {
  const { spec } = run;
  if (spec.transport === "grpc") return { unary: "gRPC unary", stream: "gRPC stream", incremental: "gRPC incremental" }[spec.method];
  if (spec.transport === "ws") return "WebSocket";
  return { full: "HTTP", stream: "HTTP stream", timestamps: "HTTP timed", "stream-timestamps": "HTTP timed stream" }[spec.endpoint];
}

/** Places chunk-relative character timings on the utterance clock and finds each character in the text. */
function aligned(run: Run, held: Audio, event: Extract<RunEvent, { type: "alignment" }>): Annotation[] {
  const offsetMs = (run.chunks[run.chunks.length - 1]?.start ?? 0) * 1000;
  return event.chars.map((value, index) => {
    const at = run.source.indexOf(value, held.cursor);
    const found = value.trim() !== "" && at !== -1 && at - held.cursor < 12;
    if (found) held.cursor = at + value.length;
    return {
      kind: "character",
      value,
      startUs: (offsetMs + event.startMs[index]) * 1000,
      endUs: (offsetMs + event.endMs[index]) * 1000,
      sources: found ? [{ start: held.map.byte(at), end: held.map.byte(at + value.length) }] : [],
      provenance: "estimated",
      timeOrigin: "utterance",
    };
  });
}

function beginAudio(run: Run, held: Audio, format: StreamFormat): void {
  run.format = format;
  held.store.sampleRate = format.sampleRate;
  held.assembler = new Assembler(held.store, format);
}

function onAudio(run: Run, held: Audio, t: number, bytes: Uint8Array): void {
  if (!held.assembler) return;
  const byteStart = held.assembler.received;
  const start = held.store.duration;
  held.assembler.push(bytes);
  run.firstAudioT ??= t;
  const linear = run.format !== null && isLinear(run.format);
  const end = linear ? start + bytes.length / bytesPerSample(run.format!) / run.format!.sampleRate : start;
  run.chunks.push({ index: run.chunks.length, t, bytes: bytes.length, byteStart, start, end: Math.max(end, held.store.duration) });
}

/** Applies one event to a run in place. */
function reduce(run: Run, held: Audio, event: RunEvent): void {
  run.events.push({ seq: run.events.length, t: event.t, type: event.type, summary: summarise(event), detail: detailOf(event) });
  switch (event.type) {
    case "ready": {
      run.effective = event.config;
      run.applied.push(...event.applied);
      run.generationId = event.generationId;
      const output = (event.config.output ?? {}) as { container?: string; sampleRateHz?: number };
      const rate = output.sampleRateHz ?? 24000;
      beginAudio(run, held, { encoding: output.container === "wav" ? "wav" : "pcm", sampleRate: rate, label: `${output.container === "wav" ? "wav" : "pcm"}_${rate}` });
      break;
    }
    case "audio":
      onAudio(run, held, event.t, event.bytes);
      break;
    case "annotations":
      run.annotations.push(...event.items);
      break;
    case "alignment":
      run.annotations.push(...aligned(run, held, event));
      break;
    case "applied":
      run.applied.push(event.feature);
      break;
    case "sent":
      run.sent += event.bytes;
      break;
    case "end":
      run.endT = event.t;
      run.reported = event.durationUs !== undefined ? event.durationUs / 1e6 : null;
      if (event.cancelled) run.status = "cancelled";
      break;
    case "error":
      run.error = { code: event.code, message: event.message };
      run.status = "error";
      break;
    case "closed":
      run.endT ??= event.t;
      if (run.status === "running") run.status = "done";
      break;
    case "open":
    case "flushed":
      break;
  }
}

/** Points the editor or the inspector at what a server error names. */
function locate(run: Run): void {
  const message = run.error!.message;
  const ssml = /^SSML byte (\d+): (.*)$/s.exec(message);
  if (ssml) {
    const at = new ByteMap(run.source).index(Number(ssml[1]));
    useDocument.getState().editor?.report({ at, message: ssml[2] });
  }
  const field = /^config\.([A-Za-z_]+)/.exec(message) ?? /^([a-z_]+) must /.exec(message) ?? /field: ([a-z_]+)$/.exec(message);
  if (field) useRequest.getState().setFieldError({ field: field[1], message });
}

export const useRuns = create<RunsState>((set, get) => ({
  runs: [],
  activeId: null,

  start: async () => {
    const { transport } = useRequest.getState();
    const document = useDocument.getState();
    const source = transport === "grpc" ? document.ssml : document.plain;
    document.editor?.report(null);
    let built;
    try {
      built = buildRun(source, useConnection.getState().voice);
    } catch (error) {
      if (!(error instanceof SettingsError)) throw error;
      useRequest.getState().setFieldError({ field: error.field, message: error.message });
      return toast("bad", error.message);
    }
    const id = (get().runs[0]?.id ?? 0) + 1;
    const run: Run = {
      id, remote: 0, rev: 0, spec: built.spec, source, label: "", startedAt: Date.now(), status: "running", format: null,
      events: [], chunks: [], annotations: [], applied: [], effective: null, generationId: "", error: null,
      firstAudioT: null, endT: null, reported: null, sent: 0,
    };
    run.label = labelOf(run);
    const held: Audio = { store: new PcmStore(24000), assembler: null, cursor: 0, map: new ByteMap(source) };
    if (built.format) beginAudio(run, held, built.format);
    audio.set(id, held);
    for (const dropped of get().runs.slice(KEEP - 1)) audio.delete(dropped.id);
    set({ runs: [run, ...get().runs.slice(0, KEEP - 1)], activeId: id });
    player.attach(held.store);
    player.live = true;
    if (useUi.getState().autoplay) player.play(0);
    run.remote = await bridge.startRun(built.spec);
  },

  cancel: () => {
    const run = get().runs.find((candidate) => candidate.id === get().activeId);
    if (run?.status === "running") void bridge.cancelRun(run.remote);
  },

  select: (id) => {
    set({ activeId: id });
    const run = get().runs.find((candidate) => candidate.id === id);
    player.attach(runStore(id));
    player.live = run?.status === "running";
    useDocument.getState().editor?.spotlight(null);
  },

  remove: (id) => {
    audio.delete(id);
    const runs = get().runs.filter((run) => run.id !== id);
    set({ runs });
    if (get().activeId === id && runs[0]) get().select(runs[0].id);
    if (runs.length === 0) {
      set({ activeId: null });
      player.attach(null);
    }
  },
}));

/** Events are applied in place and published once per frame, however fast they arrive. */
let scheduled = false;

function publish(): void {
  scheduled = false;
  useRuns.setState((state) => ({ runs: state.runs.map((run) => ({ ...run })) }));
}

bridge.onRunEvent(({ runId, event }) => {
  const state = useRuns.getState();
  const run = state.runs.find((candidate) => candidate.remote === runId || (candidate.remote === 0 && candidate.status === "running"));
  const held = run && audio.get(run.id);
  if (!run || !held) return;
  reduce(run, held, event);
  run.rev++;
  if (event.type === "error") locate(run);
  if (event.type === "closed") {
    void Promise.resolve(held.assembler?.finish()).then(() => {
      if (useRuns.getState().activeId !== run.id) return;
      player.settle();
      if (held.store.length === 0) player.pause();
    });
  }
  if (!scheduled) {
    scheduled = true;
    requestAnimationFrame(publish);
  }
});

export function useActiveRun(): Run | null {
  return useRuns((state) => state.runs.find((run) => run.id === state.activeId) ?? null);
}
