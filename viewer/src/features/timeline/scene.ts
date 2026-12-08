import type { Annotation } from "../../../shared/protocol";
import { isLinear } from "../../audio/format";
import type { PcmStore } from "../../audio/pcm-store";
import type { Chunk, Run } from "../../state/run-model";
import type { Theme } from "../../theme/tokens";

export interface View {
  /** Seconds at the left edge. */
  start: number;
  /** Pixels per second. */
  scale: number;
}

export type LaneKind = "ruler" | "audio" | "chunks" | "word" | "character" | "phoneme" | "events";

export interface Lane {
  kind: LaneKind;
  label: string;
  top: number;
  height: number;
  items: Annotation[];
}

export type Target = { lane: LaneKind; chunk: Chunk } | { lane: LaneKind; annotation: Annotation };

/** Everything one frame is drawn from. */
export interface Scene {
  context: CanvasRenderingContext2D;
  width: number;
  theme: Theme;
  view: View;
  run: Run;
  store: PcmStore;
  lanes: Lane[];
  /** Playback position in seconds. */
  time: number;
  hover: Target | null;
  /** Milliseconds since the request, on the wall clock. */
  elapsed: number;
}

const HEIGHTS: Record<LaneKind, number> = { ruler: 24, audio: 128, chunks: 28, word: 28, character: 24, phoneme: 24, events: 28 };
const LABELS: Record<LaneKind, string> = { ruler: "", audio: "Audio", chunks: "Chunks", word: "Words", character: "Characters", phoneme: "Phonemes", events: "Events" };

/** The lanes a run needs: audio and chunks always, one per annotation kind that arrived. */
export function lanesOf(run: Run): Lane[] {
  const of = (kinds: string[]) => run.annotations.filter((annotation) => kinds.includes(annotation.kind));
  const optional: [LaneKind, Annotation[]][] = [
    ["word", of(["word"])],
    ["character", of(["character"])],
    ["phoneme", of(["phoneme"])],
    ["events", of(["mark", "break", "action", "viseme"])],
  ];
  const kinds: [LaneKind, Annotation[]][] = [["ruler", []], ["audio", []], ["chunks", []], ...optional.filter(([, items]) => items.length > 0)];
  let top = 0;
  return kinds.map(([kind, items]) => {
    const lane = { kind, label: LABELS[kind], top, height: HEIGHTS[kind], items };
    top += lane.height;
    return lane;
  });
}

/** Length of the timeline in seconds: the audio, or the last annotation if that ends later. */
export function durationOf(run: Run, store: PcmStore): number {
  const last = run.annotations.reduce((latest, annotation) => Math.max(latest, (annotation.endUs ?? annotation.startUs ?? 0) / 1e6), 0);
  return Math.max(store.duration, run.reported ?? 0, last);
}

/** Where a chunk sits in the audio. Compressed audio has no exact answer, so its share of the bytes stands in. */
export function chunkSpan(run: Run, store: PcmStore, chunk: Chunk): [number, number] {
  if (run.format && isLinear(run.format)) return [chunk.start, chunk.end];
  const last = run.chunks[run.chunks.length - 1];
  const total = last.byteStart + last.bytes;
  return [(chunk.byteStart / total) * store.duration, ((chunk.byteStart + chunk.bytes) / total) * store.duration];
}

export function toX(view: View, seconds: number): number {
  return (seconds - view.start) * view.scale;
}

export function toSeconds(view: View, x: number): number {
  return view.start + x / view.scale;
}

/** The view that shows the whole run, never zoomed in past a few seconds of empty track. */
export function fit(duration: number, width: number): View {
  return { start: 0, scale: width / Math.max(duration * 1.02, 2.5) };
}

export function hit(scene: Pick<Scene, "lanes" | "view" | "run" | "store">, x: number, y: number): Target | null {
  const lane = scene.lanes.find((candidate) => y >= candidate.top && y < candidate.top + candidate.height);
  if (!lane) return null;
  const seconds = toSeconds(scene.view, x);
  const slack = 3 / scene.view.scale;
  if (lane.kind === "chunks") {
    const chunk = scene.run.chunks.find((candidate) => {
      const [start, end] = chunkSpan(scene.run, scene.store, candidate);
      return seconds >= start && seconds < Math.max(end, start + slack);
    });
    return chunk ? { lane: lane.kind, chunk } : null;
  }
  const annotation = lane.items.find((item) => {
    const start = (item.startUs ?? 0) / 1e6;
    const end = (item.endUs ?? item.startUs ?? 0) / 1e6;
    return seconds >= start - slack && seconds < Math.max(end, start + slack * 2);
  });
  return annotation ? { lane: lane.kind, annotation } : null;
}
