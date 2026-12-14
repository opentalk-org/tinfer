import type { PcmStore } from "../../audio/pcm-store";
import { displayAnnotations, type DisplayAnnotation } from "../../state/annotations";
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
  items: DisplayAnnotation[];
}

export type Target = { lane: LaneKind; chunk: Chunk } | { lane: LaneKind; annotation: DisplayAnnotation };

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

const HEIGHTS: Record<LaneKind, number> = { ruler: 22, audio: 76, chunks: 24, word: 26, character: 22, phoneme: 22, events: 24 };
const LABELS: Record<LaneKind, string> = { ruler: "", audio: "Audio", chunks: "Chunks", word: "Words", character: "Characters", phoneme: "Phonemes", events: "Events" };

/** Where an item of `lane` ends, in µs. A word sent while still being said has no end and runs to the next word; an event without an end is a point. */
export function endOf(lane: Lane, item: DisplayAnnotation): number {
  if (item.endUs !== undefined) return item.endUs;
  const next = lane.kind === "events" ? undefined : lane.items[lane.items.indexOf(item) + 1];
  return next?.startUs ?? item.startUs ?? 0;
}

/** The lanes a run needs: audio and chunks always, one per annotation kind that arrived. */
export function lanesOf(run: Pick<Run, "annotations" | "reported" | "chunks">): Lane[] {
  const annotations = displayAnnotations(run);
  const of = (kinds: string[]) => annotations.filter((annotation) => kinds.includes(annotation.kind));
  const optional: [LaneKind, DisplayAnnotation[]][] = [
    ["word", of(["word"])],
    ["character", of(["character"])],
    ["phoneme", of(["phoneme"])],
    ["events", of(["mark", "break", "action", "viseme"])],
  ];
  const kinds: [LaneKind, DisplayAnnotation[]][] = [["ruler", []], ["audio", []], ["chunks", []], ...optional.filter(([, items]) => items.length > 0)];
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
      return seconds >= candidate.start && seconds < Math.max(candidate.end, candidate.start + slack);
    });
    return chunk ? { lane: lane.kind, chunk } : null;
  }
  const annotation = lane.items.find((item) => {
    const start = (item.startUs ?? 0) / 1e6;
    const end = endOf(lane, item) / 1e6;
    return seconds >= start - slack && seconds < Math.max(end, start + slack * 2);
  });
  return annotation ? { lane: lane.kind, annotation } : null;
}
