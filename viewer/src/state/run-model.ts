import type { Annotation, Feature, JsonObject, RunEvent, RunSpec } from "../../shared/protocol";
import type { StreamFormat } from "../../shared/format";

export type RunStatus = "running" | "done" | "error" | "cancelled";

/** One audio event, placed both on the wall clock and on the audio clock. */
export interface Chunk {
  index: number;
  /** Arrival, in milliseconds since the request. */
  t: number;
  bytes: number;
  byteStart: number;
  /** Audio position in seconds; exact for linear formats, by byte share for compressed ones. */
  start: number;
  end: number;
}

export interface LoggedEvent {
  seq: number;
  t: number;
  type: RunEvent["type"];
  summary: string;
  detail: unknown;
}

export interface Run {
  id: number;
  /** The id the main process gave the request; 0 until it answers. */
  remote: number;
  /** Increases whenever the arrays below change in place. */
  rev: number;
  spec: RunSpec;
  /** The document as sent, which annotation source ranges point into. */
  source: string;
  label: string;
  startedAt: number;
  status: RunStatus;
  format: StreamFormat | null;
  events: LoggedEvent[];
  chunks: Chunk[];
  annotations: Annotation[];
  applied: Feature[];
  effective: JsonObject | null;
  generationId: string;
  error: { code: string; message: string } | null;
  firstAudioT: number | null;
  endT: number | null;
  /** Duration the server reported, in seconds. */
  reported: number | null;
  sent: number;
}

const SHORT = 72;

function clip(text: string): string {
  return text.length > SHORT ? `${text.slice(0, SHORT)}…` : text;
}

export function summarise(event: RunEvent): string {
  switch (event.type) {
    case "open":
      return event.detail;
    case "sent":
      return clip(event.label);
    case "ready":
      return event.generationId || "ready";
    case "audio":
      return `${event.bytes.length.toLocaleString()} B`;
    case "annotations":
      return clip(event.items.map((item) => `${item.kind}:${item.value}`).join("  "));
    case "alignment":
      return clip(event.chars.join(""));
    case "applied":
      return `${event.feature.id} · ${event.feature.implementation}`;
    case "flushed":
      return `#${event.sequence}`;
    case "end":
      return event.cancelled ? "cancelled" : [event.evidence, event.durationUs !== undefined ? `${(event.durationUs / 1e6).toFixed(3)} s` : ""].filter(Boolean).join(" · ");
    case "error":
      return `${event.code}: ${event.message}`;
    case "closed":
      return "";
  }
}

/** The event without its audio payload, for the inspector. */
export function detailOf(event: RunEvent): unknown {
  return event.type === "audio" ? { type: "audio", t: event.t, bytes: event.bytes.length } : event;
}
