import type { Annotation } from "../../shared/protocol";
import type { Run } from "./run-model";

export interface DisplayAnnotation extends Annotation {
  estimatedEnd?: true;
}

/** A streamed word can arrive before its end is known. Keep estimates out of the server events. */
export function displayAnnotations(run: Pick<Run, "annotations" | "reported" | "chunks">): DisplayAnnotation[] {
  const items: DisplayAnnotation[] = run.annotations.slice();
  const duration = run.reported ?? run.chunks.at(-1)?.end;
  let boundary = duration === undefined ? undefined : Math.round(duration * 1e6);
  for (let index = items.length - 1; index >= 0; index--) {
    const item = items[index];
    if (item.startUs === undefined || (item.kind !== "word" && item.kind !== "break")) continue;
    if (item.kind === "word" && item.endUs === undefined && boundary !== undefined && boundary > item.startUs) {
      items[index] = { ...item, endUs: boundary, estimatedEnd: true };
    }
    boundary = item.startUs;
  }
  return items;
}
