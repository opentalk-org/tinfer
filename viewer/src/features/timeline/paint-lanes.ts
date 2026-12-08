import type { Annotation } from "../../../shared/protocol";
import { toX, type Lane, type LaneKind, type Scene } from "./scene";

/** Shortens text to fit a width, ending in an ellipsis. */
function fitText(context: CanvasRenderingContext2D, text: string, width: number): string {
  if (context.measureText(text).width <= width) return text;
  let cut = text.length;
  while (cut > 0 && context.measureText(`${text.slice(0, cut)}…`).width > width) cut--;
  return cut > 0 ? `${text.slice(0, cut)}…` : "";
}

export function laneColour(scene: Pick<Scene, "theme">, kind: LaneKind): string {
  const [word, phoneme, character, , mark] = scene.theme.series;
  return { word, phoneme, character, events: mark, ruler: "", audio: "", chunks: "" }[kind];
}

function spanOf(scene: Scene, item: Annotation): [number, number] {
  const start = toX(scene.view, (item.startUs ?? 0) / 1e6);
  const end = toX(scene.view, (item.endUs ?? item.startUs ?? 0) / 1e6);
  return [start, Math.max(2, end - start - 1)];
}

/** Rows the word lane spreads its labels over, so a short word next to others keeps its whole text. */
const WORD_ROWS = 3;

/**
 * Words: a block per word sized by its timing, with the whole word written from the block's
 * left edge. A word goes on the first row that is free at its start, else the row that frees
 * up soonest, so neighbours alternate rows instead of being cut short.
 */
export function paintWords(scene: Scene, lane: Lane): void {
  const { context, theme, width, hover, time } = scene;
  const colour = laneColour(scene, "word");
  const rowHeight = (lane.height - 6) / WORD_ROWS;
  const free = new Array<number>(WORD_ROWS).fill(-Infinity);
  context.font = `500 11px ${theme.font.sans}`;
  context.textBaseline = "middle";
  context.textAlign = "left";
  for (const item of lane.items) {
    const [x, span] = spanOf(scene, item);
    const reach = Math.max(span, context.measureText(item.value).width + 10);
    const open = free.findIndex((end) => end <= x);
    const row = open >= 0 ? open : free.indexOf(Math.min(...free));
    free[row] = x + reach;
    if (x > width || x + reach < 0) continue;
    const top = lane.top + 3 + row * rowHeight;
    const active = time * 1e6 >= (item.startUs ?? 0) && time * 1e6 < (item.endUs ?? 0);
    const hovered = hover !== null && "annotation" in hover && hover.annotation === item;
    context.beginPath();
    context.roundRect(x, top + 1, span, rowHeight - 2, 3);
    context.fillStyle = active ? colour : `${colour}${hovered ? "55" : "26"}`;
    context.fill();
    context.fillStyle = active || hovered ? theme.fg : theme.secondary;
    context.fillText(item.value, x + 5, top + rowHeight / 2 + 0.5);
  }
}

/** Characters and phonemes: a block per unit, lit while it is being spoken. */
export function paintUnits(scene: Scene, lane: Lane): void {
  const { context, theme, width, hover, time } = scene;
  const colour = laneColour(scene, lane.kind);
  const top = lane.top + 3;
  const height = lane.height - 6;
  context.font = `500 10.5px ${theme.font.mono}`;
  context.textBaseline = "middle";
  context.textAlign = "center";
  for (const item of lane.items) {
    const [x, span] = spanOf(scene, item);
    if (x > width || x + span < 0) continue;
    const active = time * 1e6 >= (item.startUs ?? 0) && time * 1e6 < (item.endUs ?? 0);
    const hovered = hover !== null && "annotation" in hover && hover.annotation === item;
    context.beginPath();
    context.roundRect(x, top, span, height, 3);
    context.fillStyle = active ? colour : `${colour}${hovered ? "55" : "26"}`;
    context.fill();
    if (span < 9) continue;
    const label = fitText(context, item.value, span - 4);
    context.fillStyle = active ? theme.inset : hovered ? theme.fg : theme.secondary;
    if (label) context.fillText(label, x + span / 2, top + height / 2 + 0.5);
  }
}

function hatch(scene: Scene, x: number, top: number, span: number, height: number, colour: string): void {
  const { context } = scene;
  context.save();
  context.beginPath();
  context.roundRect(x, top, span, height, 3);
  context.clip();
  context.strokeStyle = `${colour}66`;
  context.lineWidth = 1;
  context.beginPath();
  for (let offset = -height; offset < span; offset += 6) {
    context.moveTo(x + offset, top + height);
    context.lineTo(x + offset + height, top);
  }
  context.stroke();
  context.restore();
}

/** Marks are flags at a point; breaks are hatched spans of silence. */
export function paintEvents(scene: Scene, lane: Lane): void {
  const { context, theme, width, hover } = scene;
  const top = lane.top + 3;
  const height = lane.height - 6;
  context.font = `600 10.5px ${theme.font.sans}`;
  context.textBaseline = "middle";
  context.textAlign = "left";
  for (const item of lane.items) {
    const [x, span] = spanOf(scene, item);
    if (x > width || x + Math.max(span, 80) < 0) continue;
    const hovered = hover !== null && "annotation" in hover && hover.annotation === item;
    if (item.kind === "break") {
      const colour = theme.series[5];
      hatch(scene, x, top, span, height, colour);
      context.strokeStyle = hovered ? colour : `${colour}80`;
      context.beginPath();
      context.roundRect(x, top, span, height, 3);
      context.stroke();
      context.fillStyle = colour;
      const label = fitText(context, item.value, span - 8);
      if (label) context.fillText(label, x + 5, top + height / 2 + 0.5);
      continue;
    }
    const colour = theme.series[4];
    const label = item.value;
    const pill = context.measureText(label).width + 12;
    context.fillStyle = colour;
    context.fillRect(Math.round(x), lane.top, 1.5, lane.height);
    context.beginPath();
    context.roundRect(x, top, pill, height, [0, 4, 4, 0]);
    context.globalAlpha = hovered ? 1 : 0.9;
    context.fill();
    context.globalAlpha = 1;
    context.fillStyle = theme.inset;
    context.fillText(label, x + 6, top + height / 2 + 0.5);
  }
}

/** Mark positions also cross the audio lane as faint guides. */
export function paintGuides(scene: Scene, lanes: Lane[]): void {
  const { context, theme, view } = scene;
  const audio = lanes.find((lane) => lane.kind === "audio")!;
  const marks = lanes.find((lane) => lane.kind === "events")?.items.filter((item) => item.kind === "mark") ?? [];
  context.strokeStyle = `${theme.series[4]}66`;
  context.setLineDash([2, 3]);
  for (const mark of marks) {
    const x = Math.round(toX(view, (mark.startUs ?? 0) / 1e6)) + 0.5;
    context.beginPath();
    context.moveTo(x, audio.top + 4);
    context.lineTo(x, audio.top + audio.height - 4);
    context.stroke();
  }
  context.setLineDash([]);
}

export function paintPlayhead(scene: Scene, height: number): void {
  const { context, theme, view, time } = scene;
  const x = Math.round(toX(view, time));
  if (x < 0 || x > scene.width) return;
  context.fillStyle = theme.fg;
  context.fillRect(x - 0.75, 0, 1.5, height);
  context.beginPath();
  context.moveTo(x - 5, 0);
  context.lineTo(x + 5, 0);
  context.lineTo(x + 5, 5);
  context.lineTo(x, 10);
  context.lineTo(x - 5, 5);
  context.closePath();
  context.fill();
}
