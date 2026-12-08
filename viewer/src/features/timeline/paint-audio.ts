import { chunkSpan, toSeconds, toX, type Lane, type Scene } from "./scene";

const BAR = 2;
const STEP = 3;

/** A "nice" tick spacing that leaves room for labels. */
function tickStep(scale: number): number {
  const wanted = 84 / scale;
  const steps = [0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 15, 30, 60, 120, 300];
  return steps.find((step) => step >= wanted) ?? 600;
}

function clock(seconds: number, step: number): string {
  if (step < 1) return `${seconds.toFixed(step < 0.1 ? 2 : 1)}s`;
  const minutes = Math.floor(seconds / 60);
  return minutes > 0 ? `${minutes}:${String(Math.round(seconds % 60)).padStart(2, "0")}` : `${Math.round(seconds)}s`;
}

export function paintRuler(scene: Scene, lane: Lane): void {
  const { context, theme, view, width } = scene;
  const step = tickStep(view.scale);
  context.font = `500 10.5px ${theme.font.sans}`;
  context.textBaseline = "middle";
  context.textAlign = "left";
  for (let tick = Math.ceil(view.start / step) * step; toX(view, tick) < width; tick += step) {
    const x = Math.round(toX(view, tick)) + 0.5;
    context.strokeStyle = theme.line;
    context.beginPath();
    context.moveTo(x, lane.top + lane.height - 7);
    context.lineTo(x, lane.top + lane.height);
    context.stroke();
    context.fillStyle = theme.muted;
    context.fillText(clock(tick, step), x + 4, lane.top + lane.height / 2 - 1);
    for (let minor = 1; minor < 5; minor++) {
      const at = Math.round(toX(view, tick + (minor * step) / 5)) + 0.5;
      context.beginPath();
      context.moveTo(at, lane.top + lane.height - 3);
      context.lineTo(at, lane.top + lane.height);
      context.stroke();
    }
  }
}

/** One rounded bar per step, as tall as the loudest sample it covers. */
function bars(scene: Scene, lane: Lane, from: number, to: number): Path2D {
  const { view, store } = scene;
  const path = new Path2D();
  const middle = lane.top + lane.height / 2;
  const reach = lane.height / 2 - 8;
  const first = Math.max(0, Math.floor(from / STEP) * STEP);
  for (let x = first; x < to; x += STEP) {
    const start = toSeconds(view, x) * store.sampleRate;
    const end = toSeconds(view, x + STEP) * store.sampleRate;
    if (end <= 0 || start >= store.length) continue;
    const [low, high] = store.range(start, end);
    const half = Math.max(1, Math.min(1, Math.max(-low, high)) ** 0.82 * reach);
    path.roundRect(x, middle - half, BAR, half * 2, 1);
  }
  return path;
}

export function paintAudio(scene: Scene, lane: Lane): void {
  const { context, theme, view, store, width, time, run } = scene;
  const middle = lane.top + lane.height / 2;
  const end = Math.min(width, toX(view, store.duration));
  context.fillStyle = theme.line;
  context.fillRect(Math.max(0, end), middle - 0.5, width, 1);
  if (store.length === 0) return;
  const shape = bars(scene, lane, 0, end);
  context.fillStyle = theme.name === "dark" ? "#6f6a61" : "#aaa398";
  context.fill(shape);
  const head = toX(view, time);
  if (head > 0) {
    const gradient = context.createLinearGradient(toX(view, 0), 0, toX(view, Math.max(store.duration, 0.01)), 0);
    theme.signal.forEach((colour, index) => gradient.addColorStop(index / (theme.signal.length - 1), colour));
    context.save();
    context.beginPath();
    context.rect(0, lane.top, head, lane.height);
    context.clip();
    context.fillStyle = gradient;
    context.fill(shape);
    context.restore();
  }
  if (run.status === "running") {
    // The write head: where the next chunk will land.
    const glow = context.createLinearGradient(end - 36, 0, end, 0);
    glow.addColorStop(0, "transparent");
    glow.addColorStop(1, `${theme.accent}55`);
    context.fillStyle = glow;
    context.fillRect(end - 36, lane.top + 6, 36, lane.height - 12);
    context.fillStyle = theme.accent;
    context.fillRect(end, lane.top + 6, 1.5, lane.height - 12);
  }
}

export function paintChunks(scene: Scene, lane: Lane): void {
  const { context, theme, view, run, store, width, hover, elapsed } = scene;
  context.font = `500 10.5px ${theme.font.mono}`;
  context.textBaseline = "middle";
  context.textAlign = "left";
  const top = lane.top + 5;
  const height = lane.height - 10;
  for (const chunk of run.chunks) {
    const [start, end] = chunkSpan(run, store, chunk);
    const x = toX(view, start);
    const span = Math.max(1.5, toX(view, end) - x - 1);
    if (x > width || x + span < 0) continue;
    const hovered = hover !== null && "chunk" in hover && hover.chunk === chunk;
    // A chunk glows as it lands and settles within half a second.
    const fresh = Math.max(0, 1 - (elapsed - chunk.t) / 500);
    context.fillStyle = chunk.index % 2 === 0 ? theme.raised : theme.hover;
    context.beginPath();
    context.roundRect(x, top, span, height, 3);
    context.fill();
    if (fresh > 0 || hovered) {
      context.globalAlpha = hovered ? 0.55 : fresh * 0.8;
      context.fillStyle = theme.accent;
      context.fill();
      context.globalAlpha = 1;
    }
    context.strokeStyle = hovered ? theme.accent : theme.line;
    context.stroke();
    if (span > 30) {
      context.fillStyle = hovered ? theme.fg : theme.muted;
      const label = span > 96 ? `${chunk.index + 1} · ${chunk.bytes.toLocaleString()} B` : String(chunk.index + 1);
      context.fillText(label, x + 6, top + height / 2 + 0.5);
    }
  }
}
