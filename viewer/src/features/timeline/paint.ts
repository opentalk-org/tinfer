import { paintAudio, paintChunks, paintRuler } from "./paint-audio";
import { paintEvents, paintGuides, paintPlayhead, paintUnits, paintWords } from "./paint-lanes";
import type { Scene } from "./scene";

/** Draws one frame of the timeline. */
export function paint(scene: Scene, height: number): void {
  const { context, theme, width, lanes } = scene;
  context.clearRect(0, 0, width, height);
  for (const lane of lanes) {
    if (lane.kind !== "ruler") {
      context.fillStyle = theme.line;
      context.fillRect(0, lane.top, width, 1);
    }
    if (lane.kind === "ruler") paintRuler(scene, lane);
    else if (lane.kind === "audio") paintAudio(scene, lane);
    else if (lane.kind === "chunks") paintChunks(scene, lane);
    else if (lane.kind === "events") paintEvents(scene, lane);
    else if (lane.kind === "word") paintWords(scene, lane);
    else paintUnits(scene, lane);
  }
  paintGuides(scene, lanes);
  paintPlayhead(scene, height);
}
