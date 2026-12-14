import { expect, test } from "vitest";

import type { Annotation } from "../shared/protocol";
import { endOf, lanesOf } from "../src/features/timeline/scene";
import { displayAnnotations } from "../src/state/annotations";

const word: Annotation = {
  kind: "word", value: "kota", startUs: 800_000, sources: [], timeOrigin: "utterance", provenance: "model",
};
const chunk = { index: 0, t: 10, bytes: 48_000, byteStart: 0, start: 0, end: 1 };

test("the last open word follows the audio until the server reports its duration", () => {
  const run = { annotations: [word], chunks: [chunk], reported: null };
  const live = lanesOf(run).find((lane) => lane.kind === "word")!;
  expect(endOf(live, live.items[0])).toBe(1_000_000);
  const completed = lanesOf({ ...run, reported: 1.24 }).find((lane) => lane.kind === "word")!;
  expect(endOf(completed, completed.items[0])).toBe(1_240_000);
  expect(completed.items[0].estimatedEnd).toBe(true);
  expect(word.endUs).toBeUndefined();
});

test("the next word and trailing break bound speech while a mark stays a point", () => {
  const first = { ...word, value: "ma", startUs: 600_000 };
  const mark = { ...word, kind: "mark", startUs: 700_000 };
  const pause = { ...word, kind: "break", startUs: 1_200_000, endUs: 2_000_000 };
  const items = displayAnnotations({ annotations: [first, mark, word, pause], chunks: [], reported: 2 });
  expect(items.map((item) => item.endUs)).toEqual([800_000, undefined, 1_200_000, 2_000_000]);
  expect(items[1]).toBe(mark);
  expect(items[3]).toBe(pause);
});

test("explicit ends and words ahead of the audio are left alone", () => {
  const closed = { ...word, endUs: 920_000 };
  expect(displayAnnotations({ annotations: [closed], chunks: [], reported: 1 })[0]).toBe(closed);
  expect(displayAnnotations({ annotations: [word], chunks: [{ ...chunk, end: 0.6 }], reported: null })[0]).toBe(word);
});
