import { expect, test } from "vitest";

import { eventRows, foldSummary } from "../src/features/result/event-rows";
import { wayOf, type LoggedEvent } from "../src/state/run-model";

function events(types: LoggedEvent["type"][]): LoggedEvent[] {
  return types.map((type, seq) => ({ seq, t: seq, type, way: wayOf(type), summary: "", detail: null }));
}

test("a run of audio and timings folds into one row between the other events", () => {
  const rows = eventRows(events(["open", "sent", "ready", "audio", "annotations", "audio", "end", "closed"]), "all");
  expect(rows.map((row) => (row.kind === "fold" ? foldSummary(row.events) : row.event.type))).toEqual(["open", "sent", "ready", "2 audio · 1 annotations", "end", "closed"]);
});

test("a single streamed event stays a row of its own", () => {
  const rows = eventRows(events(["sent", "audio", "end"]), "all");
  expect(rows.map((row) => row.kind)).toEqual(["event", "event", "event"]);
});

test("one way keeps only its events", () => {
  const all = events(["open", "sent", "ready", "audio", "sent", "audio", "end"]);
  expect(eventRows(all, "sent").map((row) => row.kind === "event" && row.event.seq)).toEqual([1, 4]);
  expect(eventRows(all, "received").map((row) => (row.kind === "fold" ? row.events.length : row.event.type))).toEqual(["ready", 2, "end"]);
});
