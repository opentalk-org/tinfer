import type { LoggedEvent, Way } from "../../state/run-model";

/** The events a stream repeats for as long as it speaks. */
const STREAMED: LoggedEvent["type"][] = ["audio", "annotations", "alignment"];

/** One line of the event list: a single event, or a run of streamed events folded into one. */
export type EventRow = { kind: "event"; event: LoggedEvent } | { kind: "fold"; events: LoggedEvent[] };

/** The events going one way, with each unbroken run of streamed events folded into one row.
 * A stream's audio and timings are most of its events and say little one by one. */
export function eventRows(events: LoggedEvent[], way: Way | "all"): EventRow[] {
  const rows: EventRow[] = [];
  for (const event of events) {
    if (way !== "all" && event.way !== way) continue;
    const last = rows[rows.length - 1];
    if (!STREAMED.includes(event.type)) rows.push({ kind: "event", event });
    else if (last?.kind === "fold") last.events.push(event);
    else rows.push({ kind: "fold", events: [event] });
  }
  return rows.map((row) => (row.kind === "fold" && row.events.length === 1 ? { kind: "event", event: row.events[0] } : row));
}

/** A fold in one line: how many events of each type it holds. */
export function foldSummary(events: LoggedEvent[]): string {
  return STREAMED.map((type) => ({ type, count: events.filter((event) => event.type === type).length }))
    .filter((entry) => entry.count > 0)
    .map((entry) => `${entry.count} ${entry.type}`)
    .join(" · ");
}
