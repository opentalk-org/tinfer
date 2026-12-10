import type { CallSample } from "../shared/protocol";
import { wait } from "./runs";

const DAY_MS = 86_400_000;
/** How often the log is read while calls run. */
const EVERY_MS = 1000;

/** What the server logs when a stream is over, with its own measurements of it. */
interface Finished {
  timestamp: string;
  message: string;
  "tts.stream": number;
  "tts.text_bytes": number;
  "tts.wait_ms"?: number;
  "tts.first_audio_ms"?: number;
  "tts.total_ms"?: number;
  "tts.audio_s": number;
  "tts.stalled_ms": number;
  "tts.outcome": string;
}

/** The record of a line that says a stream is over; null for any other line. The log is one
 * JSON object a line. */
function finished(line: string): Finished | null {
  if (!line.startsWith("{")) return null;
  const record = JSON.parse(line) as Finished;
  return record.message === "Stream finished" ? record : null;
}

/** A stream's last line as a sample, `at` milliseconds of the server's day; null for any other line. */
export function streamSample(line: string): CallSample | null {
  const record = finished(line);
  if (!record) return null;
  const total = record["tts.total_ms"] ?? 0;
  const outcome = record["tts.outcome"];
  return {
    call: -1,
    step: -1,
    // The line is logged when the stream ends; the stream began its wait and its total before.
    at: (new Date(record.timestamp).getTime() % DAY_MS) - total - (record["tts.wait_ms"] ?? 0),
    chars: record["tts.text_bytes"],
    firstMs: record["tts.first_audio_ms"] ?? null,
    totalMs: total,
    audioMs: record["tts.audio_s"] * 1000,
    stallMs: record["tts.stalled_ms"],
    error: outcome === "done" || outcome === "flushed" ? null : outcome,
  };
}

/** The id the server gave the stream a line is of; its ids count up from one each time it starts. */
function streamId(line: string): number {
  return finished(line)!["tts.stream"];
}

/** Reads the server's log over HTTP while calls run and reports the streams that end in that
 * time as the server measured them: without the network between here and the server. The
 * server's clock is read from the reply's Date header, so the two clocks need not agree. */
export class ServerLog {
  /** The ids of the streams already in the log when the calls began, or reported since. */
  private readonly seen = new Set<number>();
  /** The server's time of day when the calls began. */
  private origin = 0;
  private readonly stopping = new AbortController();

  constructor(
    private readonly url: string,
    private readonly send: (sample: CallSample) => void,
  ) {}

  private async lines(): Promise<{ lines: string[]; now: number }> {
    const reply = await fetch(this.url, { cache: "no-store" });
    if (!reply.ok) throw new Error(`server log: HTTP ${reply.status}`);
    const lines = (await reply.text()).split("\n").filter((line) => finished(line) !== null);
    return { lines, now: new Date(reply.headers.get("date") ?? Date.now()).getTime() % DAY_MS };
  }

  async start(): Promise<void> {
    const { lines, now } = await this.lines();
    for (const line of lines) this.seen.add(streamId(line));
    this.origin = now;
    void this.follow();
  }

  /** Reads again and again, one read at a time: a read of a long log over a slow link takes
   * longer than the time between two, and two at once would report the same streams twice. */
  private async follow(): Promise<void> {
    while (!this.stopping.signal.aborted) {
      const stopped = await wait(EVERY_MS, this.stopping.signal).then(() => false, () => true);
      if (!stopped) await this.read().catch(() => undefined);
    }
  }

  /** Reports the streams that ended since the last read. */
  async read(): Promise<void> {
    const { lines } = await this.lines();
    // A server that restarted counts its streams from one again.
    if (lines.length > 0 && lines.every((line) => !this.seen.has(streamId(line)))) this.seen.clear();
    for (const line of lines.filter((line) => !this.seen.has(streamId(line)))) {
      this.seen.add(streamId(line));
      const sample = streamSample(line)!;
      this.send({ ...sample, at: (sample.at - this.origin + DAY_MS) % DAY_MS });
    }
  }

  stop(): void {
    this.stopping.abort();
  }
}
