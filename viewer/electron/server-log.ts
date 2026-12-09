import type { CallSample } from "../shared/protocol";
import { wait } from "./runs";

const DAY_MS = 86_400_000;
/** How often the log is read while calls run. */
const EVERY_MS = 1000;

/** The line the server logs when a stream is over, with its own measurements of it. */
const STREAM =
  /^(\d\d):(\d\d):(\d\d)\.(\d{3}) stream id=\d+ .* chars=(\d+) wait_ms=(\S+) first_audio_ms=(\S+) total_ms=(\S+) audio_s=([\d.]+) .* stalled_ms=(\d+) outcome="(.*)"$/;

/** A stream line as a sample, `at` milliseconds of the server's day; null for any other line. */
export function streamSample(line: string): CallSample | null {
  const found = STREAM.exec(line);
  if (!found) return null;
  const [, hours, minutes, seconds, millis, chars, wait, first, total, audio, stalled, outcome] = found;
  const number = (text: string) => (text === "-" ? 0 : Number(text));
  const logged = ((Number(hours) * 60 + Number(minutes)) * 60 + Number(seconds)) * 1000 + Number(millis);
  return {
    call: -1,
    step: -1,
    // The line is logged when the stream ends; the stream began its wait and its total before.
    at: logged - number(total) - number(wait),
    chars: Number(chars),
    firstMs: first === "-" ? null : Number(first),
    totalMs: number(total),
    audioMs: Number(audio) * 1000,
    stallMs: Number(stalled),
    error: outcome === "done" || outcome === "flushed" ? null : outcome,
  };
}

/** The id the server gave the stream a line is of; its ids count up from one each time it starts. */
function streamId(line: string): number {
  return Number(/ stream id=(\d+) /.exec(line)![1]);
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
    const lines = (await reply.text()).split("\n").filter((line) => STREAM.test(line));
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
