import type { CallSample } from "../shared/protocol";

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

/** Reads the server's log over HTTP while calls run and reports the streams that end in that
 * time as the server measured them: without the network between here and the server. The
 * server's clock is read from the reply's Date header, so the two clocks need not agree. */
export class ServerLog {
  /** Stream lines already in the log when the calls began, or reported since. */
  private seen = 0;
  /** The server's time of day when the calls began. */
  private origin = 0;
  private timer: NodeJS.Timeout | null = null;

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
    [this.seen, this.origin] = [lines.length, now];
    this.timer = setInterval(() => void this.read().catch(() => undefined), EVERY_MS);
  }

  /** Reports the streams that ended since the last read. */
  async read(): Promise<void> {
    const { lines } = await this.lines();
    // A server that restarted began its log again.
    const fresh = lines.slice(lines.length < this.seen ? 0 : this.seen);
    this.seen = lines.length;
    for (const line of fresh) {
      const sample = streamSample(line)!;
      this.send({ ...sample, at: (sample.at - this.origin + DAY_MS) % DAY_MS });
    }
  }

  stop(): void {
    if (this.timer) clearInterval(this.timer);
  }
}
