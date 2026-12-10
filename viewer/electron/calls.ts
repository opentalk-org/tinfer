import type { AudioFormatSpec, CallEvent, CallPlan, CallPrompt, CallSample, RunSpec } from "../shared/protocol";
import { grpcFormat, Meter } from "../shared/format";
import { Run, wait } from "./runs";
import { ServerLog } from "./server-log";

/** The server logs a stream when it closes, a moment after its last audio. */
const LOG_SETTLE_MS = 1500;

/** A request that failed has no audio to wait out; the call tries its next one after this. */
const FAILED_GAP_MS = 1000;

/** A random factor with mean one, log-normal with `sigma`: mostly a little under one, now
 * and then several times it, as people who answer at once and people who take their time. */
export function spread(sigma: number): number {
  const normal = Math.sqrt(-2 * Math.log(1 - Math.random())) * Math.cos(2 * Math.PI * Math.random());
  return Math.exp(sigma * normal - (sigma * sigma) / 2);
}

type Launch = (run: Run, spec: RunSpec) => void;
type Outcome = Pick<CallSample, "firstMs" | "totalMs" | "audioMs" | "stallMs" | "error">;

/** A simulation of phone calls in flight. Its audio is measured here and never forwarded. */
export class Calls {
  private readonly stopping = new AbortController();
  private readonly active = new Map<number, Run>();
  private readonly started = performance.now();
  private nextRun = 1;

  constructor(
    private readonly plan: CallPlan,
    private readonly launch: Launch,
    private readonly send: (event: CallEvent) => void,
  ) {
    void this.run();
  }

  private async run(): Promise<void> {
    const log = this.plan.serverLog ? new ServerLog(this.plan.serverLog, (sample) => this.send({ type: "server", sample })) : null;
    // A log that cannot be read leaves the server's side empty; the calls run all the same.
    const reading = (await log?.start().then(() => true, () => false)) ?? false;
    await Promise.allSettled(Array.from({ length: this.plan.calls }, (_, call) => this.converse(call)));
    log?.stop();
    if (reading) {
      await wait(LOG_SETTLE_MS, new AbortController().signal);
      await log!.read().catch(() => undefined);
    }
    this.send({ type: "done" });
  }

  stop(): void {
    this.stopping.abort();
    for (const run of this.active.values()) run.cancel();
  }

  private left(): number {
    return this.started + this.plan.seconds * 1000 - performance.now();
  }

  /** One line's calls, back to back, until the time is up. */
  private async converse(call: number): Promise<void> {
    await wait(Math.random() * this.plan.staggerMs, this.stopping.signal);
    while (this.left() > 0) {
      for (const [step, prompts] of this.plan.script.entries()) {
        const prompt = prompts[Math.floor(Math.random() * prompts.length)];
        const begun = performance.now();
        this.send({ type: "begin", call, step });
        const outcome = await this.request(call, prompt);
        this.send({ type: "sample", sample: { call, step, at: begun - this.started, chars: prompt.chars, ...outcome } });
        // The gap runs from the request's start: the audio, then the caller's time, which
        // is their share of the gap on average.
        const caller = ((outcome.audioMs * this.plan.callerShare) / (1 - this.plan.callerShare)) * spread(this.plan.callerSpread);
        const gap = outcome.error === null ? outcome.audioMs + caller : FAILED_GAP_MS;
        const pause = Math.max(0, begun + gap - performance.now());
        if (this.stopping.signal.aborted || this.left() <= pause) return;
        await wait(pause, this.stopping.signal);
      }
    }
  }

  private request(call: number, prompt: CallPrompt): Promise<Outcome> {
    return new Promise((resolve) => {
      const outcome: Outcome = { firstMs: null, totalMs: 0, audioMs: 0, stallMs: 0, error: null };
      let meter = this.plan.format && new Meter(this.plan.format);
      // When a listener who started playing at the first audio runs out of it.
      let dry = 0;
      const run = new Run(
        this.nextRun++,
        call + 1,
        ({ event }) => {
          if (event.type === "ready") meter = new Meter(grpcFormat(event.config.output as AudioFormatSpec));
          if (event.type === "error") outcome.error = `${event.code}: ${event.message}`;
          if (event.type === "audio") {
            if (outcome.firstMs === null) [outcome.firstMs, dry] = [event.t, event.t];
            outcome.stallMs += Math.max(0, event.t - dry);
            const length = meter!.add(event.bytes);
            dry = Math.max(dry, event.t) + length;
            outcome.audioMs += length;
          }
          if (event.type === "closed") {
            outcome.totalMs = event.t;
            resolve(outcome);
          }
        },
        (id) => this.active.delete(id),
      );
      this.active.set(run.id, run);
      this.launch(run, prompt.spec);
    });
  }
}
