import type { RunEvent, RunMessage } from "../shared/protocol";

/** `Omit` that keeps each member of the event union separate. */
type Untimed<T> = T extends unknown ? Omit<T, "t"> : never;

/** One synthesis in flight: stamps events with the time since the request and hands them on. */
export class Run {
  private readonly started = performance.now();
  private closed = false;
  /** Stops the transport; set by the runner once the request is under way. */
  cancel: () => void = () => {};

  constructor(
    readonly id: number,
    /** The connection it goes over: 0 for the studio, a simulated call's own otherwise. */
    readonly line: number,
    private readonly send: (message: RunMessage) => void,
    private readonly finished: (id: number) => void,
  ) {}

  emit(event: Untimed<RunEvent>): void {
    if (this.closed) return;
    const timed = { ...event, t: performance.now() - this.started } as RunEvent;
    this.send({ runId: this.id, event: timed });
  }

  fail(code: string, message: string): void {
    this.emit({ type: "error", code, message });
    this.close();
  }

  close(): void {
    if (this.closed) return;
    this.emit({ type: "closed" });
    this.closed = true;
    this.finished(this.id);
  }
}

/** Resolves after `ms`, or rejects as soon as the signal aborts; at once when it already has. */
export function wait(ms: number, signal: AbortSignal): Promise<void> {
  return new Promise((resolve, reject) => {
    if (signal.aborted) return reject(new Error("cancelled"));
    const timer = setTimeout(resolve, ms);
    signal.addEventListener("abort", () => {
      clearTimeout(timer);
      reject(new Error("cancelled"));
    });
  });
}
