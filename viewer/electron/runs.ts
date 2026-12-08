import type { WebContents } from "electron";

import type { RunEvent } from "../shared/protocol";

/** `Omit` that keeps each member of the event union separate. */
type Untimed<T> = T extends unknown ? Omit<T, "t"> : never;

/** One synthesis in flight: stamps events with the time since the request and forwards them. */
export class Run {
  private readonly started = performance.now();
  private closed = false;
  /** Stops the transport; set by the runner once the request is under way. */
  cancel: () => void = () => {};

  constructor(
    readonly id: number,
    private readonly target: WebContents,
    private readonly finished: (id: number) => void,
  ) {}

  emit(event: Untimed<RunEvent>): void {
    if (this.closed) return;
    const timed = { ...event, t: performance.now() - this.started } as RunEvent;
    if (!this.target.isDestroyed()) this.target.send("run:event", { runId: this.id, event: timed });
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

/** Resolves after `ms`, or rejects as soon as the signal aborts. */
export function wait(ms: number, signal: AbortSignal): Promise<void> {
  return new Promise((resolve, reject) => {
    const timer = setTimeout(resolve, ms);
    signal.addEventListener("abort", () => {
      clearTimeout(timer);
      reject(new Error("cancelled"));
    });
  });
}
