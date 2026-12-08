import { describe, expect, it } from "vitest";

import type { CallEvent, CallPlan, CallSample, RunSpec } from "../shared/protocol";
import { Calls } from "../electron/calls";
import type { Run } from "../electron/runs";

const SPEC = { transport: "http" } as RunSpec;

/** A server that answers after 10 ms with 100 ms of audio at 48 kB a second. */
function answer(run: Run): void {
  setTimeout(() => {
    run.emit({ type: "audio", bytes: new Uint8Array(4800) });
    run.close();
  }, 10);
}

function simulate(plan: Partial<CallPlan>): Promise<CallSample[]> {
  const samples: CallSample[] = [];
  const whole = { calls: 2, seconds: 0.5, callerShare: 0.5, staggerMs: 0, bytesPerSecond: 48000, script: [[{ chars: 5, spec: SPEC }], [{ chars: 9, spec: SPEC }]], ...plan };
  return new Promise((resolve) => {
    new Calls(whole, answer, (event: CallEvent) => {
      if (event.type === "sample") samples.push(event.sample);
      if (event.type === "done") resolve(samples);
    });
  });
}

describe("simulated calls", () => {
  it("sends a call's requests in order, each after the audio and the caller's share", async () => {
    const samples = await simulate({});
    const first = samples.filter((sample) => sample.call === 0);
    expect(first.slice(0, 3).map((sample) => sample.step)).toEqual([0, 1, 0]);
    expect(first.slice(0, 2).map((sample) => sample.chars)).toEqual([5, 9]);
    expect(first[0].audioMs).toBeCloseTo(100);
    // 100 ms of audio and as long again for the caller, from start to start.
    const gap = first[1].at - first[0].at;
    expect(gap).toBeGreaterThan(190);
    expect(gap).toBeLessThan(260);
    expect(samples.every((sample) => sample.error === null && sample.stallMs === 0 && sample.firstMs! >= 9)).toBe(true);
    expect(new Set(samples.map((sample) => sample.call)).size).toBe(2);
  });

  it("stops when told to", async () => {
    const samples: CallSample[] = [];
    const done = new Promise<void>((resolve) => {
      const calls = new Calls({ calls: 3, seconds: 60, callerShare: 0.5, staggerMs: 0, bytesPerSecond: 48000, script: [[{ chars: 5, spec: SPEC }]] }, answer, (event) => {
        if (event.type === "sample") samples.push(event.sample);
        if (event.type === "done") resolve();
      });
      setTimeout(() => calls.stop(), 50);
    });
    await done;
    expect(samples).toHaveLength(3);
  });
});
