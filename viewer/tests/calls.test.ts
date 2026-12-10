import { streamSample } from "../electron/server-log";
import { describe, expect, it } from "vitest";

import type { CallEvent, CallPlan, CallSample, RunSpec } from "../shared/protocol";
import { Calls, spread } from "../electron/calls";
import type { Run } from "../electron/runs";

const PCM = { encoding: "pcm" as const, sampleRate: 24000, label: "pcm_24000" };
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
  const whole = { calls: 2, seconds: 0.5, callerShare: 0.5, callerSpread: 0, staggerMs: 0, format: PCM, script: [[{ chars: 5, spec: SPEC }], [{ chars: 9, spec: SPEC }]], serverLog: "", ...plan };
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

  it("varies the caller's time around its share", () => {
    const factors = Array.from({ length: 20000 }, () => spread(0.8));
    const mean = factors.reduce((sum, factor) => sum + factor, 0) / factors.length;
    const median = factors.sort((left, right) => left - right)[10000];
    expect(mean).toBeGreaterThan(0.94);
    expect(mean).toBeLessThan(1.06);
    expect(median).toBeLessThan(0.8);
    expect(spread(0)).toBe(1);
  });

  it("stops when told to", async () => {
    const samples: CallSample[] = [];
    const done = new Promise<void>((resolve) => {
      const calls = new Calls({ calls: 3, seconds: 60, callerShare: 0.5, callerSpread: 0, staggerMs: 0, format: PCM, script: [[{ chars: 5, spec: SPEC }]], serverLog: "" }, answer, (event) => {
        if (event.type === "sample") samples.push(event.sample);
        if (event.type === "done") resolve();
      });
      setTimeout(() => calls.stop(), 50);
    });
    await done;
    expect(samples).toHaveLength(3);
  });
});

it("a stream line of the server's log is a sample of when the stream began", () => {
  const record = {
    timestamp: "2026-12-10T15:45:00.154000Z",
    level: "INFO",
    message: "Stream finished",
    "tts.stream": 1,
    "tts.text_bytes": 236,
    "tts.wait_ms": 4,
    "tts.first_audio_ms": 209,
    "tts.total_ms": 612,
    "tts.audio_s": 14.6,
    "tts.stalled_ms": 0,
    "tts.outcome": "done",
  };
  expect(streamSample(JSON.stringify(record))).toEqual({ call: -1, step: -1, at: 56_700_154 - 612 - 4, chars: 236, firstMs: 209, totalMs: 612, audioMs: 14_600, stallMs: 0, error: null });
  const { "tts.first_audio_ms": _first, ...cut } = { ...record, "tts.outcome": "Cancelled" };
  expect(streamSample(JSON.stringify(cut))).toMatchObject({ firstMs: null, error: "Cancelled" });
  expect(streamSample(JSON.stringify({ ...record, message: "Take finished" }))).toBeNull();
  expect(streamSample("warning: Git tree is dirty")).toBeNull();
});
