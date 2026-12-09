import type { CallSample } from "../../../shared/protocol";

/** The value a `share` of the sorted `values` do not exceed; null when there are none. */
export function quantile(values: number[], share: number): number | null {
  if (values.length === 0) return null;
  return values[Math.min(values.length - 1, Math.floor(share * values.length))];
}

function firsts(samples: CallSample[]): number[] {
  return samples.flatMap((sample) => (sample.firstMs === null ? [] : [sample.firstMs])).sort((left, right) => left - right);
}

export interface Summary {
  requests: number;
  errors: number;
  /** Requests whose audio came slower than it plays. */
  stalled: number;
  p50: number | null;
  p95: number | null;
  max: number | null;
}

export function summary(samples: CallSample[]): Summary {
  const sorted = firsts(samples);
  return {
    requests: samples.length,
    errors: samples.filter((sample) => sample.error !== null).length,
    stalled: samples.filter((sample) => sample.stallMs > 0).length,
    p50: quantile(sorted, 0.5),
    p95: quantile(sorted, 0.95),
    max: sorted[sorted.length - 1] ?? null,
  };
}

export interface Bucket extends Summary {
  /** Seconds from the start to the bucket's start. */
  at: number;
  /** Requests started per second. */
  rate: number;
}

/** The samples by when their request started, in buckets of `width` seconds. */
export function buckets(samples: CallSample[], width: number): Bucket[] {
  const groups = new Map<number, CallSample[]>();
  for (const sample of samples) {
    const index = Math.floor(sample.at / 1000 / width);
    groups.set(index, [...(groups.get(index) ?? []), sample]);
  }
  return [...groups.entries()].sort((left, right) => left[0] - right[0]).map(([index, group]) => ({ at: index * width, rate: group.length / width, ...summary(group) }));
}
