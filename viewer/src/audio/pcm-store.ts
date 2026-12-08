/** Samples summarised per bucket, so a waveform of any length draws in constant time per pixel. */
const BUCKET = 128;

/**
 * The decoded audio of one run: mono float samples that grow as chunks arrive, with a
 * min/max summary kept alongside for drawing.
 */
export class PcmStore {
  sampleRate: number;
  length = 0;
  /** Increases on every change, so views know when to redraw. */
  version = 0;
  private samples = new Float32Array(1 << 16);
  private low = new Float32Array(1 << 10);
  private high = new Float32Array(1 << 10);
  private listeners = new Set<() => void>();

  constructor(sampleRate: number) {
    this.sampleRate = sampleRate;
  }

  get duration(): number {
    return this.length / this.sampleRate;
  }

  get data(): Float32Array {
    return this.samples.subarray(0, this.length);
  }

  subscribe(listener: () => void): () => void {
    this.listeners.add(listener);
    return () => this.listeners.delete(listener);
  }

  append(chunk: Float32Array): void {
    this.reserve(this.length + chunk.length);
    this.samples.set(chunk, this.length);
    const from = this.length;
    this.length += chunk.length;
    this.summarise(from);
    this.changed();
  }

  /** Swaps in a fresh decode of the whole stream; compressed audio is decoded again as it grows. */
  replace(samples: Float32Array, sampleRate: number): void {
    this.sampleRate = sampleRate;
    this.reserve(samples.length);
    this.samples.set(samples);
    this.length = samples.length;
    this.summarise(0);
    this.changed();
  }

  /** The lowest and highest sample between two sample positions. */
  range(from: number, to: number): [number, number] {
    const start = Math.max(0, Math.floor(from));
    const end = Math.min(this.length, Math.max(start + 1, Math.ceil(to)));
    let low = 1;
    let high = -1;
    if (end - start < BUCKET * 2) {
      for (let index = start; index < end; index++) {
        const sample = this.samples[index];
        if (sample < low) low = sample;
        if (sample > high) high = sample;
      }
      return [low, high];
    }
    for (let bucket = Math.floor(start / BUCKET); bucket * BUCKET < end; bucket++) {
      if (this.low[bucket] < low) low = this.low[bucket];
      if (this.high[bucket] > high) high = this.high[bucket];
    }
    return [low, high];
  }

  private reserve(length: number): void {
    if (length > this.samples.length) {
      const grown = new Float32Array(Math.max(length, this.samples.length * 2));
      grown.set(this.samples.subarray(0, this.length));
      this.samples = grown;
    }
    const buckets = Math.ceil(length / BUCKET);
    if (buckets > this.low.length) {
      const size = Math.max(buckets, this.low.length * 2);
      const low = new Float32Array(size);
      const high = new Float32Array(size);
      low.set(this.low);
      high.set(this.high);
      this.low = low;
      this.high = high;
    }
  }

  /** Recomputes the summary from the bucket holding sample `from` to the end. */
  private summarise(from: number): void {
    for (let bucket = Math.floor(from / BUCKET); bucket * BUCKET < this.length; bucket++) {
      let low = 1;
      let high = -1;
      const end = Math.min(this.length, (bucket + 1) * BUCKET);
      for (let index = bucket * BUCKET; index < end; index++) {
        const sample = this.samples[index];
        if (sample < low) low = sample;
        if (sample > high) high = sample;
      }
      this.low[bucket] = low;
      this.high[bucket] = high;
    }
  }

  private changed(): void {
    this.version++;
    for (const listener of this.listeners) listener();
  }
}
