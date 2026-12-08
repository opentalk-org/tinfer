import type { PcmStore } from "./pcm-store";

/** Scheduling this far ahead of the clock leaves time to hand a piece over without delaying a seek. */
const LEAD = 0.03;

/**
 * Plays a store that may still be growing. Audio is scheduled in pieces as it arrives; when
 * playback catches up with a live stream it waits for more instead of stopping.
 */
export class Player {
  playing = false;
  volume = 1;
  /** True while the stream may still deliver audio. */
  live = false;
  private context: AudioContext | null = null;
  private gain: GainNode | null = null;
  private store: PcmStore | null = null;
  private unsubscribe: () => void = () => {};
  private sources: AudioBufferSourceNode[] = [];
  /** Samples handed to the audio clock so far. */
  private scheduled = 0;
  /** Clock time at which the scheduled audio ends. */
  private until = 0;
  /** Clock time and sample position where the current unbroken stretch began. */
  private anchor = { time: 0, sample: 0 };
  /** Position, in seconds, where playback rests while paused. */
  private rest = 0;
  private listeners = new Set<() => void>();

  subscribe(listener: () => void): () => void {
    this.listeners.add(listener);
    return () => this.listeners.delete(listener);
  }

  attach(store: PcmStore | null): void {
    if (store === this.store) return;
    this.halt();
    this.unsubscribe();
    this.store = store;
    this.rest = 0;
    this.playing = false;
    this.unsubscribe = store ? store.subscribe(() => this.pump()) : () => {};
    this.notify();
  }

  /** Seconds into the audio. Holds at the end of what has arrived while a stream is buffering. */
  get time(): number {
    if (!this.playing || !this.context || !this.store) return this.rest;
    const end = this.scheduled / this.store.sampleRate;
    return Math.max(0, Math.min(end, end - (this.until - this.context.currentTime)));
  }

  /** Whether playback is waiting for a live stream to deliver more audio. */
  get buffering(): boolean {
    return this.playing && this.live && !!this.context && this.context.currentTime >= this.until;
  }

  play(from?: number): void {
    if (!this.store) return;
    // The context runs at the audio's own rate: pieces are then never resampled one by
    // one, which would click at every seam, and each lands on an exact sample of the clock.
    if (this.context?.sampleRate !== this.store.sampleRate) {
      void this.context?.close();
      this.context = new AudioContext({ latencyHint: "interactive", sampleRate: this.store.sampleRate });
      this.gain = this.context.createGain();
      this.gain.connect(this.context.destination);
    }
    void this.context.resume();
    const ended = !this.live && this.rest >= this.store.duration - 0.01;
    this.start(from ?? (ended ? 0 : this.rest));
  }

  pause(): void {
    this.rest = this.time;
    this.halt();
    this.playing = false;
    this.notify();
  }

  toggle(): void {
    if (this.playing) this.pause();
    else this.play();
  }

  seek(seconds: number): void {
    const position = Math.max(0, Math.min(seconds, this.store?.duration ?? 0));
    if (this.playing) this.start(position);
    else this.rest = position;
    this.notify();
  }

  setVolume(volume: number): void {
    this.volume = volume;
    if (this.gain) this.gain.gain.value = volume;
    this.notify();
  }

  /** Stops waiting for more audio once the stream has ended. */
  settle(): void {
    this.live = false;
    this.pump();
  }

  private start(position: number): void {
    this.halt();
    this.playing = true;
    this.scheduled = Math.floor(position * this.store!.sampleRate);
    this.until = 0;
    this.pump();
    this.notify();
  }

  /** Hands newly arrived samples to the audio clock. */
  private pump(): void {
    const { store, context, gain } = this;
    if (!this.playing || !store || !context || !gain || context.sampleRate !== store.sampleRate) return;
    if (store.length > this.scheduled) {
      const piece = store.data.slice(this.scheduled);
      const buffer = context.createBuffer(1, piece.length, store.sampleRate);
      buffer.copyToChannel(piece, 0);
      const source = context.createBufferSource();
      source.buffer = buffer;
      source.connect(gain);
      // After an underrun the stretch starts over; otherwise the piece is placed by sample
      // count from the anchor, so rounding never opens a gap or an overlap between pieces.
      if (context.currentTime + LEAD > this.until) this.anchor = { time: context.currentTime + LEAD, sample: this.scheduled };
      const at = this.anchor.time + (this.scheduled - this.anchor.sample) / store.sampleRate;
      source.start(at);
      source.onended = () => this.ended(source);
      this.sources.push(source);
      this.scheduled = store.length;
      this.until = at + buffer.duration;
    }
    gain.gain.value = this.volume;
  }

  private ended(source: AudioBufferSourceNode): void {
    this.sources = this.sources.filter((candidate) => candidate !== source);
    if (this.sources.length > 0 || this.live || !this.playing) return;
    this.rest = this.store?.duration ?? 0;
    this.playing = false;
    this.notify();
  }

  private halt(): void {
    for (const source of this.sources) {
      source.onended = null;
      source.stop();
    }
    this.sources = [];
  }

  private notify(): void {
    for (const listener of this.listeners) listener();
  }
}

export const player = new Player();
