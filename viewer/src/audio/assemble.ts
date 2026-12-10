import { isLinear, type StreamFormat } from "../../shared/format";
import type { PcmStore } from "./pcm-store";

/** G.711 expansion of one byte to a linear sample in [-1, 1]. */
function companded(byte: number, law: "ulaw" | "alaw"): number {
  if (law === "ulaw") {
    const value = ~byte & 0xff;
    const magnitude = (((value & 0x0f) << 3) + 0x84) << ((value & 0x70) >> 4);
    return ((value & 0x80 ? 0x84 - magnitude : magnitude - 0x84) / 32768);
  }
  const value = byte ^ 0x55;
  const segment = (value & 0x70) >> 4;
  const base = ((value & 0x0f) << 4) + 8;
  const magnitude = segment === 0 ? base : (base + 0x100) << (segment - 1);
  return (value & 0x80 ? magnitude : -magnitude) / 32768;
}

/** Turns the bytes of a stream into samples in a store, whatever the encoding. */
export class Assembler {
  /** Bytes received so far. */
  received = 0;
  private parts: Uint8Array[] = [];
  /** A sample split across two chunks waits here for its second byte. */
  private carry: number | null = null;
  /** WAV bytes to skip before the samples start; unknown until the header is seen. */
  private header: number | null;
  private decoding = false;
  private stale = false;
  private timer: number | undefined;

  constructor(
    private readonly store: PcmStore,
    private readonly format: StreamFormat,
  ) {
    this.header = format.encoding === "wav" ? null : 0;
  }

  push(bytes: Uint8Array): void {
    this.received += bytes.length;
    if (this.format.encoding === "ulaw" || this.format.encoding === "alaw") {
      const law = this.format.encoding;
      this.store.append(Float32Array.from(bytes, (byte) => companded(byte, law)));
      return;
    }
    if (isLinear(this.format)) return this.linear(bytes);
    this.parts.push(bytes);
    this.stale = true;
    this.timer ??= window.setTimeout(() => void this.decode(), 280);
  }

  /** Decodes whatever a codec is still holding back. */
  async finish(): Promise<void> {
    window.clearTimeout(this.timer);
    this.timer = undefined;
    if (!isLinear(this.format)) await this.decode();
  }

  private linear(bytes: Uint8Array): void {
    let body = bytes;
    if (this.header === null) {
      this.parts.push(bytes);
      const all = join(this.parts);
      const data = find(all, "data");
      if (data === -1) return;
      this.parts = [];
      body = all.subarray(data + 8);
      this.header = 0;
    }
    const first = this.carry === null ? 0 : 1;
    const count = (body.length + first) >> 1;
    const samples = new Float32Array(count);
    const view = new DataView(body.buffer, body.byteOffset, body.byteLength);
    let offset = 0;
    if (this.carry !== null && body.length > 0) {
      samples[0] = (((body[0] << 8) | this.carry) << 16 >> 16) / 32768;
      offset = 1;
    }
    for (let index = first; index < count; index++, offset += 2) samples[index] = view.getInt16(offset, true) / 32768;
    this.carry = offset < body.length ? body[offset] : null;
    this.store.append(samples);
  }

  /** Decodes everything received so far. Runs one at a time; a newer request waits its turn. */
  private async decode(): Promise<void> {
    this.timer = undefined;
    if (this.decoding || !this.stale) return;
    this.decoding = true;
    this.stale = false;
    const context = new OfflineAudioContext(1, 1, 48000);
    try {
      const decoded = await context.decodeAudioData(join(this.parts).slice().buffer);
      this.store.replace(decoded.getChannelData(0), decoded.sampleRate);
    } catch {
      // A stream cut mid-frame does not decode yet; the next chunk completes it.
    }
    this.decoding = false;
    if (this.stale) await this.decode();
  }
}

function join(parts: Uint8Array[]): Uint8Array {
  const all = new Uint8Array(parts.reduce((total, part) => total + part.length, 0));
  let offset = 0;
  for (const part of parts) {
    all.set(part, offset);
    offset += part.length;
  }
  return all;
}

/** Position of a four-character RIFF chunk id, or -1. */
function find(bytes: Uint8Array, id: string): number {
  for (let index = 12; index + 8 <= bytes.length; index++) {
    if (bytes[index] === id.charCodeAt(0) && bytes[index + 1] === id.charCodeAt(1) && bytes[index + 2] === id.charCodeAt(2) && bytes[index + 3] === id.charCodeAt(3)) {
      return index;
    }
  }
  return -1;
}
