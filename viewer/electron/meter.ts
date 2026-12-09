import type { AudioFormatSpec } from "../shared/protocol";

/** Tells how much audio a stream's bytes hold as they arrive, without decoding them. */
export class Meter {
  /** Samples of an Ogg stream seen so far, read from its page headers. */
  private granule = 0;

  private constructor(
    private readonly ogg: boolean,
    private readonly bytesPerSecond: number,
  ) {}

  static linear(bytesPerSecond: number): Meter {
    return new Meter(false, bytesPerSecond);
  }

  /** For the output format a gRPC stream's Ready event resolved. */
  static of(output: AudioFormatSpec): Meter {
    if (output.codec === "opus") return new Meter(true, 0);
    // MP3 here is constant bit rate, so its bytes are as even as PCM's.
    if (output.codec === "mp3") return Meter.linear(output.bitRateBps! / 8);
    return Meter.linear(output.sampleRateHz! * (output.codec === "pcm" ? 2 : 1));
  }

  /** Milliseconds of audio these bytes add. An Ogg event holds whole pages. */
  add(bytes: Uint8Array): number {
    if (!this.ogg) return (bytes.length / this.bytesPerSecond) * 1000;
    const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    const before = this.granule;
    for (let page = 0; page < bytes.length; ) {
      if (view.getUint32(page) !== 0x4f676753) throw new Error("Ogg audio event does not start at a page");
      const segments = bytes[page + 26];
      const body = bytes.subarray(page + 27, page + 27 + segments).reduce((sum, size) => sum + size, 0);
      this.granule = Math.max(this.granule, Number(view.getBigInt64(page + 6, true)));
      page += 27 + segments + body;
    }
    // Opus granules count 48 kHz samples whatever the encoder was fed.
    return (this.granule - before) / 48;
  }
}
