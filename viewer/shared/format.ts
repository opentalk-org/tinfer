import type { AudioFormatSpec } from "./protocol";

export type Encoding = "pcm" | "wav" | "ulaw" | "alaw" | "mp3" | "opus";

/** The audio a stream carries, however it was asked for. */
export interface StreamFormat {
  encoding: Encoding;
  sampleRate: number;
  /** Bits a second of a compressed encoding. */
  bitRateBps?: number;
  label: string;
}

/** Output formats of the HTTP and WebSocket endpoints, by their `output_format` id. */
export const WEB_FORMATS = [
  "pcm_24000",
  "pcm_16000",
  "pcm_22050",
  "pcm_44100",
  "pcm_48000",
  "pcm_8000",
  "wav_24000",
  "wav_44100",
  "mp3_44100_128",
  "mp3_44100_192",
  "mp3_44100_64",
  "mp3_22050_32",
  "opus_48000_64",
  "opus_48000_128",
  "ulaw_8000",
  "alaw_8000",
];

/** Reads an id such as `mp3_44100_128`. */
export function parseWebFormat(id: string): StreamFormat {
  const [encoding, rate, kbps] = id.split("_");
  return { encoding: encoding as Encoding, sampleRate: Number(rate), bitRateBps: kbps === undefined ? undefined : Number(kbps) * 1000, label: id };
}

/** The format a gRPC stream's Ready event resolved. */
export function grpcFormat(output: AudioFormatSpec): StreamFormat {
  const encoding = (output.container === "wav" ? "wav" : output.codec) as Encoding;
  return { encoding, sampleRate: output.sampleRateHz!, bitRateBps: output.bitRateBps, label: `${output.codec}/${output.container}` };
}

/** Whether samples are known the moment bytes arrive, without a codec in between. */
export function isLinear(format: StreamFormat): boolean {
  return format.encoding === "pcm" || format.encoding === "wav" || format.encoding === "ulaw" || format.encoding === "alaw";
}

const WAV_HEADER = 44;
const OGG_PAGE = 0x4f676753;
const OGG_HEADER = 27;

/** Tells how much audio a stream's bytes hold as they arrive, in any format the server sends,
 * without decoding them. It is the one place that knows a format's length: what plays a run,
 * what draws it and what simulates calls all ask it. */
export class Meter {
  /** Bytes of a WAV header still to pass before its samples. */
  private header: number;
  /** Samples of an Ogg stream seen so far, read from its page headers. */
  private granule = 0;
  /** The start of an Ogg page whose rest has not arrived. */
  private partial = new Uint8Array(0);

  constructor(private readonly format: StreamFormat) {
    this.header = format.encoding === "wav" ? WAV_HEADER : 0;
  }

  /** Milliseconds of audio these bytes add. */
  add(bytes: Uint8Array): number {
    const { encoding, sampleRate } = this.format;
    if (encoding === "opus") return this.pages(bytes);
    // MP3 here is constant bit rate, so its bytes are as even as PCM's.
    if (encoding === "mp3") return (bytes.length * 8000) / this.format.bitRateBps!;
    const skipped = Math.min(this.header, bytes.length);
    this.header -= skipped;
    const sample = encoding === "ulaw" || encoding === "alaw" ? 1 : 2;
    return ((bytes.length - skipped) / sample / sampleRate) * 1000;
  }

  /** The audio of the Ogg pages that are whole by now: a page's header tells the samples its
   * stream has up to its end, and bytes may arrive cut anywhere. */
  private pages(bytes: Uint8Array): number {
    const data = new Uint8Array(this.partial.length + bytes.length);
    data.set(this.partial);
    data.set(bytes, this.partial.length);
    const view = new DataView(data.buffer);
    const before = this.granule;
    let page = 0;
    while (page + OGG_HEADER <= data.length) {
      if (view.getUint32(page) !== OGG_PAGE) throw new Error("Ogg audio does not continue at a page");
      const segments = data[page + 26];
      if (page + OGG_HEADER + segments > data.length) break;
      const body = data.subarray(page + OGG_HEADER, page + OGG_HEADER + segments).reduce((sum, size) => sum + size, 0);
      if (page + OGG_HEADER + segments + body > data.length) break;
      // A page that ends no packet has no position: its granule is minus one.
      this.granule = Math.max(this.granule, Number(view.getBigInt64(page + 6, true)));
      page += OGG_HEADER + segments + body;
    }
    this.partial = data.slice(page);
    // Opus granules count 48 kHz samples whatever the encoder was fed.
    return (this.granule - before) / 48;
  }
}
