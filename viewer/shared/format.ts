export type Encoding = "pcm" | "wav" | "ulaw" | "alaw" | "mp3" | "opus";

export interface StreamFormat {
  encoding: Encoding;
  sampleRate: number;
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
  const [encoding, rate] = id.split("_");
  return { encoding: encoding as Encoding, sampleRate: Number(rate), label: id };
}

/** Whether samples are known the moment bytes arrive, without a codec in between. */
export function isLinear(format: StreamFormat): boolean {
  return format.encoding === "pcm" || format.encoding === "wav" || format.encoding === "ulaw" || format.encoding === "alaw";
}

/** Bytes per sample for formats with a fixed size. */
export function bytesPerSample(format: StreamFormat): number {
  return format.encoding === "ulaw" || format.encoding === "alaw" ? 1 : 2;
}
