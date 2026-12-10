import { describe, expect, it } from "vitest";

import { grpcFormat, Meter, parseWebFormat } from "../shared/format";

/** An Ogg page whose stream has `granule` samples up to its end, with a body of `size` bytes. */
function page(granule: number, size: number): Uint8Array {
  const bytes = new Uint8Array(27 + 1 + size);
  const view = new DataView(bytes.buffer);
  view.setUint32(0, 0x4f676753);
  view.setBigInt64(6, BigInt(granule), true);
  bytes[26] = 1;
  bytes[27] = size;
  return bytes;
}

function metered(id: string, bytes: Uint8Array, piece: number): number {
  const meter = new Meter(parseWebFormat(id));
  let total = 0;
  for (let at = 0; at < bytes.length; at += piece) total += meter.add(bytes.subarray(at, at + piece));
  return total;
}

describe("the audio meter", () => {
  it("counts samples of the formats without a codec", () => {
    expect(metered("pcm_24000", new Uint8Array(48000), 999)).toBeCloseTo(1000);
    expect(metered("ulaw_8000", new Uint8Array(8000), 999)).toBeCloseTo(1000);
    expect(metered("alaw_8000", new Uint8Array(4000), 4000)).toBeCloseTo(500);
  });

  it("passes a WAV header however it arrives", () => {
    expect(metered("wav_24000", new Uint8Array(44 + 48000), 30)).toBeCloseTo(1000);
  });

  it("counts MP3 by its bit rate", () => {
    expect(metered("mp3_44100_128", new Uint8Array(16000), 777)).toBeCloseTo(1000);
  });

  it("reads Opus from Ogg pages cut anywhere", () => {
    const stream = new Uint8Array([...page(0, 19), ...page(48000, 200), ...page(96000, 120)]);
    for (const piece of [1, 13, 100, stream.length]) expect(metered("opus_48000_64", stream, piece)).toBeCloseTo(2000);
  });

  it("knows a gRPC stream's format from its resolved output", () => {
    expect(grpcFormat({ codec: "mp3", container: "mp3", sampleRateHz: 44100, bitRateBps: 128000 })).toMatchObject({ encoding: "mp3", sampleRate: 44100, bitRateBps: 128000 });
    expect(grpcFormat({ codec: "pcm", container: "wav", sampleRateHz: 24000 }).encoding).toBe("wav");
  });
});
