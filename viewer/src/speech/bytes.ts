/**
 * Maps UTF-8 byte offsets, which the server reports, onto UTF-16 string indices, which the
 * editor uses.
 */
export class ByteMap {
  /** `offsets[i]` is the byte offset of string index `i`. */
  private readonly offsets: Uint32Array;

  constructor(text: string) {
    this.offsets = new Uint32Array(text.length + 1);
    let bytes = 0;
    for (let index = 0; index < text.length; index++) {
      this.offsets[index] = bytes;
      const code = text.charCodeAt(index);
      // A surrogate pair is one 4-byte character; its bytes are counted on the high half.
      if (code < 0x80) bytes += 1;
      else if (code < 0x800) bytes += 2;
      else if (code >= 0xd800 && code < 0xdc00) bytes += 4;
      else if (code >= 0xdc00 && code < 0xe000) bytes += 0;
      else bytes += 3;
    }
    this.offsets[text.length] = bytes;
  }

  get byteLength(): number {
    return this.offsets[this.offsets.length - 1];
  }

  /** The byte offset of a string index. */
  byte(index: number): number {
    return this.offsets[index];
  }

  /** The string index at a byte offset: the last index that starts at or before it. */
  index(byte: number): number {
    let low = 0;
    let high = this.offsets.length - 1;
    while (low < high) {
      const middle = (low + high + 1) >> 1;
      if (this.offsets[middle] <= byte) low = middle;
      else high = middle - 1;
    }
    return low;
  }
}

export function byteLength(text: string): number {
  return new TextEncoder().encode(text).length;
}
