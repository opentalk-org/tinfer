// Microphone: 512-sample frames of 16-bit audio, the size the agent's voice activity model takes.
class Microphone extends AudioWorkletProcessor {
  constructor() {
    super();
    this.frame = new Int16Array(512);
    this.filled = 0;
  }

  process(inputs) {
    const samples = inputs[0][0];
    if (!samples) return true;
    for (const sample of samples) {
      this.frame[this.filled++] = Math.max(-1, Math.min(1, sample)) * 32767;
      if (this.filled === this.frame.length) {
        this.port.postMessage(this.frame.slice().buffer);
        this.filled = 0;
      }
    }
    return true;
  }
}

// Speaker: plays the reply as it arrives and reports how much of it was heard,
// so the agent knows what the caller missed when the reply is cut.
class Speaker extends AudioWorkletProcessor {
  constructor() {
    super();
    this.chunks = [];
    this.offset = 0;
    this.played = 0;
    this.port.onmessage = (event) => this.receive(event.data);
  }

  receive(message) {
    if (message === "reset") {
      this.chunks = [];
      this.offset = 0;
      this.played = 0;
    } else {
      this.chunks.push(new Float32Array(message));
    }
  }

  process(_, outputs) {
    const out = outputs[0][0];
    let written = 0;
    while (written < out.length && this.chunks.length > 0) {
      const chunk = this.chunks[0];
      const count = Math.min(out.length - written, chunk.length - this.offset);
      out.set(chunk.subarray(this.offset, this.offset + count), written);
      written += count;
      this.offset += count;
      if (this.offset === chunk.length) {
        this.chunks.shift();
        this.offset = 0;
      }
    }
    this.played += written;
    this.port.postMessage(this.played);
    return true;
  }
}

registerProcessor("microphone", Microphone);
registerProcessor("speaker", Speaker);
