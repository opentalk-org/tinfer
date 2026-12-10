import type { SocketRunSpec } from "../shared/protocol";
import { wait, type Run } from "./runs";

interface SocketReply {
  audio?: string;
  isFinal?: boolean;
  error?: string;
  alignment?: { chars: string[]; charStartTimesMs: number[]; charDurationsMs: number[] };
}

function reply(run: Run, message: SocketReply): void {
  if (message.error) return run.emit({ type: "error", code: "POLICY", message: message.error });
  if (message.audio) run.emit({ type: "audio", bytes: new Uint8Array(Buffer.from(message.audio, "base64")) });
  if (message.alignment && message.alignment.chars.length > 0) {
    const { chars, charStartTimesMs: startMs, charDurationsMs } = message.alignment;
    run.emit({ type: "alignment", chars, startMs, endMs: startMs.map((start, index) => start + charDurationsMs[index]) });
  }
  if (message.isFinal) run.emit({ type: "end", cancelled: false, evidence: "transport", usage: null, metadata: null });
}

async function send(run: Run, socket: WebSocket, spec: SocketRunSpec, signal: AbortSignal): Promise<void> {
  for (const message of spec.messages) {
    await wait(message.delayMs, signal);
    const text = JSON.stringify(message.payload);
    socket.send(text);
    run.emit({ type: "sent", label: text, bytes: Buffer.byteLength(text), message: message.payload });
  }
}

export function runSocket(run: Run, spec: SocketRunSpec): void {
  const query = new URLSearchParams(spec.query).toString();
  const path = `/v1/text-to-speech/${encodeURIComponent(spec.voice)}/stream-input`;
  const scheme = spec.endpoints.tls ? "wss" : "ws";
  const socket = new WebSocket(`${scheme}://${spec.endpoints.host}:${spec.endpoints.httpPort}${path}?${query}`);
  const abort = new AbortController();
  let opened = false;
  run.emit({ type: "open", detail: `WS ${path}${query ? `?${query}` : ""}` });
  run.cancel = () => {
    abort.abort();
    socket.close();
    run.emit({ type: "end", cancelled: true, evidence: "", usage: null, metadata: null });
  };
  socket.addEventListener("open", () => {
    opened = true;
    send(run, socket, spec, abort.signal).catch(() => {});
  });
  socket.addEventListener("message", (event) => reply(run, JSON.parse(String(event.data)) as SocketReply));
  socket.addEventListener("close", (event) => {
    abort.abort();
    if (!opened) run.emit({ type: "error", code: "NETWORK", message: "the server refused the WebSocket upgrade" });
    else if (event.code !== 1000 && event.code !== 1005) run.emit({ type: "error", code: `CLOSE ${event.code}`, message: event.reason || "closed" });
    run.close();
  });
}
