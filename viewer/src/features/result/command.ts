import type { RunSpec } from "../../../shared/protocol";

const quote = (text: string) => `'${text.replace(/'/g, `'\\''`)}'`;

const RPC = { unary: "Synthesize", stream: "SynthesizeStream", incremental: "SynthesizeIncremental" };
const PATHS = { full: "", stream: "/stream", timestamps: "/with-timestamps", "stream-timestamps": "/stream/with-timestamps" };

/** The request body exactly as it goes on the wire. */
export function payloadOf(spec: RunSpec): unknown {
  if (spec.transport === "grpc") return { config: spec.config, ssml: spec.ssml };
  if (spec.transport === "http") return spec.body;
  return spec.messages.map((message) => message.payload);
}

/** A shell command that sends the same request. */
export function commandOf(spec: RunSpec): string {
  const { host, grpcPort, httpPort, tls } = spec.endpoints;
  if (spec.transport === "grpc") {
    const body = JSON.stringify({ config: spec.config, ssml: spec.ssml });
    return `grpcurl ${tls ? "" : "-plaintext "}-proto speech.proto -d ${quote(body)} \\\n  ${host}:${grpcPort} speech.v1.SpeechService/${RPC[spec.method]}`;
  }
  const query = new URLSearchParams(spec.query).toString();
  const path = `/v1/text-to-speech/${encodeURIComponent(spec.voice)}`;
  if (spec.transport === "http") {
    const url = `${tls ? "https" : "http"}://${host}:${httpPort}${path}${PATHS[spec.endpoint]}?${query}`;
    return `curl -N ${quote(url)} \\\n  -H 'content-type: application/json' \\\n  -d ${quote(JSON.stringify(spec.body))}`;
  }
  return `websocat ${quote(`${tls ? "wss" : "ws"}://${host}:${httpPort}${path}/stream-input?${query}`)}`;
}
