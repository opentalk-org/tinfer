import type { HttpRunSpec } from "../shared/protocol";
import { httpBase } from "./rest";
import type { Run } from "./runs";

const PATHS = { full: "", stream: "/stream", timestamps: "/with-timestamps", "stream-timestamps": "/stream/with-timestamps" };

interface TimedRecord {
  audio_base64: string;
  alignment: { characters: string[]; character_start_times_seconds: number[]; character_end_times_seconds: number[] };
}

function timedRecord(run: Run, record: TimedRecord): void {
  run.emit({ type: "audio", bytes: new Uint8Array(Buffer.from(record.audio_base64, "base64")) });
  const { characters, character_start_times_seconds: starts, character_end_times_seconds: ends } = record.alignment;
  if (characters.length === 0) return;
  run.emit({
    type: "alignment",
    chars: characters,
    startMs: starts.map((seconds) => seconds * 1000),
    endMs: ends.map((seconds) => seconds * 1000),
  });
}

/** Error bodies are `{"detail": {"message"}}` or a list of field issues. */
function failure(text: string): string {
  try {
    const detail = (JSON.parse(text) as { detail: { message?: string } | { loc: string[]; msg: string }[] }).detail;
    if (Array.isArray(detail)) return detail.map((issue) => `${issue.loc.join(".")}: ${issue.msg}`).join("; ");
    return detail.message ?? text;
  } catch {
    return text;
  }
}

async function records(run: Run, body: ReadableStream<Uint8Array>): Promise<void> {
  const decoder = new TextDecoder();
  let buffered = "";
  for await (const piece of body) {
    buffered += decoder.decode(piece, { stream: true });
    const lines = buffered.split("\n");
    buffered = lines.pop() ?? "";
    for (const line of lines) if (line) timedRecord(run, JSON.parse(line) as TimedRecord);
  }
}

async function request(run: Run, spec: HttpRunSpec, signal: AbortSignal): Promise<void> {
  const query = new URLSearchParams(spec.query).toString();
  const path = `/v1/text-to-speech/${encodeURIComponent(spec.voice)}${PATHS[spec.endpoint]}`;
  run.emit({ type: "open", detail: `POST ${path}${query ? `?${query}` : ""}` });
  const body = JSON.stringify(spec.body);
  run.emit({ type: "sent", label: body, bytes: Buffer.byteLength(body), message: spec.body });
  const response = await fetch(`${httpBase(spec.endpoints, spec.endpoints.httpPort)}${path}?${query}`, {
    method: "POST",
    headers: { "content-type": "application/json" },
    body,
    signal,
  });
  if (!response.ok) return run.fail(`HTTP ${response.status}`, failure(await response.text()));
  run.emit({ type: "response", status: `${response.status} ${response.headers.get("content-type") ?? ""}` });
  if (spec.endpoint === "timestamps") timedRecord(run, (await response.json()) as TimedRecord);
  else if (spec.endpoint === "stream-timestamps") await records(run, response.body as ReadableStream<Uint8Array>);
  else for await (const piece of response.body as ReadableStream<Uint8Array>) run.emit({ type: "audio", bytes: piece });
  run.emit({ type: "end", cancelled: false, evidence: "transport", usage: null, metadata: null });
  run.close();
}

export function runHttp(run: Run, spec: HttpRunSpec): void {
  const abort = new AbortController();
  run.cancel = () => abort.abort();
  request(run, spec, abort.signal).catch((error: Error) => {
    if (abort.signal.aborted) {
      run.emit({ type: "end", cancelled: true, evidence: "", usage: null, metadata: null });
      return run.close();
    }
    run.fail("NETWORK", (error.cause as Error | undefined)?.message ?? error.message);
  });
}
