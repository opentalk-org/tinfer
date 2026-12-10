import * as grpc from "@grpc/grpc-js";

import type { Annotation, Capabilities, Endpoints, Feature, GrpcConfig, GrpcRunSpec, Json } from "../shared/protocol";
import { client, fromStruct, plainConfig, toStruct, type WireStruct } from "./proto";
import { wait, type Run } from "./runs";

type Wire = Record<string, unknown>;
type Done = (error: grpc.ServiceError | null, reply: Wire) => void;

/** The generated client has one method per RPC; each call site states the shape it uses. */
function method<T>(endpoints: Endpoints, line: number, name: string): T {
  const target = client(endpoints, line) as unknown as Record<string, (...args: unknown[]) => unknown>;
  return target[name].bind(target) as T;
}

/** The Config message for the wire: its free-form extensions become a protobuf Struct. */
function wireConfig(config: GrpcConfig): Wire {
  const { extensions, ...rest } = config;
  return extensions ? { ...rest, extensions: toStruct(extensions) } : rest;
}

function features(items: unknown): Feature[] {
  return ((items as Wire[] | undefined) ?? []).map((item) => ({
    id: String(item.id ?? ""),
    implementation: String(item.implementation ?? ""),
    detail: String(item.detail ?? ""),
  }));
}

function annotations(message: Wire | undefined): Annotation[] {
  return ((message?.items as Wire[] | undefined) ?? []).map((item) => ({
    kind: String(item.kind ?? ""),
    value: String(item.value ?? ""),
    startUs: item.startUs as number | undefined,
    endUs: item.endUs as number | undefined,
    sources: ((item.sources as Wire[] | undefined) ?? []).map((source) => ({
      start: Number(source.startUtf8 ?? 0),
      end: Number(source.endUtf8 ?? 0),
      xmlId: source.xmlId as string | undefined,
    })),
    provenance: String(item.provenance ?? ""),
    timeOrigin: String(item.timeOrigin ?? ""),
  }));
}

function ready(run: Run, message: Wire): void {
  run.emit({
    type: "ready",
    config: plainConfig(message.effectiveConfig as Wire | undefined),
    applied: features(message.applied),
    generationId: String(message.generationId ?? ""),
  });
}

function end(run: Run, message: Wire): void {
  run.emit({
    type: "end",
    cancelled: Boolean(message.cancelled),
    durationUs: message.durationUs as number | undefined,
    evidence: String(message.completionEvidence ?? ""),
    usage: fromStruct(message.usage as WireStruct | undefined) as Json,
    metadata: fromStruct(message.metadata as WireStruct | undefined) as Json,
  });
}

function output(run: Run, message: Wire): void {
  if (message.ready) ready(run, message.ready as Wire);
  else if (message.audio) run.emit({ type: "audio", bytes: new Uint8Array(message.audio as Buffer) });
  else if (message.annotations) run.emit({ type: "annotations", items: annotations(message.annotations as Wire) });
  else if (message.flushed !== undefined) run.emit({ type: "flushed", sequence: Number(message.flushed) });
  else if (message.end) end(run, message.end as Wire);
  else if (message.applied) run.emit({ type: "applied", feature: features([message.applied])[0] });
}

/** Status messages arrive percent-encoded; the client leaves them so when a sequence is not valid on its own. */
function readable(error: grpc.ServiceError): string {
  const text = error.details || error.message;
  return text.replace(/(%[0-9A-Fa-f]{2})+/g, (encoded) => Buffer.from(encoded.replace(/%/g, ""), "hex").toString("utf8"));
}

function fail(run: Run, error: grpc.ServiceError): void {
  run.fail(grpc.status[error.code] ?? "UNKNOWN", readable(error));
}

function listen(run: Run, stream: grpc.ClientReadableStream<Wire>): void {
  stream.on("data", (message: Wire) => output(run, message));
  stream.on("error", (error: grpc.ServiceError) => fail(run, error));
  stream.on("end", () => run.close());
}

function unary(run: Run, spec: GrpcRunSpec): void {
  const request = { config: wireConfig(spec.config), ssml: spec.ssml };
  const synthesize = method<(request: Wire, done: Done) => grpc.ClientUnaryCall>(spec.endpoints, run.line, "Synthesize");
  const pending = synthesize(request, (error, reply) => {
    if (error) return fail(run, error);
    if (reply.ready) ready(run, reply.ready as Wire);
    if (reply.audio) run.emit({ type: "audio", bytes: new Uint8Array(reply.audio as Buffer) });
    if (reply.annotations) run.emit({ type: "annotations", items: annotations(reply.annotations as Wire) });
    if (reply.end) end(run, reply.end as Wire);
    run.close();
  });
  run.cancel = () => pending.cancel();
}

async function incremental(run: Run, spec: GrpcRunSpec): Promise<void> {
  const stream = method<() => grpc.ClientDuplexStream<Wire, Wire>>(spec.endpoints, run.line, "SynthesizeIncremental")();
  const abort = new AbortController();
  let sequence = 1;
  let ended = false;
  run.cancel = () => {
    abort.abort();
    // Once its input has ended the stream takes no cancel message: the call itself is dropped.
    if (ended) return stream.cancel();
    stream.write({ sequence: sequence++, cancel: {} });
    stream.end();
    ended = true;
  };
  listen(run, stream);
  stream.write({ sequence: sequence++, config: wireConfig(spec.config) });
  run.emit({ type: "sent", label: "config", bytes: 0 });
  for (const step of spec.steps) {
    await wait(step.delayMs, abort.signal);
    const bytes = Buffer.byteLength(step.text);
    if (step.kind === "chunk") stream.write({ sequence: sequence++, ssmlChunk: step.text });
    else stream.write({ sequence: sequence++, flush: {} });
    run.emit({ type: "sent", label: step.kind === "chunk" ? step.text : "flush", bytes });
  }
  stream.write({ sequence: sequence++, finish: {} });
  run.emit({ type: "sent", label: "finish", bytes: 0 });
  stream.end();
  ended = true;
}

export function runGrpc(run: Run, spec: GrpcRunSpec): void {
  run.emit({ type: "open", detail: `speech.v1.SpeechService/${METHODS[spec.method]}` });
  if (spec.method === "unary") return unary(run, spec);
  if (spec.method === "incremental") {
    incremental(run, spec).catch((error: Error) => error.message === "cancelled" || run.fail("CLIENT", error.message));
    return;
  }
  const request = { config: wireConfig(spec.config), ssml: spec.ssml };
  const stream = method<(request: Wire) => grpc.ClientReadableStream<Wire>>(spec.endpoints, run.line, "SynthesizeStream")(request);
  run.cancel = () => stream.cancel();
  listen(run, stream);
}

const METHODS = { unary: "Synthesize", stream: "SynthesizeStream", incremental: "SynthesizeIncremental" };

export function capabilities(endpoints: Endpoints, config: GrpcConfig): Promise<Capabilities> {
  return new Promise((resolve, reject) => {
    const describe = method<(request: Wire, options: grpc.CallOptions, done: Done) => void>(endpoints, 0, "GetCapabilities");
    describe(wireConfig(config), { deadline: Date.now() + 5000 }, (error, reply) => {
      if (error) return reject(new Error(readable(error)));
      resolve({
        revision: String(reply.revision ?? ""),
        features: features(reply.features),
        constraints: fromStruct(reply.constraints as WireStruct | undefined),
      });
    });
  });
}

/** Whether the gRPC port answers, and how fast. */
export function reach(endpoints: Endpoints): Promise<void> {
  return new Promise((resolve, reject) => {
    client(endpoints, 0).waitForReady(Date.now() + 2500, (error) => (error ? reject(new Error("no gRPC server answered")) : resolve()));
  });
}
