import path from "node:path";

import * as grpc from "@grpc/grpc-js";
import * as loader from "@grpc/proto-loader";

import type { Endpoints, Json, JsonObject } from "../shared/protocol";

/** A google.protobuf.Value as the proto loader represents it. */
interface WireValue {
  nullValue?: unknown;
  boolValue?: boolean;
  numberValue?: number;
  stringValue?: string;
  listValue?: { values?: WireValue[] };
  structValue?: WireStruct;
}

export interface WireStruct {
  fields?: Record<string, WireValue>;
}

export type SpeechClient = grpc.Client & Record<string, (...args: never[]) => unknown>;

const definition = loader.loadSync(path.join(__dirname, "speech.proto"), {
  keepCase: false,
  longs: Number,
  defaults: false,
  oneofs: true,
});
const speech = grpc.loadPackageDefinition(definition).speech as { v1: { SpeechService: grpc.ServiceClientConstructor } };
const clients = new Map<string, grpc.Client>();

/** The audio the server may send ahead of what the channel has read. With the library's
 * 64 kB the server waits a round trip for each window, which holds a stream on a slow link
 * to less than it plays. */
const FLOW_CONTROL_WINDOW = 32 * 1024 * 1024;

/** A channel to the server for `line`, kept open so calls after the first skip the handshake.
 * Line 0 is the studio's; every simulated call has its own, as real callers do not share a
 * connection, and on a shared one a new stream's first audio queues behind the others'. */
export function client(endpoints: Endpoints, line: number): grpc.Client {
  const key = `${endpoints.tls}/${endpoints.host}:${endpoints.grpcPort}/${line}`;
  const known = clients.get(key);
  if (known) return known;
  const credentials = endpoints.tls ? grpc.credentials.createSsl() : grpc.credentials.createInsecure();
  const created = new speech.v1.SpeechService(`${endpoints.host}:${endpoints.grpcPort}`, credentials, {
    "grpc.max_receive_message_length": 64 * 1024 * 1024,
    "grpc-node.flow_control_window": FLOW_CONTROL_WINDOW,
    // Without it the library gives channels with the same settings one shared connection.
    "grpc.use_local_subchannel_pool": 1,
  });
  clients.set(key, created);
  return created;
}

function toValue(json: Json): WireValue {
  if (json === null) return { nullValue: 0 };
  if (typeof json === "boolean") return { boolValue: json };
  if (typeof json === "number") return { numberValue: json };
  if (typeof json === "string") return { stringValue: json };
  if (Array.isArray(json)) return { listValue: { values: json.map(toValue) } };
  return { structValue: toStruct(json) };
}

export function toStruct(json: JsonObject): WireStruct {
  return { fields: Object.fromEntries(Object.entries(json).map(([key, value]) => [key, toValue(value)])) };
}

function fromValue(value: WireValue): Json {
  if (value.boolValue !== undefined) return value.boolValue;
  if (value.numberValue !== undefined) return value.numberValue;
  if (value.stringValue !== undefined) return value.stringValue;
  if (value.listValue !== undefined) return (value.listValue.values ?? []).map(fromValue);
  if (value.structValue !== undefined) return fromStruct(value.structValue);
  return null;
}

export function fromStruct(struct: WireStruct | undefined): JsonObject {
  return Object.fromEntries(Object.entries(struct?.fields ?? {}).map(([key, value]) => [key, fromValue(value)]));
}

/** Replaces the Struct fields of a decoded Config, so it reads as plain JSON. */
export function plainConfig(config: Record<string, unknown> | undefined): JsonObject {
  if (!config) return {};
  const plain = { ...config };
  if (config.extensions) plain.extensions = fromStruct(config.extensions as WireStruct);
  // The loader marks each optional field with a synthetic `_field` key naming its oneof.
  return JSON.parse(JSON.stringify(plain, (key, value: unknown) => (key.startsWith("_") ? undefined : value))) as JsonObject;
}
