import type { AdminResult, Catalog, Endpoints, Instance, ModelConfig, Probe, ProbeResult } from "../shared/protocol";
import { reach } from "./grpc-run";

export function httpBase(endpoints: Endpoints, port: number): string {
  return `${endpoints.tls ? "https" : "http"}://${endpoints.host}:${port}`;
}

async function timed(check: () => Promise<string>): Promise<ProbeResult> {
  const started = performance.now();
  try {
    const detail = await check();
    return { ok: true, ms: performance.now() - started, detail };
  } catch (error) {
    return { ok: false, ms: performance.now() - started, detail: reason(error) };
  }
}

/** Node reports a refused connection as a bare "fetch failed" with the cause underneath. */
function reason(error: unknown): string {
  const cause = (error as { cause?: { code?: string; message?: string } }).cause;
  return cause?.code ?? cause?.message ?? (error as Error).message;
}

async function json(url: string): Promise<{ status: number; body: unknown }> {
  const response = await fetch(url, { signal: AbortSignal.timeout(2500) });
  return { status: response.status, body: await response.json() };
}

export async function probe(endpoints: Endpoints): Promise<Probe> {
  const [grpc, http, admin] = await Promise.all([
    timed(async () => {
      await reach(endpoints);
      return "speech.v1 answering";
    }),
    timed(async () => {
      const { body } = await json(`${httpBase(endpoints, endpoints.httpPort)}/health`);
      return String((body as { status: string }).status);
    }),
    timed(async () => {
      const { body } = await json(`${httpBase(endpoints, endpoints.adminPort)}/admin/models`);
      return `${(body as unknown[]).length} instances`;
    }),
  ]);
  return { grpc, http, admin };
}

interface WireModel {
  model_id: string;
  languages: { language_id: string }[];
  default_language: string;
}

export async function catalog(endpoints: Endpoints): Promise<Catalog> {
  const base = httpBase(endpoints, endpoints.httpPort);
  const [models, voices] = await Promise.all([json(`${base}/v1/models`), json(`${base}/v1/voices`)]);
  return {
    models: (models.body as WireModel[]).map((model) => ({
      id: model.model_id,
      languages: model.languages.map((language) => language.language_id),
      defaultLanguage: model.default_language,
    })),
    voices: (voices.body as { voices: { voice_id: string; model_id: string }[] }).voices.map((voice) => ({
      id: voice.voice_id,
      model: voice.model_id,
    })),
  };
}

/** Calls the admin port; a `Uint8Array` body goes as it is, anything else as JSON. */
async function admin<T>(endpoints: Endpoints, path: string, method: string, body?: unknown): Promise<AdminResult<T>> {
  try {
    const raw = body instanceof Uint8Array;
    const response = await fetch(`${httpBase(endpoints, endpoints.adminPort)}${path}`, {
      method,
      headers: body === undefined ? undefined : { "content-type": raw ? "application/octet-stream" : "application/json" },
      body: body === undefined ? undefined : raw ? Buffer.from(body) : JSON.stringify(body),
    });
    const text = await response.text();
    if (!response.ok) return { ok: false, status: response.status, error: failure(text) };
    return { ok: true, status: response.status, value: (text ? JSON.parse(text) : null) as T };
  } catch (error) {
    return { ok: false, status: 0, error: reason(error) };
  }
}

/** Admin errors arrive as `{"detail": {"message"}}`; a rejected body arrives as plain text. */
function failure(text: string): string {
  try {
    return (JSON.parse(text) as { detail: { message: string } }).detail.message;
  } catch {
    return text;
  }
}

export function instances(endpoints: Endpoints): Promise<AdminResult<Instance[]>> {
  return admin(endpoints, "/admin/models", "GET");
}

export function loadModel(endpoints: Endpoints, config: ModelConfig): Promise<AdminResult<Instance[]>> {
  return admin(endpoints, "/admin/models", "POST", config);
}

export function reloadModel(endpoints: Endpoints, config: ModelConfig, drainMs: number): Promise<AdminResult<Instance[]>> {
  return admin(endpoints, `/admin/models/${encodeURIComponent(config.id)}/reload?drain_timeout_ms=${drainMs}`, "POST", config);
}

export function unloadModel(endpoints: Endpoints, id: string, drainMs: number): Promise<AdminResult<null>> {
  return admin(endpoints, `/admin/models/${encodeURIComponent(id)}?drain_timeout_ms=${drainMs}`, "DELETE");
}

export function addVoice(endpoints: Endpoints, model: string, voice: string, text: string, audio: Uint8Array): Promise<AdminResult<null>> {
  const query = text ? `?text=${encodeURIComponent(text)}` : "";
  return admin(endpoints, `/admin/models/${encodeURIComponent(model)}/voices/${encodeURIComponent(voice)}${query}`, "POST", audio);
}

/** Uploads a variant of a model: a file of weights of the model's own kind. */
export function addVariant(endpoints: Endpoints, model: string, variant: string, weights: Uint8Array): Promise<AdminResult<null>> {
  return admin(endpoints, `/admin/models/${encodeURIComponent(model)}/variants/${encodeURIComponent(variant)}`, "POST", weights);
}

export function removeVariant(endpoints: Endpoints, model: string, variant: string): Promise<AdminResult<null>> {
  return admin(endpoints, `/admin/models/${encodeURIComponent(model)}/variants/${encodeURIComponent(variant)}`, "DELETE");
}

export function removeVoice(endpoints: Endpoints, model: string, voice: string): Promise<AdminResult<null>> {
  return admin(endpoints, `/admin/models/${encodeURIComponent(model)}/voices/${encodeURIComponent(voice)}`, "DELETE");
}
