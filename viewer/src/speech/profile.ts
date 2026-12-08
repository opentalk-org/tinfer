import type { Capabilities } from "../../shared/protocol";
import { ELEMENTS, GLOBAL_ATTRIBUTES, type AttributeSpec, type ElementSpec } from "./elements";

/** The JSON Schema keywords the manifest describes an attribute value with. */
export interface ValueSchema {
  const?: string;
  enum?: string[];
  pattern?: string;
  feature?: string;
}

interface ManifestElement {
  element: string;
  attributes: Record<string, ValueSchema>;
  required_attributes: string[];
  any_of_attributes: string[];
  content: "mixed" | "text" | "empty";
  feature: string;
}

export interface Attribute extends AttributeSpec {
  /** How the model takes its value; absent when the model does not take the attribute. */
  schema?: ValueSchema;
  required: boolean;
}

export interface Element extends Omit<ElementSpec, "attributes"> {
  /** Whether the model's manifest has the element; unknown before it is fetched. */
  listed: boolean;
  content: "mixed" | "text" | "empty";
  attributes: Attribute[];
  /** At least one of these attributes must be present. */
  anyOf: string[];
}

const PREFIXES: Record<string, string> = {
  "http://www.w3.org/2001/10/synthesis": "",
  "urn:speech:tts:1": "tts:",
  "http://www.w3.org/XML/1998/namespace": "xml:",
};

/** A manifest name, `{namespace}local` or a bare attribute, as it is written in a document. */
function written(name: string): string {
  const match = /^\{(.*)\}(.*)$/.exec(name);
  return match ? `${PREFIXES[match[1]] ?? ""}${match[2]}` : name;
}

function merged(spec: ElementSpec, listed?: ManifestElement): Element {
  const schemas = new Map(Object.entries(listed?.attributes ?? {}).map(([name, schema]) => [written(name), schema]));
  const required = new Set((listed?.required_attributes ?? []).map(written));
  const described = new Set([...spec.attributes, ...GLOBAL_ATTRIBUTES].map((attribute) => attribute.name));
  const extra = [...schemas.keys()].filter((name) => !described.has(name)).map((name) => ({ name, doc: "" }));
  return {
    ...spec,
    listed: listed !== undefined,
    content: listed?.content ?? "mixed",
    anyOf: (listed?.any_of_attributes ?? []).map(written),
    attributes: [...spec.attributes, ...extra].map((attribute) => ({ ...attribute, schema: schemas.get(attribute.name), required: required.has(attribute.name) })),
  };
}

const built = new WeakMap<Capabilities, Map<string, Element>>();
const offline = new Map(ELEMENTS.map((spec) => [spec.name, merged(spec)]));

/** Every element by name: what the manifest says each accepts, with the viewer's words for
 * it. An element the manifest has and the viewer has no words for is listed under its name. */
export function profile(capabilities: Capabilities | null): Map<string, Element> {
  if (!capabilities) return offline;
  const known = built.get(capabilities);
  if (known) return known;
  const manifest = new Map(((capabilities.constraints.ssml ?? []) as unknown as ManifestElement[]).map((element) => [written(element.element), element]));
  const described = ELEMENTS.map((spec) => merged(spec, manifest.get(spec.name)));
  const names = new Set(ELEMENTS.map((spec) => spec.name));
  const extra = [...manifest.entries()]
    .filter(([name]) => !names.has(name))
    .map(([name, element]) => {
      const snippet = element.content === "empty" ? `<${name}/>` : `<${name}>$1</${name}>`;
      return merged({ name, group: "Provider", feature: element.feature, title: name, doc: "", attributes: [], snippet }, element);
    });
  const elements = new Map([...described, ...extra].map((element) => [element.name, element]));
  built.set(capabilities, elements);
  return elements;
}

/** Why `value` is not one the schema takes, or null when it is. `also` are further values to accept. */
export function mismatch(schema: ValueSchema, value: string, also: string[]): "listed" | "format" | null {
  const listed = schema.enum ?? (schema.const === undefined ? undefined : [schema.const]);
  if (listed) return listed.includes(value) || also.includes(value) ? null : "listed";
  return schema.pattern === undefined || new RegExp(schema.pattern).test(value) ? null : "format";
}

/** The values to offer for an attribute: the model's list and the speakers, else the examples. */
export function offered(attribute: Attribute, speakers: string[]): string[] {
  const listed = attribute.schema?.enum ?? (attribute.schema?.const === undefined ? undefined : [attribute.schema.const]);
  const aliases = attribute.speakers ? speakers : [];
  return listed ? [...aliases, ...listed] : [...aliases, ...(attribute.values ?? [])];
}
