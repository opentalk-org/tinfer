import type { Capabilities } from "../../shared/protocol";
import { ELEMENT_BY_NAME, GLOBAL_ATTRIBUTES, type AttributeSpec, type ElementSpec } from "./elements";
import { supportOf } from "./features";
import { scan, type AttributeToken, type TagToken } from "./scan";

export interface LintContext {
  capabilities: Capabilities | null;
  model: string;
  /** Names a `voice` element accepts: speaker aliases and qualified voice ids. */
  voices: string[];
  speakers: string[];
  languages: string[];
}

const NAMESPACES: Record<string, string> = {
  "http://www.w3.org/2001/10/synthesis": "",
  "urn:speech:tts:1": "tts:",
  "http://www.w3.org/XML/1998/namespace": "xml:",
};

/** A manifest name, `{namespace}local` or a bare attribute, as it is written in a document. */
function written(name: string): string {
  const match = /^\{(.*)\}(.*)$/.exec(name);
  return match ? `${NAMESPACES[match[1]] ?? ""}${match[2]}` : name;
}

interface ElementConstraint {
  element: string;
  attributes: Record<string, { enum?: string[] }>;
}

/** The values the model's capability manifest lists for an attribute of an element, if it lists any. */
export function listedValues(capabilities: Capabilities | null, element: string, attribute: string): string[] | undefined {
  const elements = (capabilities?.constraints.ssml ?? []) as unknown as ElementConstraint[];
  const attributes = elements.find((constraint) => written(constraint.element) === element)?.attributes ?? {};
  return Object.entries(attributes).find(([name]) => written(name) === attribute)?.[1].enum;
}

export interface Problem {
  from: number;
  to: number;
  severity: "error" | "warning";
  message: string;
  /** Set when the problem is a feature the model cannot render. */
  feature?: string;
}

export interface LintResult {
  problems: Problem[];
  /** Feature ids the document uses, in order of first use. */
  used: string[];
}

/** A model language without a region serves every region of it; matching ignores case. */
export function languageSupported(languages: string[], tag: string): boolean {
  const wanted = tag.toLowerCase();
  const primary = wanted.split("-")[0];
  return languages.some((language) => language.toLowerCase() === wanted || language.toLowerCase() === primary);
}

/** The features one tag uses: its element's, or those of the attributes that carry their own. */
function featuresOf(spec: ElementSpec, tag: TagToken): { feature: string; from: number; to: number }[] {
  const own = tag.attributes.flatMap((attribute) => {
    const feature = spec.attributes.find((candidate) => candidate.name === attribute.name)?.feature;
    return feature ? [{ feature, from: attribute.from, to: attribute.to }] : [];
  });
  const whole = { from: tag.nameFrom, to: tag.nameTo };
  if (spec.name === "prosody") return own;
  if (spec.name === "break") return own.length > 0 ? own : [{ feature: "ssml.break.strength", ...whole }];
  const language = tag.attributes.find((attribute) => attribute.name === "xml:lang");
  if (spec.name === "lang" && language?.value === "und") return [{ feature: "ssml.lang.und", from: language.from, to: language.to }];
  return [{ feature: spec.feature, ...whole }, ...own];
}

function checkValue(element: string, spec: AttributeSpec, attribute: AttributeToken, context: LintContext): Problem | null {
  const at = { from: attribute.valueFrom, to: Math.max(attribute.valueTo, attribute.valueFrom + 1) };
  if (spec.pattern && !spec.pattern.test(attribute.value)) {
    return { ...at, severity: "error", message: `Invalid ${spec.name} “${attribute.value}”: expected ${spec.expected}.` };
  }
  if (spec.dynamic === "voices" && context.voices.length > 0 && !context.voices.includes(attribute.value)) {
    return { ...at, severity: "error", message: `Unknown voice “${attribute.value}”. Use a speaker alias or a qualified id such as ${context.voices[0]}.` };
  }
  if (spec.dynamic === "speakers" && !context.speakers.includes(attribute.value)) {
    return { ...at, severity: "error", message: `“${attribute.value}” is not a speaker alias. Add it under Speakers in the request settings.` };
  }
  if (spec.dynamic === "languages" && attribute.value !== "und" && context.languages.length > 0 && !languageSupported(context.languages, attribute.value)) {
    return { ...at, severity: "warning", message: `Model ${context.model} does not speak ${attribute.value}. It supports ${context.languages.join(", ")}.` };
  }
  const listed = spec.dynamic ? undefined : listedValues(context.capabilities, element, spec.name);
  if (listed && !listed.includes(attribute.value)) {
    return { ...at, severity: "error", message: `Model ${context.model} has no ${spec.name} “${attribute.value}”. It has ${listed.join(", ")}.` };
  }
  return null;
}

function checkTag(spec: ElementSpec, tag: TagToken, context: LintContext): Problem[] {
  const problems: Problem[] = [];
  const name = { from: tag.nameFrom, to: tag.nameTo };
  for (const attribute of tag.attributes) {
    const known = [...spec.attributes, ...GLOBAL_ATTRIBUTES].find((candidate) => candidate.name === attribute.name);
    if (!known) {
      problems.push({ from: attribute.from, to: attribute.to, severity: "error", message: `<${spec.name}> has no attribute “${attribute.name}”.` });
      continue;
    }
    const problem = checkValue(spec.name, known, attribute, context);
    if (problem) problems.push(problem);
  }
  const present = new Set(tag.attributes.map((attribute) => attribute.name));
  for (const required of spec.attributes.filter((attribute) => attribute.required && !present.has(attribute.name))) {
    problems.push({ ...name, severity: "error", message: `<${spec.name}> needs the attribute ${required.name}.` });
  }
  if (spec.anyOf && !spec.anyOf.some((attribute) => present.has(attribute))) {
    problems.push({ ...name, severity: "error", message: `<${spec.name}> needs one of ${spec.anyOf.join(", ")}.` });
  }
  if (spec.name === "speak" && !present.has("xmlns")) {
    problems.push({ ...name, severity: "error", message: 'The root needs xmlns="http://www.w3.org/2001/10/synthesis".' });
  }
  if (present.has("rate") && present.has("duration")) {
    problems.push({ ...name, severity: "error", message: "Rate and duration cannot be combined on one prosody element." });
  }
  return problems;
}

/** Checks a document against the profile and against what the model can render. */
export function lint(text: string, context: LintContext): LintResult {
  const { tags, broken } = scan(text);
  const problems: Problem[] = broken.map((range) => ({ ...range, severity: "error", message: "This tag is never closed with “>”." }));
  const used: string[] = [];
  const open: TagToken[] = [];
  const root = tags[0];
  if (!root) return { problems: [{ from: 0, to: Math.min(text.length, 1), severity: "error", message: "The document needs a <speak> root element." }], used };
  if (root.name !== "speak") problems.push({ from: root.nameFrom, to: root.nameTo, severity: "error", message: "The root element must be <speak>." });
  const prefixed = root.attributes.some((attribute) => attribute.name === "xmlns:tts");
  for (const tag of tags) {
    const name = { from: tag.nameFrom, to: tag.nameTo };
    if (tag.kind === "close") {
      const last = open.pop();
      if (last?.name !== tag.name) problems.push({ ...name, severity: "error", message: last ? `Expected </${last.name}> here.` : `</${tag.name}> closes nothing.` });
      continue;
    }
    if (tag.kind === "open") open.push(tag);
    const spec = ELEMENT_BY_NAME.get(tag.name);
    if (!spec) {
      problems.push({ ...name, severity: "error", message: `<${tag.name}> is not in the speech.v1 profile.` });
      continue;
    }
    if (tag.name.startsWith("tts:") && !prefixed) {
      problems.push({ ...name, severity: "error", message: 'The root needs xmlns:tts="urn:speech:tts:1" to use tts: elements.' });
    }
    problems.push(...checkTag(spec, tag, context));
    for (const { feature, from, to } of featuresOf(spec, tag)) {
      if (!used.includes(feature)) used.push(feature);
      if (supportOf(context.capabilities, feature).support === "unsupported") {
        problems.push({ from, to, severity: "warning", feature, message: `${feature} is not supported by model ${context.model}. The server will reject this request.` });
      }
    }
  }
  for (const tag of open) problems.push({ from: tag.nameFrom, to: tag.nameTo, severity: "error", message: `<${tag.name}> is never closed.` });
  return { problems, used };
}
