import type { Capabilities } from "../../shared/protocol";
import { GLOBAL_ATTRIBUTES } from "./elements";
import { mismatch, profile, type Attribute, type Element } from "./profile";
import { supportOf } from "./features";
import { scan, type AttributeToken, type TagToken } from "./scan";

export interface LintContext {
  capabilities: Capabilities | null;
  model: string;
  /** The request's speaker aliases, which name voices beside the model's own. */
  speakers: string[];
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

/** The features one tag uses: its element's, or those of the attributes that carry their own. */
function featuresOf(spec: Element, tag: TagToken): { feature: string; from: number; to: number }[] {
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

/** A value the model's manifest does not take for the attribute. */
function checkValue(spec: Attribute, attribute: AttributeToken, context: LintContext): Problem | null {
  if (!spec.schema) return null;
  const at = { from: attribute.valueFrom, to: Math.max(attribute.valueTo, attribute.valueFrom + 1) };
  const reason = mismatch(spec.schema, attribute.value, spec.speakers ? context.speakers : []);
  if (reason === "listed") {
    const listed = [...(spec.speakers ? context.speakers : []), ...(spec.schema.enum ?? [spec.schema.const])];
    return { ...at, severity: "error", message: `Model ${context.model} has no ${spec.name} “${attribute.value}”. It has ${listed.join(", ")}.` };
  }
  if (reason === "format") {
    return { ...at, severity: "error", message: `Invalid ${spec.name} “${attribute.value}”${spec.expected ? `: expected ${spec.expected}` : ""}.` };
  }
  return null;
}

function checkTag(spec: Element, tag: TagToken, context: LintContext): Problem[] {
  const problems: Problem[] = [];
  const name = { from: tag.nameFrom, to: tag.nameTo };
  for (const attribute of tag.attributes) {
    const known = spec.attributes.find((candidate) => candidate.name === attribute.name);
    if (!known) {
      if (!GLOBAL_ATTRIBUTES.some((candidate) => candidate.name === attribute.name)) {
        problems.push({ from: attribute.from, to: attribute.to, severity: "error", message: `<${spec.name}> has no attribute “${attribute.name}”.` });
      }
      continue;
    }
    // An attribute with a feature of its own is reported with that feature.
    if (spec.listed && !known.schema && !known.feature && !attribute.name.startsWith("xmlns")) {
      problems.push({ from: attribute.from, to: attribute.to, severity: "warning", message: `Model ${context.model} does not take ${attribute.name} on <${spec.name}>.` });
    }
    const problem = checkValue(known, attribute, context);
    if (problem) problems.push(problem);
  }
  const present = new Set(tag.attributes.map((attribute) => attribute.name));
  for (const required of spec.attributes.filter((attribute) => attribute.required && !present.has(attribute.name))) {
    problems.push({ ...name, severity: "error", message: `<${spec.name}> needs the attribute ${required.name}.` });
  }
  if (spec.anyOf.length > 0 && !spec.anyOf.some((attribute) => present.has(attribute))) {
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
  const elements = profile(context.capabilities);
  const prefixed = root.attributes.some((attribute) => attribute.name === "xmlns:tts");
  for (const tag of tags) {
    const name = { from: tag.nameFrom, to: tag.nameTo };
    if (tag.kind === "close") {
      const last = open.pop();
      if (last?.name !== tag.name) problems.push({ ...name, severity: "error", message: last ? `Expected </${last.name}> here.` : `</${tag.name}> closes nothing.` });
      continue;
    }
    if (tag.kind === "open") open.push(tag);
    const spec = elements.get(tag.name);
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
