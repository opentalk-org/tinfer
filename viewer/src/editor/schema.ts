import type { Completion } from "@codemirror/autocomplete";
import type { Extension } from "@codemirror/state";
import { xml } from "@codemirror/lang-xml";

import { ELEMENTS, GLOBAL_ATTRIBUTES, type AttributeSpec, type ElementSpec } from "../speech/elements";
import { supportOf } from "../speech/features";
import { listedValues, type LintContext } from "../speech/lint";

function values(element: ElementSpec, attribute: AttributeSpec, context: LintContext): string[] {
  if (attribute.dynamic === "voices") return context.voices;
  if (attribute.dynamic === "speakers") return context.speakers;
  if (attribute.dynamic === "languages") return context.languages;
  return listedValues(context.capabilities, element.name, attribute.name) ?? attribute.values ?? [];
}

/** Marks a completion with how the model handles its feature; unsupported ones sink in the list. */
function marked(feature: string, doc: string, context: LintContext): Partial<Completion> {
  const { support } = supportOf(context.capabilities, feature);
  return { type: support, info: doc, detail: support === "unsupported" ? "unsupported" : undefined, boost: support === "unsupported" ? -50 : 0 };
}

function attribute(element: ElementSpec, spec: AttributeSpec, context: LintContext) {
  return { name: spec.name, values: values(element, spec, context), completion: marked(spec.feature ?? element.feature, spec.doc, context) };
}

/** XML language support whose completions follow the profile and the connected model. */
export function ssmlLanguage(context: LintContext): Extension {
  return xml({
    autoCloseTags: true,
    elements: ELEMENTS.map((element) => ({
      name: element.name,
      top: element.name === "speak",
      children: element.content === "mixed" ? undefined : [],
      attributes: element.attributes.map((spec) => attribute(element, spec, context)),
      completion: { ...marked(element.feature, element.doc, context), detail: element.title },
    })),
    attributes: GLOBAL_ATTRIBUTES.map((spec) => ({ name: spec.name, global: true, completion: { info: spec.doc } })),
  });
}
