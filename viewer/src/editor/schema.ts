import type { Completion } from "@codemirror/autocomplete";
import type { Extension } from "@codemirror/state";
import { xml } from "@codemirror/lang-xml";

import { GLOBAL_ATTRIBUTES } from "../speech/elements";
import { offered, profile, type Attribute, type Element } from "../speech/profile";
import { supportOf } from "../speech/features";
import type { LintContext } from "../speech/lint";

/** Marks a completion with how the model handles its feature; unsupported ones sink in the list. */
function marked(feature: string, doc: string, context: LintContext): Partial<Completion> {
  const { support } = supportOf(context.capabilities, feature);
  return { type: support, info: doc, detail: support === "unsupported" ? "unsupported" : undefined, boost: support === "unsupported" ? -50 : 0 };
}

function attribute(element: Element, spec: Attribute, context: LintContext) {
  return { name: spec.name, values: offered(spec, context.speakers), completion: marked(spec.feature ?? element.feature, spec.doc, context) };
}

/** XML language support whose completions follow the profile and the connected model. */
export function ssmlLanguage(context: LintContext): Extension {
  return xml({
    autoCloseTags: true,
    elements: [...profile(context.capabilities).values()].map((element) => ({
      name: element.name,
      top: element.name === "speak",
      children: element.content === "mixed" ? undefined : [],
      attributes: element.attributes.map((spec) => attribute(element, spec, context)),
      completion: { ...marked(element.feature, element.doc, context), detail: element.title },
    })),
    attributes: GLOBAL_ATTRIBUTES.map((spec) => ({ name: spec.name, global: true, completion: { info: spec.doc } })),
  });
}
