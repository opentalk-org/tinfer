import { setSelectedCompletion } from "@codemirror/autocomplete";
import { forceLinting, linter, type Diagnostic } from "@codemirror/lint";
import { StateEffect, StateField, type Extension } from "@codemirror/state";
import { Decoration, EditorView, ViewPlugin, hoverTooltip, type DecorationSet } from "@codemirror/view";

import { GLOBAL_ATTRIBUTES } from "../speech/elements";
import { profile } from "../speech/profile";
import { supportOf } from "../speech/features";
import { lint, type LintContext, type LintResult } from "../speech/lint";
import { scan } from "../speech/scan";

interface Range {
  from: number;
  to: number;
}

export const setSpotlight = StateEffect.define<Range | null>();
export const setReported = StateEffect.define<{ at: number; message: string } | null>();

const spoken = Decoration.mark({ class: "cm-spoken" });

/** The range being spoken during playback. */
export const spotlight = StateField.define<DecorationSet>({
  create: () => Decoration.none,
  update(value, transaction) {
    if (transaction.docChanged) return Decoration.none;
    for (const effect of transaction.effects) {
      if (!effect.is(setSpotlight)) continue;
      const range = effect.value;
      return range && range.to > range.from && range.to <= transaction.newDoc.length ? Decoration.set([spoken.range(range.from, range.to)]) : Decoration.none;
    }
    return value;
  },
  provide: (field) => EditorView.decorations.from(field),
});

/** A problem the server reported for the last request; editing the document clears it. */
export const reported = StateField.define<{ at: number; message: string } | null>({
  create: () => null,
  update(value, transaction) {
    for (const effect of transaction.effects) if (effect.is(setReported)) return effect.value;
    return transaction.docChanged ? null : value;
  },
});

/** Lints against the profile and the model, and passes each result to `publish`. */
export function ssmlLinter(context: LintContext, publish: (result: LintResult) => void): Extension {
  return linter(
    (view) => {
      const result = lint(view.state.doc.toString(), context);
      publish(result);
      const diagnostics: Diagnostic[] = result.problems.map((problem) => ({
        from: problem.from,
        to: problem.to,
        severity: problem.severity,
        message: problem.message,
        markClass: problem.feature ? "cm-unsupported" : undefined,
      }));
      const server = view.state.field(reported);
      if (server) {
        const at = Math.min(server.at, view.state.doc.length);
        const word = view.state.wordAt(at);
        diagnostics.push({ from: word?.from ?? at, to: word?.to ?? Math.min(at + 1, view.state.doc.length), severity: "error", message: server.message, source: "server" });
      }
      return diagnostics;
    },
    { delay: 180, needsRefresh: (update) => update.startState.field(reported) !== update.state.field(reported) },
  );
}

export function relint(view: EditorView): void {
  forceLinting(view);
}

function tip(name: string, doc: string, feature: string, support: string): HTMLElement {
  const root = document.createElement("div");
  root.className = "tv-tip";
  const head = root.appendChild(document.createElement("div"));
  head.className = "tv-tip-head";
  head.appendChild(document.createElement("span")).className = `tv-dot tv-${support}`;
  head.appendChild(document.createTextNode(name));
  root.appendChild(document.createElement("div")).textContent = doc;
  const line = root.appendChild(document.createElement("div"));
  line.className = "tv-tip-feature";
  line.textContent = `${feature} · ${support}`;
  return root;
}

/** Describes the element or attribute under the pointer and how the model handles it. */
export function ssmlHover(context: LintContext): Extension {
  return hoverTooltip((view, position) => {
    for (const tag of scan(view.state.doc.toString()).tags) {
      if (position < tag.from || position > tag.to) continue;
      const element = profile(context.capabilities).get(tag.name);
      if (!element) return null;
      const over = tag.attributes.find((candidate) => position >= candidate.from && position <= candidate.to);
      const spec = over && [...element.attributes, ...GLOBAL_ATTRIBUTES].find((candidate) => candidate.name === over.name);
      if (over && !spec) return null;
      const feature = spec?.feature ?? element.feature;
      const dom = tip(spec ? `${tag.name} ${spec.name}` : `<${tag.name}>`, spec?.doc ?? element.doc, feature, supportOf(context.capabilities, feature).support);
      return { pos: over?.from ?? tag.nameFrom, end: over?.to ?? tag.nameTo, above: true, create: () => ({ dom }) };
    }
    return null;
  });
}

/** Shows a completion's docs when the pointer is on it, as the arrow keys do. The list is
 * outside the editor's content, so its events are heard on the whole editor. */
class CompletionHover {
  private readonly moved = (event: MouseEvent) => {
    const item = (event.target as HTMLElement).closest(".cm-tooltip-autocomplete li");
    if (!item?.parentElement || item.hasAttribute("aria-selected")) return;
    this.view.dispatch({ effects: setSelectedCompletion([...item.parentElement.children].indexOf(item)) });
  };

  constructor(private readonly view: EditorView) {
    view.dom.addEventListener("mousemove", this.moved);
  }

  destroy() {
    this.view.dom.removeEventListener("mousemove", this.moved);
  }
}

export const completionHover = ViewPlugin.fromClass(CompletionHover);
