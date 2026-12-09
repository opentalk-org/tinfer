import { acceptCompletion, snippet, startCompletion, type Completion } from "@codemirror/autocomplete";
import { getIndentUnit, indentString } from "@codemirror/language";
import { Prec, type Extension } from "@codemirror/state";
import { EditorView, keymap } from "@codemirror/view";

/** `$1` takes the selection; the other fields become tab stops, visited before the content. */
export function template(source: string, selection: string): string {
  return source.replace(/\$(\d)/g, (_match, digit: string) => (digit === "1" ? selection || "${9}" : `\${${Number(digit) - 1}}`));
}

/** What accepting an element from the list writes. The list offers one element three ways,
 * by name after `<`, as `<name` in text and as its closing tag, and all three are written
 * here, over what of the tag is typed and nothing else: the list's own range may reach back
 * over the space before the caret. An opening tag comes whole, as an IDE writes it: the tag
 * pair from `source`, the caret in its first attribute, whose values are offered at once,
 * and Tab moves on to its content. */
export function tag(name: string, source: string): Completion["apply"] {
  return (view, completion, _from, to) => {
    const typed = /<\/?[\w.:-]*$/.exec(view.state.sliceDoc(Math.max(0, to - 80), to))?.[0].length ?? 0;
    // A `>` typed ahead belongs to the tag written here.
    const closed = view.state.sliceDoc(to, to + 1) === ">" ? 1 : 0;
    if (completion.label.endsWith(">")) {
      const close = `</${name}>`;
      view.dispatch({ changes: { from: to - typed, to: to + closed, insert: close }, selection: { anchor: to - typed + close.length }, userEvent: "input.complete" });
      return;
    }
    snippet(template(source, ""))(view, completion, to - typed, to + closed);
    if (/="\$\d"/.test(source)) startCompletion(view);
  };
}

/** Enter between an element's tags opens it over three lines, the caret on the indented middle one. */
function open(view: EditorView): boolean {
  const { from, to } = view.state.selection.main;
  if (from !== to || view.state.sliceDoc(from - 1, from) !== ">" || view.state.sliceDoc(from, from + 2) !== "</") return false;
  const indent = /^\s*/.exec(view.state.doc.lineAt(from).text)![0];
  const inner = indent + indentString(view.state, getIndentUnit(view.state));
  view.dispatch({ changes: { from, insert: `\n${inner}\n${indent}` }, selection: { anchor: from + 1 + inner.length }, scrollIntoView: true, userEvent: "input" });
  return true;
}

/** Tab accepts the selected completion, as Enter does. */
export const completionKeys: Extension = [Prec.highest(keymap.of([{ key: "Tab", run: acceptCompletion }])), keymap.of([{ key: "Enter", run: open }])];
