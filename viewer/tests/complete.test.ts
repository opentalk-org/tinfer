import { CompletionContext, type CompletionResult } from "@codemirror/autocomplete";
import { EditorSelection, EditorState, type TransactionSpec } from "@codemirror/state";
import type { EditorView } from "@codemirror/view";
import { expect, test } from "vitest";

import { ssmlLanguage } from "../src/editor/schema";

/** A view that only holds a state, which is all that applying a completion touches. */
function editor(doc: string, at: number) {
  const view = {
    state: EditorState.create({ doc, selection: EditorSelection.cursor(at), extensions: [ssmlLanguage({ capabilities: null, model: "", speakers: [] })] }),
    dispatch(...specs: TransactionSpec[]) {
      view.state = view.state.update(...specs).state;
    },
  };
  return view;
}

async function accept(doc: string, label: string) {
  const view = editor(doc, doc.length);
  const [source] = view.state.languageDataAt<(context: CompletionContext) => CompletionResult | null>("autocomplete", doc.length);
  const result = (await source(new CompletionContext(view.state, doc.length, true)))!;
  const option = result.options.find((candidate) => candidate.label === label)!;
  (option.apply as (view: EditorView, completion: typeof option, from: number, to: number) => void)(view as unknown as EditorView, option, result.from, doc.length);
  return { text: view.state.doc.toString(), caret: view.state.selection.main.head };
}

test("accepting an element name writes the whole tag pair with the caret in its attribute", async () => {
  expect(await accept("<speak><pro", "prosody")).toEqual({ text: '<speak><prosody rate=""></prosody>', caret: 22 });
});

test("accepting an element in text writes it the same way", async () => {
  expect(await accept("<speak>Hi ", "<style")).toEqual({ text: '<speak>Hi <style name=""></style>', caret: 23 });
});

test("an element without attributes puts the caret in its content", async () => {
  expect(await accept("<sp", "speak")).toEqual({ text: "<speak></speak>", caret: 7 });
});

test("a tag half typed in text is replaced, and a closing bracket typed ahead is taken", async () => {
  const view = editor("<speak>Hi <st></speak>", 13);
  const [source] = view.state.languageDataAt<(context: CompletionContext) => CompletionResult | null>("autocomplete", 13);
  const result = (await source(new CompletionContext(view.state, 13, true)))!;
  const option = result.options.find((candidate) => candidate.label === "style")!;
  (option.apply as (view: EditorView, completion: typeof option, from: number, to: number) => void)(view as unknown as EditorView, option, result.from, 13);
  expect(view.state.doc.toString()).toBe('<speak>Hi <style name=""></style></speak>');
});

test("accepting a closing tag keeps the space before it", async () => {
  expect(await accept("<speak>Hi ", "</speak>")).toEqual({ text: "<speak>Hi </speak>", caret: 18 });
  expect(await accept("<speak>Hi </", "speak>")).toEqual({ text: "<speak>Hi </speak>", caret: 18 });
});
