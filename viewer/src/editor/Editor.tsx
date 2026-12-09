import { autocompletion, closeBrackets, closeBracketsKeymap, completionKeymap, snippet } from "@codemirror/autocomplete";
import { defaultKeymap, history, historyKeymap, indentWithTab } from "@codemirror/commands";
import { bracketMatching, indentOnInput } from "@codemirror/language";
import { lintKeymap } from "@codemirror/lint";
import { Compartment, EditorState, Prec } from "@codemirror/state";
import { drawSelection, EditorView, highlightActiveLine, highlightActiveLineGutter, keymap, lineNumbers, placeholder } from "@codemirror/view";
import { useEffect, useRef } from "react";
import styled, { useTheme } from "styled-components";

import type { LintContext, LintResult } from "../speech/lint";
import type { EditorHandle } from "../state/document";
import { completionHover, relint, reported, setReported, setSpotlight, spotlight, ssmlHover, ssmlLinter } from "./extensions";
import { ssmlLanguage } from "./schema";
import { editorTheme } from "./theme";

const Host = styled.div`
  flex: 1;
  min-height: 0;
  user-select: text;
  cursor: text;
`;

interface Props {
  value: string;
  onChange: (value: string) => void;
  /** SSML gets the language tooling; plain text gets none. */
  mode: "ssml" | "plain";
  context: LintContext;
  onLint: (result: LintResult) => void;
  onSubmit: () => void;
  onReady: (handle: EditorHandle | null) => void;
}

/** `$1` takes the selection; the other fields become tab stops, visited before the content. */
function template(source: string, selection: string): string {
  return source.replace(/\$(\d)/g, (_match, digit: string) => (digit === "1" ? selection || "${9}" : `\${${Number(digit) - 1}}`));
}

function handle(view: EditorView): EditorHandle {
  return {
    insert: (source) => {
      const { from, to } = view.state.selection.main;
      const selection = view.state.sliceDoc(from, to);
      snippet(template(source, selection.replace(/[$#]\{/g, "{")))(view, null, from, to);
      view.focus();
    },
    spotlight: (range) => {
      const effects = [setSpotlight.of(range)];
      view.dispatch({ effects: range ? [...effects, EditorView.scrollIntoView(range.from, { y: "nearest", yMargin: 40 })] : effects });
    },
    report: (problem) => {
      view.dispatch({ effects: setReported.of(problem), selection: problem ? { anchor: Math.min(problem.at, view.state.doc.length) } : undefined, scrollIntoView: !!problem });
      relint(view);
    },
    focus: () => view.focus(),
  };
}

export function Editor({ value, onChange, mode, context, onLint, onSubmit, onReady }: Props) {
  const theme = useTheme();
  const host = useRef<HTMLDivElement>(null);
  const view = useRef<EditorView | null>(null);
  const language = useRef(new Compartment());
  const look = useRef(new Compartment());
  const live = useRef({ onChange, onLint, onSubmit });
  live.current = { onChange, onLint, onSubmit };

  useEffect(() => {
    const created = new EditorView({
      parent: host.current!,
      state: EditorState.create({
        doc: value,
        extensions: [
          lineNumbers(),
          highlightActiveLineGutter(),
          highlightActiveLine(),
          history(),
          drawSelection(),
          indentOnInput(),
          bracketMatching(),
          closeBrackets(),
          autocompletion({ icons: true, defaultKeymap: true }),
          completionHover,
          EditorView.lineWrapping,
          spotlight,
          reported,
          Prec.highest(keymap.of([{ key: "Mod-Enter", run: () => (live.current.onSubmit(), true) }])),
          keymap.of([...closeBracketsKeymap, ...defaultKeymap, ...historyKeymap, ...completionKeymap, ...lintKeymap, indentWithTab]),
          EditorView.updateListener.of((update) => update.docChanged && live.current.onChange(update.state.doc.toString())),
          language.current.of([]),
          look.current.of([]),
        ],
      }),
    });
    view.current = created;
    onReady(handle(created));
    return () => {
      onReady(null);
      created.destroy();
    };
    // The view is created once; later value changes arrive through the effect below.
  }, []);

  useEffect(() => {
    const current = view.current!;
    if (current.state.doc.toString() !== value) current.dispatch({ changes: { from: 0, to: current.state.doc.length, insert: value } });
  }, [value]);

  useEffect(() => {
    view.current!.dispatch({ effects: look.current.reconfigure(editorTheme(theme)) });
  }, [theme]);

  useEffect(() => {
    const tooling =
      mode === "ssml"
        ? [ssmlLanguage(context), ssmlLinter(context, (result) => live.current.onLint(result)), ssmlHover(context), placeholder("<speak>")]
        : [placeholder("Text to speak")];
    view.current!.dispatch({ effects: language.current.reconfigure(tooling) });
    if (mode === "plain") live.current.onLint({ problems: [], used: [] });
  }, [mode, context]);

  return <Host ref={host} />;
}
