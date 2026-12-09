import { HighlightStyle, syntaxHighlighting } from "@codemirror/language";
import type { Extension } from "@codemirror/state";
import { EditorView } from "@codemirror/view";
import { tags } from "@lezer/highlight";

import type { Theme } from "../theme/tokens";

/** The editor's look, drawn from the app theme so it follows light and dark. */
export function editorTheme(theme: Theme): Extension {
  const wavy = (colour: string) =>
    `url("data:image/svg+xml,${encodeURIComponent(`<svg xmlns='http://www.w3.org/2000/svg' width='6' height='3'><path d='M0 2.5 L1.5 0.5 L4.5 2.5 L6 0.5' fill='none' stroke='${colour}' stroke-width='0.9'/></svg>`)}")`;
  const look = EditorView.theme(
    {
      "&": { height: "100%", fontSize: "13.5px", backgroundColor: "transparent", color: theme.fg },
      "&.cm-focused": { outline: "none" },
      ".cm-scroller": { fontFamily: theme.font.mono, lineHeight: "1.75", overflow: "auto" },
      ".cm-content": { padding: "14px 0", caretColor: theme.accent, fontVariantLigatures: "none" },
      ".cm-line": { padding: "0 18px 0 6px" },
      ".cm-gutters": { backgroundColor: "transparent", color: theme.disabled, border: "none", paddingLeft: "6px" },
      ".cm-lineNumbers .cm-gutterElement": { minWidth: "28px", padding: "0 8px 0 0", fontSize: "11.5px" },
      ".cm-activeLineGutter": { backgroundColor: "transparent", color: theme.secondary },
      ".cm-activeLine": { backgroundColor: `${theme.hover}66` },
      ".cm-cursor": { borderLeftColor: theme.accent, borderLeftWidth: "2px" },
      "&.cm-focused > .cm-scroller > .cm-selectionLayer .cm-selectionBackground, .cm-selectionBackground": { backgroundColor: `${theme.accent}38` },
      ".cm-matchingBracket, .cm-nonmatchingBracket": { backgroundColor: "transparent", outline: `1px solid ${theme.strong}`, borderRadius: "3px" },
      ".cm-placeholder": { color: theme.disabled },
      ".cm-spoken": { backgroundColor: `${theme.series[0]}3d`, borderRadius: "3px", boxShadow: `0 0 0 1px ${theme.series[0]}8c` },
      ".cm-lintRange-error": { backgroundImage: wavy(theme.bad), paddingBottom: "2px" },
      ".cm-lintRange-warning": { backgroundImage: wavy(theme.warn), paddingBottom: "2px" },
      ".cm-unsupported": { color: `${theme.warn} !important`, opacity: "0.85", "& *": { color: `${theme.warn} !important` } },
      ".cm-tooltip": {
        backgroundColor: theme.raised,
        border: `1px solid ${theme.strong}`,
        borderRadius: theme.radius.md,
        boxShadow: theme.shadow,
        color: theme.fg,
        fontFamily: theme.font.sans,
        fontSize: theme.size.sm,
        overflow: "hidden",
      },
      ".cm-tooltip-lint, .cm-tooltip-hover": { padding: "0" },
      // The docs of a completion hang beside its list, so the list must not clip them.
      ".cm-tooltip.cm-tooltip-autocomplete": { overflow: "visible" },
      ".cm-diagnostic": { padding: "7px 11px", borderLeft: "none", maxWidth: "420px", lineHeight: "1.45" },
      ".cm-diagnostic-error": { boxShadow: `inset 3px 0 0 ${theme.bad}` },
      ".cm-diagnostic-warning": { boxShadow: `inset 3px 0 0 ${theme.warn}` },
      ".cm-tooltip.cm-tooltip-autocomplete > ul": { fontFamily: theme.font.mono, fontSize: "12.5px", maxHeight: "260px", padding: "4px" },
      ".cm-tooltip-autocomplete ul li": { padding: "3px 8px 3px 4px", borderRadius: theme.radius.sm, display: "flex", alignItems: "center", gap: "6px" },
      ".cm-tooltip-autocomplete ul li[aria-selected]": { backgroundColor: theme.accentSoft, color: theme.fg },
      ".cm-completionLabel": { flex: "1" },
      ".cm-completionMatchedText": { textDecoration: "none", color: theme.accent, fontWeight: "600" },
      ".cm-completionDetail": { fontFamily: theme.font.sans, fontStyle: "normal", fontSize: "11px", color: theme.muted, marginLeft: "12px" },
      ".cm-completionIcon": { width: "8px", height: "8px", padding: "0", margin: "0 4px", borderRadius: "50%", opacity: "1", backgroundColor: theme.strong, "&:after": { content: '""' } },
      ".cm-completionIcon-native": { backgroundColor: theme.good },
      ".cm-completionIcon-approximate, .cm-completionIcon-emulated": { backgroundColor: theme.warn },
      ".cm-completionIcon-unsupported": { backgroundColor: theme.bad },
      ".cm-tooltip.cm-completionInfo": { padding: "8px 11px", margin: "0 4px", width: "max-content", maxWidth: "300px", lineHeight: "1.45", whiteSpace: "normal" },
      ".tv-tip": { padding: "9px 12px", maxWidth: "360px", lineHeight: "1.45" },
      ".tv-tip-head": { display: "flex", alignItems: "center", gap: "8px", fontFamily: theme.font.mono, fontWeight: "600", marginBottom: "3px" },
      ".tv-tip-feature": { fontFamily: theme.font.mono, fontSize: "11px", color: theme.muted, marginTop: "5px" },
      ".tv-dot": { width: "7px", height: "7px", borderRadius: "50%", flex: "none" },
      ".tv-native": { backgroundColor: theme.good },
      ".tv-approximate, .tv-emulated": { backgroundColor: theme.warn },
      ".tv-unsupported": { backgroundColor: theme.bad },
      ".tv-unknown": { backgroundColor: theme.strong },
    },
    { dark: theme.name === "dark" },
  );
  const [attribute, keyword, , string] = theme.series;
  const colours = HighlightStyle.define([
    { tag: tags.tagName, color: theme.accent, fontWeight: "500" },
    { tag: tags.angleBracket, color: theme.muted },
    { tag: tags.attributeName, color: attribute },
    { tag: tags.attributeValue, color: string },
    { tag: tags.definitionOperator, color: theme.muted },
    { tag: [tags.comment, tags.processingInstruction], color: theme.disabled, fontStyle: "italic" },
    { tag: tags.character, color: keyword },
    { tag: tags.invalid, color: theme.bad },
  ]);
  return [look, syntaxHighlighting(colours)];
}
