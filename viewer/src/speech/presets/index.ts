import { lint, type LintContext } from "../lint";
import { EN } from "./en";
import { PL } from "./pl";

/** What a group of presets shows. */
export type PresetGroup = "Short" | "Long" | "Styles" | "Sounds" | "Pauses" | "Marks" | "Prosody" | "Text" | "Structure" | "Combined";

/** A text to try at once. `body` is what goes inside `speak`; it has markup unless its
 * group is one of the plain ones. */
export interface Preset {
  group: PresetGroup;
  body: string;
}

export const PRESET_GROUPS: PresetGroup[] = ["Short", "Long", "Styles", "Sounds", "Pauses", "Marks", "Prosody", "Text", "Structure", "Combined"];

const PLAIN = new Set<PresetGroup>(["Short", "Long"]);

const BUILT_IN: Record<string, Preset[]> = { pl: PL, en: EN };

/** The built-in presets in `language`, or the English ones when none are written in it. */
export function builtInPresets(language: string): Preset[] {
  return BUILT_IN[language.toLowerCase().split("-")[0]] ?? BUILT_IN.en;
}

/** The preset as a request says it: a document when the endpoint takes markup. */
export function presetText(preset: Preset, markup: boolean): string {
  return markup ? `<speak>${preset.body}</speak>` : preset.body;
}

/** The built-in presets the endpoint and the model can say: the plain ones without markup,
 * and with it every one the model's manifest accepts. */
export function usablePresets(language: string, markup: boolean, context: LintContext): Preset[] {
  return builtInPresets(language).filter((preset) => (markup ? lint(presetText(preset, true), context).problems.length === 0 : PLAIN.has(preset.group)));
}
