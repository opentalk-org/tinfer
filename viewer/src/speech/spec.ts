/** The speech.v1 SSML profile: every element and attribute the protocol defines. */

export type Group = "Structure" | "Voice" | "Prosody" | "Timing" | "Text" | "Provider";

export interface AttributeSpec {
  name: string;
  doc: string;
  required?: boolean;
  /** The feature this attribute needs, when it differs from the element's. */
  feature?: string;
  /** Fixed values to offer; `dynamic` values come from the connected model instead. */
  values?: string[];
  dynamic?: "voices" | "languages" | "speakers";
  pattern?: RegExp;
  /** What a valid value looks like, for the message shown when `pattern` fails. */
  expected?: string;
}

export interface ElementSpec {
  name: string;
  group: Group;
  feature: string;
  title: string;
  doc: string;
  content: "mixed" | "text" | "empty";
  attributes: AttributeSpec[];
  /** Inserted from the palette; `$1` is where the selection or the cursor goes. */
  snippet: string;
  /** At least one of these attributes must be present. */
  anyOf?: string[];
}

const TIME = /^[0-9]+(\.[0-9]+)?(ms|s)$/;
const FRACTION = /^(0(\.[0-9]+)?|1(\.0+)?)$/;
export const time = { pattern: TIME, expected: "a time such as 300ms or 1.5s" };
export const fraction = { pattern: FRACTION, expected: "a number from 0 to 1" };

