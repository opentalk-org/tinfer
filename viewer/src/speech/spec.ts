/** What the viewer says about the speech.v1 SSML profile: names, words and snippets. What an
 * element accepts comes from the connected model's capability manifest; see `profile.ts`. */

export type Group = "Structure" | "Voice" | "Prosody" | "Timing" | "Text" | "Provider";

export interface AttributeSpec {
  name: string;
  doc: string;
  /** The feature this attribute needs, when it differs from the element's. */
  feature?: string;
  /** Example values to offer where the model lists none. */
  values?: string[];
  /** What a valid value looks like, for the message shown when one is not. */
  expected?: string;
  /** The request's speaker aliases are values too. */
  speakers?: boolean;
}

export interface ElementSpec {
  name: string;
  group: Group;
  feature: string;
  title: string;
  doc: string;
  attributes: AttributeSpec[];
  /** It has no content: its tag is complete alone, with or without a closing slash. */
  empty?: true;
  /** Inserted from the palette; `$1` is where the selection or the cursor goes. */
  snippet: string;
}
