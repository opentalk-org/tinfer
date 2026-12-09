/** A forgiving SSML tokenizer: it reports tags and attributes with their positions and never throws. */

import { EMPTY_ELEMENTS } from "./elements";

export interface AttributeToken {
  name: string;
  value: string;
  from: number;
  to: number;
  valueFrom: number;
  valueTo: number;
}

export interface TagToken {
  kind: "open" | "close" | "empty";
  name: string;
  from: number;
  to: number;
  nameFrom: number;
  nameTo: number;
  attributes: AttributeToken[];
}

export interface Scan {
  tags: TagToken[];
  /** Markup that never closes, such as a `<` with no `>`. */
  broken: { from: number; to: number }[];
}

const NAME = /[A-Za-z_][\w.:-]*/y;
const ATTRIBUTE = /\s*([A-Za-z_][\w.:-]*)\s*=\s*(?:"([^"]*)"|'([^']*)')/y;

function attributes(text: string, from: number, to: number): AttributeToken[] {
  const found: AttributeToken[] = [];
  ATTRIBUTE.lastIndex = from;
  for (let match = ATTRIBUTE.exec(text); match && match.index < to; match = ATTRIBUTE.exec(text)) {
    const value = match[2] ?? match[3];
    const end = match.index + match[0].length;
    found.push({
      name: match[1],
      value,
      from: text.indexOf(match[1], match.index),
      to: end,
      valueFrom: end - 1 - value.length,
      valueTo: end - 1,
    });
  }
  return found;
}

export function scan(text: string): Scan {
  const tags: TagToken[] = [];
  const broken: { from: number; to: number }[] = [];
  let at = text.indexOf("<");
  while (at !== -1) {
    if (text.startsWith("<!--", at) || text.startsWith("<?", at)) {
      const close = text.indexOf(text[at + 1] === "?" ? "?>" : "-->", at);
      if (close === -1) break;
      at = text.indexOf("<", close);
      continue;
    }
    const end = text.indexOf(">", at);
    const next = text.indexOf("<", at + 1);
    if (end === -1 || (next !== -1 && next < end)) {
      broken.push({ from: at, to: next === -1 ? text.length : next });
      at = next;
      continue;
    }
    const closing = text[at + 1] === "/";
    NAME.lastIndex = at + (closing ? 2 : 1);
    const name = NAME.exec(text);
    if (name) {
      const empty = text[end - 1] === "/" || EMPTY_ELEMENTS.has(name[0]);
      tags.push({
        kind: closing ? "close" : empty ? "empty" : "open",
        name: name[0],
        from: at,
        to: end + 1,
        nameFrom: name.index,
        nameTo: name.index + name[0].length,
        attributes: closing ? [] : attributes(text, name.index + name[0].length, end),
      });
    } else {
      broken.push({ from: at, to: end + 1 });
    }
    at = text.indexOf("<", end);
  }
  return { tags, broken };
}

/** Text content with every tag removed, for transports that take plain text. */
export function stripTags(text: string): string {
  return text
    .replace(/<!--[\s\S]*?-->|<[^>]*>/g, " ")
    .replace(/&lt;/g, "<")
    .replace(/&gt;/g, ">")
    .replace(/&quot;/g, '"')
    .replace(/&apos;/g, "'")
    .replace(/&amp;/g, "&")
    .replace(/\s+/g, " ")
    .trim();
}
