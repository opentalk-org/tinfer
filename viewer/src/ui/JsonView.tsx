import type { ReactNode } from "react";
import styled from "styled-components";

const Pre = styled.pre`
  margin: 0;
  padding: ${({ theme }) => theme.space(3)};
  font-family: ${({ theme }) => theme.font.mono};
  font-size: ${({ theme }) => theme.size.sm};
  line-height: 1.6;
  white-space: pre-wrap;
  word-break: break-word;
  user-select: text;
  cursor: text;
  color: ${({ theme }) => theme.secondary};
  .key { color: ${({ theme }) => theme.series[2]}; }
  .string { color: ${({ theme }) => theme.series[3]}; }
  .number { color: ${({ theme }) => theme.series[0]}; }
  .word { color: ${({ theme }) => theme.series[1]}; }
`;

const TOKEN = /("(?:\\.|[^"\\])*")(\s*:)?|\b(true|false|null)\b|-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?/g;

/** Splits pretty-printed JSON into coloured spans. */
function colour(text: string): ReactNode[] {
  const parts: ReactNode[] = [];
  let last = 0;
  for (const match of text.matchAll(TOKEN)) {
    parts.push(text.slice(last, match.index));
    const kind = match[1] ? (match[2] ? "key" : "string") : match[3] ? "word" : "number";
    parts.push(<span key={match.index} className={kind}>{match[1] ?? match[0]}</span>);
    if (match[2]) parts.push(match[2]);
    last = match.index + match[0].length;
  }
  parts.push(text.slice(last));
  return parts;
}

export function JsonView({ value }: { value: unknown }) {
  return <Pre>{colour(JSON.stringify(value, null, 2) ?? "null")}</Pre>;
}

/** Monospace text with no colouring, e.g. a shell command. */
export const Code = Pre;
