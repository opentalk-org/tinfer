import styled from "styled-components";

import { Mono } from "../../ui/layout";
import { Tip } from "../../ui/Tooltip";
import type { Target } from "./scene";

const Grid = styled.div`
  display: grid;
  grid-template-columns: auto auto;
  gap: 1px ${({ theme }) => theme.space(3)};
  font-variant-numeric: tabular-nums;
  span:nth-child(odd) { color: ${({ theme }) => theme.muted}; }
`;

const Value = styled.div`
  font-weight: 600;
  margin-bottom: 3px;
  max-width: 260px;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
`;

const seconds = (us: number | undefined) => (us === undefined ? "—" : `${(us / 1e6).toFixed(3)} s`);

interface Props {
  target: Target;
  x: number;
  y: number;
  span: [number, number] | null;
  /** Opens to the left of the pointer, for when it is near the right edge. */
  flip: boolean;
}

/** The facts about whatever the pointer is over. */
export function Readout({ target, x, y, span, flip }: Props) {
  const rows: [string, string][] =
    "chunk" in target
      ? [
          ["Size", `${target.chunk.bytes.toLocaleString()} B`],
          ["Arrived", `${target.chunk.t.toFixed(1)} ms`],
          ["Audio", span ? `${span[0].toFixed(3)} – ${span[1].toFixed(3)} s` : "—"],
        ]
      : [
          ["Start", seconds(target.annotation.startUs)],
          [target.annotation.estimatedEnd ? "Estimated end" : "End", seconds(target.annotation.endUs)],
          ["Source", target.annotation.provenance],
        ];
  const title = "chunk" in target ? `Chunk ${target.chunk.index + 1}` : `${target.annotation.kind} · ${target.annotation.value}`;
  return (
    <Tip style={{ position: "absolute", left: x + (flip ? -14 : 14), top: y + 16, transform: flip ? "translateX(-100%)" : undefined }}>
      <Value>{title}</Value>
      <Grid>
        {rows.flatMap(([label, value]) => [<span key={label}>{label}</span>, <Mono key={`${label}-value`}>{value}</Mono>])}
      </Grid>
    </Tip>
  );
}
