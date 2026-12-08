import styled, { useTheme } from "styled-components";

import type { PcmStore } from "../../audio/pcm-store";
import type { Run } from "../../state/run-model";
import { Row } from "../../ui/layout";
import { chunkSpan } from "../timeline/scene";
import { useSize } from "./use-size";

const Wrap = styled.div`
  display: flex;
  flex-direction: column;
  gap: ${({ theme }) => theme.space(2)};
  padding: ${({ theme }) => theme.space(3)} ${({ theme }) => theme.space(4)};
  height: 100%;
  min-height: 0;
  svg { display: block; }
  text { font-size: 10.5px; fill: ${({ theme }) => theme.muted}; font-variant-numeric: tabular-nums; }
`;

const Key = styled.span<{ $colour: string; $dashed?: boolean }>`
  display: inline-flex;
  align-items: center;
  gap: 6px;
  font-size: ${({ theme }) => theme.size.sm};
  color: ${({ theme }) => theme.secondary};
  &::before {
    content: "";
    width: 16px;
    border-top: 2px ${({ $dashed }) => ($dashed ? "dashed" : "solid")} ${({ $colour }) => $colour};
  }
`;

const Plot = styled.div`
  flex: 1;
  min-height: 0;
`;

const PAD = { left: 40, right: 12, top: 8, bottom: 22 };

function ticks(limit: number, count: number): number[] {
  const raw = limit / count;
  const magnitude = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 5, 10].map((factor) => factor * magnitude).find((candidate) => candidate >= raw)!;
  return Array.from({ length: Math.floor(limit / step) + 1 }, (_unused, index) => index * step);
}

/** Audio delivered against wall-clock time. Above the realtime line, playback never waits. */
export function Arrival({ run, store }: { run: Run; store: PcmStore }) {
  const theme = useTheme();
  const { ref, width: W, height: H } = useSize<HTMLDivElement>();
  const points = run.chunks.map((chunk) => ({ t: chunk.t, audio: chunkSpan(run, store, chunk)[1] }));
  const first = run.firstAudioT ?? 0;
  const maxT = Math.max(run.endT ?? 0, points[points.length - 1]?.t ?? 0, 1);
  const maxAudio = Math.max(store.duration, 0.1);
  const x = (t: number) => PAD.left + (t / maxT) * (W - PAD.left - PAD.right);
  const y = (audio: number) => H - PAD.bottom - (audio / maxAudio) * (H - PAD.top - PAD.bottom);
  let path = `M${x(first)},${y(0)}`;
  let level = 0;
  for (const point of points) {
    path += ` L${x(point.t)},${y(level)} L${x(point.t)},${y(point.audio)}`;
    level = point.audio;
  }
  path += ` L${x(maxT)},${y(level)}`;
  const realtimeEnd = Math.min(maxT, first + maxAudio * 1000);
  return (
    <Wrap>
      <Row $gap={4}>
        <Key $colour={theme.accent}>Delivered</Key>
        <Key $colour={theme.muted} $dashed>Realtime</Key>
      </Row>
      <Plot ref={ref}>
      <svg width={W} height={H}>
        {ticks(maxAudio, 4).map((tick) => (
          <g key={`y${tick}`}>
            <line x1={PAD.left} x2={W - PAD.right} y1={y(tick)} y2={y(tick)} stroke={theme.line} />
            <text x={PAD.left - 6} y={y(tick) + 3} textAnchor="end">{Number(tick.toFixed(2))}s</text>
          </g>
        ))}
        {ticks(maxT, 6).map((tick) => (
          <text key={`x${tick}`} x={x(tick)} y={H - 6} textAnchor="middle">{tick}ms</text>
        ))}
        <path d={`${path} L${x(maxT)},${y(0)} Z`} fill={`${theme.accent}22`} />
        <line x1={x(first)} y1={y(0)} x2={x(realtimeEnd)} y2={y((realtimeEnd - first) / 1000)} stroke={theme.muted} strokeDasharray="5 4" />
        <path d={path} fill="none" stroke={theme.accent} strokeWidth={1.75} />
        {points.map((point) => (
          <circle key={point.t} cx={x(point.t)} cy={y(point.audio)} r={2.5} fill={theme.accent} />
        ))}
      </svg>
      </Plot>
    </Wrap>
  );
}
