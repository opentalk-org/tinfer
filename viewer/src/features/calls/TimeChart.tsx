import { useState, type PointerEvent } from "react";
import styled, { useTheme } from "styled-components";

import { useSize } from "../result/use-size";
import type { Bucket } from "./stats";

export const Box = styled.div`
  position: relative;
  flex: 1;
  min-height: 0;
  font-size: ${({ theme }) => theme.size.xs};
  font-family: ${({ theme }) => theme.font.mono};
`;

export const Tip = styled.div`
  position: absolute;
  top: 30px;
  padding: ${({ theme }) => theme.space(1.5)} ${({ theme }) => theme.space(2)};
  background: ${({ theme }) => theme.raised};
  border: 1px solid ${({ theme }) => theme.strong};
  border-radius: ${({ theme }) => theme.radius.sm};
  white-space: nowrap;
  pointer-events: none;
  line-height: 1.5;
`;

export const PAD = { left: 64, right: 16, top: 26, bottom: 22 };

/** A round number at or above `value`, for the top of the scale. */
export function ceiling(value: number): number {
  const unit = 10 ** Math.floor(Math.log10(value));
  return [1, 2, 5, 10].map((step) => step * unit).find((step) => step >= value)!;
}

export type Series = [name: string, colour: string, value: (bucket: Bucket) => number | null];

interface Props {
  buckets: Bucket[];
  seconds: number;
  series: Series[];
  unit: string;
  /** The least the scale reaches to. */
  floor: number;
  label: string;
}

/** Lines through the simulation, a point per bucket of requests by when they started. */
export function TimeChart({ buckets, seconds, series, unit, floor, label }: Props) {
  const theme = useTheme();
  const { ref, width, height } = useSize<HTMLDivElement>();
  const [hover, setHover] = useState<number | null>(null);
  const timed = buckets.filter((bucket) => series.every(([, , value]) => value(bucket) !== null));
  const top = ceiling(Math.max(floor, ...timed.flatMap((bucket) => series.map(([, , value]) => value(bucket)!))));
  const x = (at: number) => PAD.left + (at / seconds) * Math.max(0, width - PAD.left - PAD.right);
  const y = (ms: number) => PAD.top + (1 - ms / top) * Math.max(0, height - PAD.top - PAD.bottom);
  const path = (value: Series[2]) => timed.map((bucket, index) => `${index ? "L" : "M"}${x(bucket.at).toFixed(1)},${y(value(bucket)!).toFixed(1)}`).join("");
  const shown = (value: number) => (top >= 20 ? value.toFixed(0) : value.toFixed(1));
  const over = hover === null ? undefined : timed.reduce<Bucket | undefined>((best, bucket) => (!best || Math.abs(bucket.at - hover) < Math.abs(best.at - hover) ? bucket : best), undefined);
  const move = (event: PointerEvent) => {
    const box = event.currentTarget.getBoundingClientRect();
    setHover(((event.clientX - box.left - PAD.left) / Math.max(1, width - PAD.left - PAD.right)) * seconds);
  };
  return (
    <Box ref={ref} onPointerMove={move} onPointerLeave={() => setHover(null)}>
      <svg width={width} height={height} role="img" aria-label={label}>
        {[0, 0.5, 1].map((share) => (
          <g key={share}>
            <line x1={PAD.left} x2={width - PAD.right} y1={y(top * share)} y2={y(top * share)} stroke={theme.line} />
            <text x={PAD.left - 6} y={y(top * share) + 4} textAnchor="end" fill={theme.muted}>{top * share} {unit}</text>
          </g>
        ))}
        {[0, 0.5, 1].map((share) => (
          <text key={share} x={x(seconds * share)} y={height - 6} textAnchor={share === 0 ? "start" : share === 1 ? "end" : "middle"} fill={theme.muted}>{Math.round(seconds * share)} s</text>
        ))}
        {timed.filter((bucket) => bucket.errors > 0).map((bucket) => (
          <rect key={bucket.at} x={x(bucket.at) - 1} y={y(0) - 6} width={2} height={6} fill={theme.bad} />
        ))}
        {series.map(([name, colour, value]) => (
          <g key={name}>
            <path d={path(value)} fill="none" stroke={colour} strokeWidth={2} strokeLinejoin="round" />
          </g>
        ))}
        {series.map(([name, colour], index) => (
          <g key={name} transform={`translate(${width - PAD.right - 52 - index * 60}, 12)`} visibility={series.length > 1 ? "visible" : "hidden"}>
            <line x1={0} x2={16} y1={0} y2={0} stroke={colour} strokeWidth={2} />
            <text x={22} y={4} fill={theme.secondary}>{name}</text>
          </g>
        ))}
        {over && <line x1={x(over.at)} x2={x(over.at)} y1={PAD.top} y2={y(0)} stroke={theme.strong} />}
        {over && series.map(([name, colour, value]) => <circle key={name} cx={x(over.at)} cy={y(value(over)!)} r={4} fill={colour} stroke={theme.surface} strokeWidth={2} />)}
      </svg>
      {over && (
        <Tip style={x(over.at) > width / 2 ? { right: width - x(over.at) + 10 } : { left: x(over.at) + 10 }}>
          <div>{over.at} s · {over.requests} requests</div>
          <div>{series.map(([name, , value]) => `${name} ${shown(value(over)!)} ${unit}`).join(" · ")}</div>
          {over.errors > 0 && <div>{over.errors} errors</div>}
        </Tip>
      )}
    </Box>
  );
}
