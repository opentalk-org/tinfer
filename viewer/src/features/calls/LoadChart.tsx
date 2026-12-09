import { useState, type PointerEvent } from "react";
import { useTheme } from "styled-components";

import { useSize } from "../result/use-size";
import type { Bucket } from "./stats";
import { Box, ceiling, PAD, Tip, type Series } from "./TimeChart";

/** Time to first audio against the load it was measured under: a dot per bucket of requests,
 * placed by the requests started per second in it. */
export function LoadChart({ buckets, series }: { buckets: Bucket[]; series: Series[] }) {
  const theme = useTheme();
  const { ref, width, height } = useSize<HTMLDivElement>();
  const [over, setOver] = useState<Bucket | null>(null);
  const timed = buckets.filter((bucket) => series.every(([, , value]) => value(bucket) !== null));
  const top = ceiling(Math.max(100, ...timed.flatMap((bucket) => series.map(([, , value]) => value(bucket)!))));
  const most = ceiling(Math.max(1, ...timed.map((bucket) => bucket.rate)));
  const x = (rate: number) => PAD.left + (rate / most) * Math.max(0, width - PAD.left - PAD.right);
  const y = (ms: number) => PAD.top + (1 - ms / top) * Math.max(0, height - PAD.top - PAD.bottom);
  const move = (event: PointerEvent) => {
    const box = event.currentTarget.getBoundingClientRect();
    const at = event.clientX - box.left;
    const nearest = timed.reduce<Bucket | null>((best, bucket) => (!best || Math.abs(x(bucket.rate) - at) < Math.abs(x(best.rate) - at) ? bucket : best), null);
    setOver(nearest);
  };
  return (
    <Box ref={ref} onPointerMove={move} onPointerLeave={() => setOver(null)}>
      <svg width={width} height={height} role="img" aria-label="Time to first audio by requests per second">
        {[0, 0.5, 1].map((share) => (
          <g key={share}>
            <line x1={PAD.left} x2={width - PAD.right} y1={y(top * share)} y2={y(top * share)} stroke={theme.line} />
            <text x={PAD.left - 6} y={y(top * share) + 4} textAnchor="end" fill={theme.muted}>{top * share} ms</text>
            <text x={x(most * share)} y={height - 6} textAnchor={share === 0 ? "start" : share === 1 ? "end" : "middle"} fill={theme.muted}>{most * share} /s</text>
          </g>
        ))}
        {series.map(([name, colour, value], index) => (
          <g key={name}>
            {timed.map((bucket) => (
              <circle key={bucket.at} cx={x(bucket.rate)} cy={y(value(bucket)!)} r={bucket === over ? 5.5 : 4} fill={colour} stroke={theme.surface} strokeWidth={2} />
            ))}
            <g transform={`translate(${width - PAD.right - 52 - index * 60}, 12)`}>
              <circle cx={8} cy={0} r={4} fill={colour} />
              <text x={22} y={4} fill={theme.secondary}>{name}</text>
            </g>
          </g>
        ))}
      </svg>
      {over && (
        <Tip style={x(over.rate) > width / 2 ? { right: width - x(over.rate) + 10 } : { left: x(over.rate) + 10 }}>
          <div>{over.rate.toFixed(1)} requests/s · at {over.at} s</div>
          <div>{series.map(([name, , value]) => `${name} ${value(over)!.toFixed(0)} ms`).join(" · ")}</div>
        </Tip>
      )}
    </Box>
  );
}
