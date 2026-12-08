import styled from "styled-components";

import type { Run } from "../../state/run-model";
import { Mono } from "../../ui/layout";

const Strip = styled.div`
  display: flex;
  align-items: baseline;
  gap: ${({ theme }) => theme.space(4)};
  flex: none;
  font-size: ${({ theme }) => theme.size.sm};
  white-space: nowrap;
`;

const Name = styled.span`
  color: ${({ theme }) => theme.muted};
  margin-right: ${({ theme }) => theme.space(1.5)};
`;

const Value = styled(Mono)<{ $tone?: "good" | "warn" }>`
  font-weight: 600;
  font-variant-numeric: tabular-nums;
  color: ${({ theme, $tone }) => ($tone ? theme[$tone] : theme.fg)};
  small { font-size: 1em; font-weight: 400; color: ${({ theme }) => theme.muted}; margin-left: 2px; }
`;

function size(bytes: number): [string, string] {
  if (bytes < 1024) return [String(bytes), "B"];
  if (bytes < 1024 * 1024) return [(bytes / 1024).toFixed(1), "kB"];
  return [(bytes / 1024 / 1024).toFixed(2), "MB"];
}

interface Props {
  run: Run;
  duration: number;
  /** Milliseconds since the request, while the run is still going. */
  elapsed: number;
}

export function Metrics({ run, duration, elapsed }: Props) {
  const total = run.endT ?? elapsed;
  const speed = total > 0 ? duration / (total / 1000) : 0;
  const bytes = run.chunks.reduce((sum, chunk) => sum + chunk.bytes, 0);
  const [amount, unit] = size(bytes);
  const tiles: [string, string, string, ("good" | "warn")?][] = [
    ["First", run.firstAudioT === null ? "—" : run.firstAudioT.toFixed(0), "ms"],
    ["Total", total.toFixed(0), "ms"],
    ["Audio", duration.toFixed(2), "s"],
    ["Speed", speed > 0 ? speed.toFixed(1) : "—", "×", speed >= 1 ? "good" : speed > 0 ? "warn" : undefined],
    ["Chunks", String(run.chunks.length), ""],
    ["Size", amount, unit],
    ["Format", run.format?.label ?? "—", ""],
  ];
  return (
    <Strip>
      {tiles.map(([name, value, suffix, tone]) => (
        <span key={name}>
          <Name>{name}</Name>
          <Value $tone={tone}>
            {value}
            {suffix && <small>{suffix}</small>}
          </Value>
        </span>
      ))}
    </Strip>
  );
}
