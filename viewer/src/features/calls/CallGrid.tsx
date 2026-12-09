import styled from "styled-components";

import type { Line } from "../../state/calls";
import type { Tone } from "../../ui/Badge";
import { Tooltip } from "../../ui/Tooltip";

const Grid = styled.div`
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(58px, 1fr));
  gap: ${({ theme }) => theme.space(1.5)};
  padding: ${({ theme }) => theme.space(3)};
`;

const Box = styled.div<{ $tone: Tone; $busy: boolean }>`
  display: flex;
  flex: 1;
  min-width: 0;
  flex-direction: column;
  gap: 1px;
  height: 42px;
  padding: 4px 6px;
  border-radius: ${({ theme }) => theme.radius.sm};
  border: 1px solid ${({ theme, $busy }) => ($busy ? theme.accent : "transparent")};
  background: ${({ theme, $tone }) => theme[`${$tone}Soft`]};
  font-family: ${({ theme }) => theme.font.mono};
  font-size: ${({ theme }) => theme.size.xs};
  color: ${({ theme }) => theme.muted};
  b { font-size: ${({ theme }) => theme.size.sm}; color: ${({ theme, $tone }) => theme[$tone]}; font-variant-numeric: tabular-nums; }
`;

const Detail = styled.div`
  max-width: 360px;
  line-height: 1.5;
`;

const Key = styled.div`
  display: flex;
  flex-wrap: wrap;
  gap: ${({ theme }) => theme.space(1.5)} ${({ theme }) => theme.space(4)};
  padding: ${({ theme }) => theme.space(2.5)} ${({ theme }) => theme.space(3)};
  border-bottom: 1px solid ${({ theme }) => theme.line};
  font-size: ${({ theme }) => theme.size.sm};
  color: ${({ theme }) => theme.secondary};
  flex: none;
  span { display: inline-flex; align-items: center; gap: ${({ theme }) => theme.space(1.5)}; }
`;

const Swatch = styled.i<{ $tone: Tone; $busy?: boolean }>`
  width: 14px;
  height: 14px;
  border-radius: 3px;
  border: 1px solid ${({ theme, $busy, $tone }) => ($busy ? theme.accent : theme[$tone])};
  background: ${({ theme, $tone }) => theme[`${$tone}Soft`]};
`;

/** What a box's number and colours say. */
export function CallKey() {
  return (
    <Key>
      <span><Swatch $tone="good" /> First audio of the last request, ms</span>
      <span><Swatch $tone="warn" /> Audio came slower than it plays</span>
      <span><Swatch $tone="bad" /> Error</span>
      <span><Swatch $tone="idle" /> No request finished yet</span>
      <span><Swatch $tone="idle" $busy /> Request in flight</span>
    </Key>
  );
}

/** How a call's last request went: what the box says and the colour that goes with it. */
function state(line: Line): { tone: Tone; text: string } {
  const { last } = line;
  if (!last) return { tone: "idle", text: line.step === null ? "—" : "…" };
  if (last.error !== null) return { tone: "bad", text: "error" };
  const first = last.firstMs === null ? "—" : last.firstMs.toFixed(0);
  return { tone: last.stallMs > 0 ? "warn" : "good", text: first };
}

/** Every call as a box: its number, the time to first audio of its last request, and a
 * frame while a request is in flight. */
export function CallGrid({ lines, labels }: { lines: Line[]; labels: string[] }) {
  return (
    <Grid>
      {lines.map((line, call) => {
        const { tone, text } = state(line);
        const { last } = line;
        const detail = (
          <Detail>
            <div>Call {call + 1}{line.step !== null && ` · sending ${labels[line.step]}`}</div>
            {last && <div>{labels[last.step]} · {last.chars} characters</div>}
            {last && last.error === null && <div>First audio {last.firstMs?.toFixed(0) ?? "—"} ms · {(last.audioMs / 1000).toFixed(1)} s of audio in {(last.totalMs / 1000).toFixed(1)} s</div>}
            {last && last.stallMs > 0 && <div>Playback waited {last.stallMs.toFixed(0)} ms</div>}
            {last?.error && <div>{last.error}</div>}
          </Detail>
        );
        return (
          <Tooltip key={call} block content={detail}>
            <Box $tone={tone} $busy={line.step !== null}>
              {call + 1}
              <b>{text}</b>
            </Box>
          </Tooltip>
        );
      })}
    </Grid>
  );
}
