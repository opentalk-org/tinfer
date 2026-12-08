import { useState } from "react";
import styled, { useTheme } from "styled-components";

import type { LoggedEvent, Run } from "../../state/run-model";
import { Count } from "../../ui/Badge";
import { JsonView } from "../../ui/JsonView";
import { Mono, Scroll } from "../../ui/layout";
import { ToggleChip } from "../../ui/Switch";

const Split = styled.div`
  display: grid;
  grid-template-columns: minmax(0, 1.5fr) minmax(0, 1fr);
  height: 100%;
  min-height: 0;
`;

const Side = styled(Scroll)`
  border-left: 1px solid ${({ theme }) => theme.line};
  background: ${({ theme }) => theme.inset};
`;

const Filters = styled.div`
  display: flex;
  flex-wrap: wrap;
  gap: ${({ theme }) => theme.space(1)} ${({ theme }) => theme.space(4)};
  padding: ${({ theme }) => theme.space(2)} ${({ theme }) => theme.space(3)};
  border-bottom: 1px solid ${({ theme }) => theme.line};
`;

const Line = styled.button<{ $on: boolean }>`
  display: grid;
  grid-template-columns: 64px 92px minmax(0, 1fr);
  align-items: center;
  gap: ${({ theme }) => theme.space(2)};
  width: 100%;
  height: 26px;
  padding: 0 ${({ theme }) => theme.space(3)};
  border: 0;
  background: ${({ theme, $on }) => ($on ? theme.accentSoft : "transparent")};
  text-align: left;
  font-size: ${({ theme }) => theme.size.sm};
  content-visibility: auto;
  contain-intrinsic-size: 26px;
  &:hover { background: ${({ theme, $on }) => ($on ? theme.accentSoft : theme.hover)}; }
`;

const Time = styled(Mono)`
  color: ${({ theme }) => theme.muted};
  text-align: right;
  font-variant-numeric: tabular-nums;
`;

const Kind = styled.span<{ $colour: string }>`
  display: inline-flex;
  align-items: center;
  gap: 6px;
  font-weight: 600;
  color: ${({ $colour }) => $colour};
  &::before { content: ""; width: 6px; height: 6px; border-radius: 50%; background: currentColor; }
`;

const Summary = styled(Mono)`
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
  color: ${({ theme }) => theme.secondary};
`;

const COLOURS: Record<LoggedEvent["type"], "accent" | "good" | "bad" | "muted" | 0 | 1 | 2 | 4> = {
  open: "muted",
  sent: 1,
  ready: "good",
  audio: "accent",
  annotations: 0,
  alignment: 0,
  applied: 2,
  flushed: 4,
  end: "good",
  error: "bad",
  closed: "muted",
};

export function EventLog({ run }: { run: Run }) {
  const [hidden, setHidden] = useState<string[]>([]);
  const [selected, setSelected] = useState<number | null>(null);
  const types = [...new Set(run.events.map((event) => event.type))];
  const shown = run.events.filter((event) => !hidden.includes(event.type));
  const detail = run.events.find((event) => event.seq === selected) ?? shown[shown.length - 1];
  return (
    <Split>
      <Scroll>
        <Filters>
          {types.map((type) => (
            <ToggleChip key={type} $on={!hidden.includes(type)} onClick={() => setHidden(hidden.includes(type) ? hidden.filter((item) => item !== type) : [...hidden, type])}>
              {type} <Count>{run.events.filter((event) => event.type === type).length}</Count>
            </ToggleChip>
          ))}
        </Filters>
        {shown.map((event) => (
          <Row key={event.seq} event={event} on={detail?.seq === event.seq} onSelect={() => setSelected(event.seq)} />
        ))}
      </Scroll>
      <Side>{detail && <JsonView value={detail.detail} />}</Side>
    </Split>
  );
}

function Row({ event, on, onSelect }: { event: LoggedEvent; on: boolean; onSelect: () => void }) {
  return (
    <Line $on={on} onClick={onSelect}>
      <Time>{event.t.toFixed(1)}</Time>
      <KindLabel type={event.type} />
      <Summary>{event.summary}</Summary>
    </Line>
  );
}

function KindLabel({ type }: { type: LoggedEvent["type"] }) {
  const theme = useTheme();
  const colour = COLOURS[type];
  return <Kind $colour={typeof colour === "number" ? theme.series[colour] : theme[colour]}>{type}</Kind>;
}
