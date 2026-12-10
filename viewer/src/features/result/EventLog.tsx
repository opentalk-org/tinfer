import { ArrowDown, ArrowUp, ChevronDown, ChevronRight } from "lucide-react";
import { useState } from "react";
import styled, { useTheme } from "styled-components";

import type { LoggedEvent, Run, Way } from "../../state/run-model";
import { JsonView } from "../../ui/JsonView";
import { Mono, Scroll } from "../../ui/layout";
import { Segmented } from "../../ui/Segmented";
import { eventRows, foldSummary } from "./event-rows";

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
  padding: ${({ theme }) => theme.space(2)} ${({ theme }) => theme.space(3)};
  border-bottom: 1px solid ${({ theme }) => theme.line};
`;

const Line = styled.button<{ $on: boolean; $inner?: boolean }>`
  display: grid;
  grid-template-columns: 64px 14px 104px minmax(0, 1fr);
  align-items: center;
  gap: ${({ theme }) => theme.space(2)};
  width: 100%;
  height: 26px;
  padding: 0 ${({ theme }) => theme.space(3)};
  padding-left: ${({ theme, $inner }) => theme.space($inner ? 7 : 3)};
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
  response: "good",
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

const WAYS: { value: Way | "all"; label: string }[] = [
  { value: "all", label: "All" },
  { value: "sent", label: "Sent" },
  { value: "received", label: "Received" },
];

export function EventLog({ run }: { run: Run }) {
  const [way, setWay] = useState<Way | "all">("all");
  const [open, setOpen] = useState<number[]>([]);
  const [selected, setSelected] = useState<number | null>(null);
  const rows = eventRows(run.events, way);
  const detail = run.events.find((event) => event.seq === selected) ?? run.events.find((event) => event.way === "sent");
  const toggle = (seq: number) => setOpen(open.includes(seq) ? open.filter((item) => item !== seq) : [...open, seq]);
  return (
    <Split>
      <Scroll>
        <Filters>
          <Segmented value={way} onChange={setWay} options={WAYS} />
        </Filters>
        {rows.map((row) =>
          row.kind === "event" ? (
            <Row key={row.event.seq} event={row.event} on={detail?.seq === row.event.seq} onSelect={() => setSelected(row.event.seq)} />
          ) : (
            <Fold key={row.events[0].seq} events={row.events} open={open.includes(row.events[0].seq)} selected={detail?.seq} onToggle={toggle} onSelect={setSelected} />
          ),
        )}
      </Scroll>
      <Side>{detail && <JsonView value={detail.detail} />}</Side>
    </Split>
  );
}

interface FoldProps {
  events: LoggedEvent[];
  open: boolean;
  selected: number | undefined;
  onToggle: (seq: number) => void;
  onSelect: (seq: number) => void;
}

function Fold({ events, open, selected, onToggle, onSelect }: FoldProps) {
  return (
    <>
      <Line $on={false} onClick={() => onToggle(events[0].seq)}>
        <Time>{events[0].t.toFixed(1)}</Time>
        {open ? <ChevronDown size={12} /> : <ChevronRight size={12} />}
        <KindLabel type={events[0].type} />
        <Summary>{foldSummary(events)}</Summary>
      </Line>
      {open && events.map((event) => <Row key={event.seq} event={event} on={selected === event.seq} onSelect={() => onSelect(event.seq)} inner />)}
    </>
  );
}

function Row({ event, on, onSelect, inner }: { event: LoggedEvent; on: boolean; onSelect: () => void; inner?: boolean }) {
  return (
    <Line $on={on} $inner={inner} onClick={onSelect}>
      <Time>{event.t.toFixed(1)}</Time>
      <WayMark way={event.way} />
      <KindLabel type={event.type} />
      <Summary>{event.summary}</Summary>
    </Line>
  );
}

function WayMark({ way }: { way: Way }) {
  const theme = useTheme();
  if (way === "sent") return <ArrowUp size={12} color={theme.series[1]} aria-label="Sent" />;
  if (way === "received") return <ArrowDown size={12} color={theme.muted} aria-label="Received" />;
  return <span />;
}

function KindLabel({ type }: { type: LoggedEvent["type"] }) {
  const theme = useTheme();
  const colour = COLOURS[type];
  return <Kind $colour={typeof colour === "number" ? theme.series[colour] : theme[colour]}>{type}</Kind>;
}
