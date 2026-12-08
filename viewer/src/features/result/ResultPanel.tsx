import { useEffect, useRef, useState } from "react";
import styled, { useTheme } from "styled-components";

import { runStore, useActiveRun } from "../../state/runs";
import { Badge, Count } from "../../ui/Badge";
import { Eyebrow, Mono, Row, selectable } from "../../ui/layout";
import { Tabs } from "../../ui/Tabs";
import { durationOf } from "../timeline/scene";
import { Timeline, type TimelineHandle } from "../timeline/Timeline";
import { AnnotationTable } from "./AnnotationTable";
import { Arrival } from "./Arrival";
import { RequestDetails, ResolvedDetails } from "./Details";
import { EventLog } from "./EventLog";
import { Metrics } from "./Metrics";
import { STATUS_TONE, Takes } from "./Takes";
import { TransportBar } from "./TransportBar";

const Panel = styled.section`
  display: flex;
  flex-direction: column;
  min-height: 0;
  flex: 1;
  background: ${({ theme }) => theme.surface};
  border: 1px solid ${({ theme }) => theme.line};
  border-radius: ${({ theme }) => theme.radius.lg};
  box-shadow: ${({ theme }) => theme.lift};
  overflow: hidden;
`;

const Head = styled.div`
  display: flex;
  align-items: center;
  gap: ${({ theme }) => theme.space(3)};
  height: 36px;
  padding: 0 ${({ theme }) => theme.space(3)};
  flex: none;
`;

const Failure = styled.div`
  display: flex;
  gap: ${({ theme }) => theme.space(2.5)};
  align-items: baseline;
  padding: ${({ theme }) => theme.space(2)} ${({ theme }) => theme.space(3)};
  background: ${({ theme }) => theme.badSoft};
  color: ${({ theme }) => theme.bad};
  font-size: ${({ theme }) => theme.size.sm};
  ${selectable}
  b { white-space: nowrap; }
`;

const Body = styled.div`
  flex: 1;
  min-height: 0;
`;

const Idle = styled.div`
  flex: 1;
  display: grid;
  place-content: center;
  justify-items: center;
  gap: ${({ theme }) => theme.space(4)};
  color: ${({ theme }) => theme.muted};
`;

type Tab = "events" | "annotations" | "arrival" | "resolved" | "request";

/** A resting waveform, shown before the first take. */
function Resting() {
  const theme = useTheme();
  const bars = Array.from({ length: 56 }, (_unused, index) => 6 + 26 * Math.abs(Math.sin(index * 0.42) * Math.cos(index * 0.13)) ** 1.4);
  return (
    <svg width={56 * 5} height={64} aria-hidden>
      <defs>
        <linearGradient id="resting" x1="0" x2="1">
          {theme.signal.map((colour, index) => (
            <stop key={colour} offset={index / (theme.signal.length - 1)} stopColor={colour} />
          ))}
        </linearGradient>
      </defs>
      {bars.map((half, index) => (
        <rect key={index} x={index * 5} y={32 - half} width={3} height={half * 2} rx={1.5} fill="url(#resting)" opacity={0.55} />
      ))}
    </svg>
  );
}

export function ResultPanel() {
  const run = useActiveRun();
  const store = runStore(run?.id);
  const timeline = useRef<TimelineHandle>(null);
  const [tab, setTab] = useState<Tab>("events");
  const [elapsed, setElapsed] = useState(0);
  const running = run?.status === "running";

  useEffect(() => {
    if (!running || !run) return;
    const timer = window.setInterval(() => setElapsed(Date.now() - run.startedAt), 50);
    return () => window.clearInterval(timer);
  }, [running, run?.id]);

  if (!run || !store) {
    return (
      <Panel>
        <Idle>
          <Resting />
          <Row $gap={2}>
            Synthesize ⌘↵
          </Row>
        </Idle>
      </Panel>
    );
  }
  const duration = durationOf(run, store);
  return (
    <Panel>
      <Head>
        <Eyebrow>Takes</Eyebrow>
        <Takes />
        <div style={{ flex: 1 }} />
        <Metrics run={run} duration={duration} elapsed={elapsed} />
        <Badge $tone={STATUS_TONE[run.status]}>{run.status}</Badge>
      </Head>
      {run.error && (
        <Failure>
          <b>{run.error.code}</b>
          <Mono>{run.error.message}</Mono>
        </Failure>
      )}
      <Timeline ref={timeline} run={run} store={store} />
      <TransportBar run={run} store={store} duration={duration} timeline={timeline} />
      <Tabs
        value={tab}
        onChange={setTab}
        tabs={[
          { value: "events", label: <>Events <Count>{run.events.length}</Count></> },
          { value: "annotations", label: <>Annotations <Count>{run.annotations.length}</Count></> },
          { value: "arrival", label: "Arrival" },
          { value: "resolved", label: "Resolved" },
          { value: "request", label: "Request" },
        ]}
      />
      <Body>
        {tab === "events" && <EventLog run={run} />}
        {tab === "annotations" && <AnnotationTable run={run} />}
        {tab === "arrival" && <Arrival run={run} store={store} />}
        {tab === "resolved" && <ResolvedDetails run={run} />}
        {tab === "request" && <RequestDetails run={run} />}
      </Body>
    </Panel>
  );
}
