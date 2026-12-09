import { Play, Square } from "lucide-react";
import { useMemo, useState } from "react";
import styled, { useTheme } from "styled-components";

import { useCalls } from "../../state/calls";
import { Button } from "../../ui/Button";
import { Segmented } from "../../ui/Segmented";
import { Card, Mono, Muted, Scroll } from "../../ui/layout";
import { CallGrid, CallKey } from "./CallGrid";
import { TimeChart, type Series } from "./TimeChart";
import { LoadChart } from "./LoadChart";
import { useLintContext } from "../studio/use-lint-context";
import { Script } from "./Script";
import { buckets, summary, type Summary } from "./stats";

const Page = styled.div`
  display: grid;
  grid-template-columns: 440px minmax(0, 1.1fr) minmax(0, 1fr);
  grid-template-rows: auto minmax(0, 1.2fr) minmax(0, 0.7fr) minmax(0, 1fr);
  gap: ${({ theme }) => theme.space(3)};
  height: 100%;
  padding: ${({ theme }) => theme.space(3)};
`;

const Pane = styled(Card)`
  display: flex;
  flex-direction: column;
  min-height: 0;
  overflow: hidden;
`;

const Head = styled.div`
  display: flex;
  align-items: center;
  justify-content: space-between;
  height: 44px;
  padding: 0 ${({ theme }) => theme.space(3)} 0 ${({ theme }) => theme.space(4)};
  border-bottom: 1px solid ${({ theme }) => theme.line};
  font-weight: 600;
  flex: none;
`;

const Tiles = styled(Card)`
  display: flex;
  gap: ${({ theme }) => theme.space(8)};
  padding: ${({ theme }) => theme.space(3)} ${({ theme }) => theme.space(4)};
`;

const Tile = styled.div<{ $tone?: "bad" | "warn" }>`
  display: flex;
  flex-direction: column;
  gap: 2px;
  font-size: ${({ theme }) => theme.size.sm};
  color: ${({ theme }) => theme.muted};
  b { font-family: ${({ theme }) => theme.font.mono}; font-size: ${({ theme }) => theme.size.xl}; font-variant-numeric: tabular-nums; color: ${({ theme, $tone }) => ($tone ? theme[$tone] : theme.fg)}; }
`;

const Table = styled.table`
  width: 100%;
  border-collapse: collapse;
  font-size: ${({ theme }) => theme.size.sm};
  th, td { padding: ${({ theme }) => theme.space(1.5)} ${({ theme }) => theme.space(3)}; text-align: right; white-space: nowrap; }
  th { color: ${({ theme }) => theme.muted}; font-weight: 500; position: sticky; top: 0; background: ${({ theme }) => theme.surface}; }
  th:first-child, td:first-child { text-align: left; }
  tbody tr { border-top: 1px solid ${({ theme }) => theme.line}; }
`;

const Failure = styled.div`
  padding: ${({ theme }) => theme.space(2)} ${({ theme }) => theme.space(3)};
  border-top: 1px solid ${({ theme }) => theme.line};
  font-size: ${({ theme }) => theme.size.sm};
  color: ${({ theme }) => theme.bad};
  user-select: text;
  overflow-wrap: anywhere;
`;

const ms = (value: number | null) => (value === null ? "—" : value.toFixed(0));

function StepRow({ label, of }: { label: string; of: Summary }) {
  return (
    <tr>
      <td>{label}</td>
      {[String(of.requests), ms(of.p50), ms(of.p95), ms(of.max), String(of.stalled), String(of.errors)].map((value, index) => (
        <td key={index}><Mono>{value}</Mono></td>
      ))}
    </tr>
  );
}

/** Simulated phone calls against the server, and how fast their audio starts. */
export function CallsView() {
  const theme = useTheme();
  const [axis, setAxis] = useState<"time" | "load">("time");
  const [side, setSide] = useState<"local" | "server">("local");
  const { settings, running, samples, serverSamples, lines, labels, startedAt, endedAt, start, stop } = useCalls();
  const context = useLintContext();
  const logged = settings.serverLog.trim() !== "";
  // The tiles and the charts show one side's measurements; the grid and the table are of the
  // calls made here, which the server's log cannot be matched to.
  const shown = logged && side === "server" ? serverSamples : samples;
  const all = useMemo(() => summary(shown), [shown]);
  const series = useMemo(() => buckets(shown, Math.max(1, Math.round(settings.seconds / 120))), [shown, settings.seconds]);
  const steps = useMemo(() => labels.map((label, step) => ({ label, of: summary(samples.filter((sample) => sample.step === step)) })), [samples, labels]);
  const latency: Series[] = [["p95", theme.series[1], (bucket) => bucket.p95], ["p50", theme.series[0], (bucket) => bucket.p50]];
  const rate: Series[] = [["Requests", theme.series[0], (bucket) => bucket.rate]];
  const failures = useMemo(() => {
    const counts = new Map<string, number>();
    for (const sample of samples) if (sample.error !== null) counts.set(sample.error, (counts.get(sample.error) ?? 0) + 1);
    return [...counts.entries()].sort((left, right) => right[1] - left[1]);
  }, [samples]);
  const elapsed = ((endedAt ?? performance.now()) - startedAt) / 1000;
  const tiles: [string, string, ("bad" | "warn")?][] = [
    ["Requests", String(all.requests)],
    ["Per second", all.requests > 0 ? (all.requests / elapsed).toFixed(1) : "—"],
    ["First audio p50, ms", ms(all.p50)],
    ["First audio p95, ms", ms(all.p95)],
    ["Slower than playback", String(all.stalled), all.stalled > 0 ? "warn" : undefined],
    ["Errors", String(all.errors), all.errors > 0 ? "bad" : undefined],
  ];
  return (
    <Page>
      <Pane style={{ gridRow: "1 / -1" }}>
        <Head>
          Calls
          {running ? (
            <Button $variant="danger" $size="sm" onClick={stop}><Square size={11} fill="currentColor" /> Stop</Button>
          ) : (
            <Button $variant="primary" $size="sm" onClick={() => start(context)}><Play size={11} fill="currentColor" /> Start</Button>
          )}
        </Head>
        <Scroll style={{ padding: 16 }}>
          <Script />
        </Scroll>
      </Pane>
      <Tiles style={{ gridColumn: "2 / -1" }}>
        {tiles.map(([name, value, tone]) => (
          <Tile key={name} $tone={tone}>
            {name}
            <b>{value}</b>
          </Tile>
        ))}
        {logged && (
          <div style={{ marginLeft: "auto", alignSelf: "center" }}>
            <Segmented value={side} onChange={setSide} options={[{ value: "local", label: "Local" }, { value: "server", label: "Server" }]} />
          </div>
        )}
      </Tiles>
      <Pane style={{ gridColumn: "2 / -1" }}>
        <Head>
          First audio
          <Segmented value={axis} onChange={setAxis} options={[{ value: "time", label: "Over time" }, { value: "load", label: "By requests/s" }]} />
        </Head>
        {axis === "time" ? (
          <TimeChart buckets={series} seconds={settings.seconds} series={latency} unit="ms" floor={100} label="Time to first audio" />
        ) : (
          <LoadChart buckets={series} series={latency} />
        )}
      </Pane>
      <Pane style={{ gridColumn: "2 / -1" }}>
        <Head>Requests <Muted style={{ fontWeight: 400 }}>per second, by request start</Muted></Head>
        <TimeChart buckets={series} seconds={settings.seconds} series={rate} unit="/s" floor={1} label="Requests per second" />
      </Pane>
      <Pane>
        <CallKey />
        <Scroll>
          <CallGrid lines={lines} labels={labels} />
        </Scroll>
      </Pane>
      <Pane>
        <Scroll>
          <Table>
            <thead>
              <tr>{["Request", "Count", "p50 ms", "p95 ms", "Max ms", "Slow", "Errors"].map((name) => <th key={name}>{name}</th>)}</tr>
            </thead>
            <tbody>
              {steps.map((step, index) => <StepRow key={index} label={`${index + 1}. ${step.label}`} of={step.of} />)}
            </tbody>
          </Table>
          {failures.map(([message, count]) => (
            <Failure key={message}><Mono>{count} ×</Mono> {message}</Failure>
          ))}
        </Scroll>
      </Pane>
    </Page>
  );
}
