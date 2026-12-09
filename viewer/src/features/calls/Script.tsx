import { ArrowDown, ArrowUp, Plus, X } from "lucide-react";
import styled from "styled-components";

import { useTarget } from "../../state/connection";
import { expectedRate, textsOf, useCalls, type CallSettings, type Step } from "../../state/calls";
import { Button, IconButton } from "../../ui/Button";
import { Input, NumberInput, TextArea } from "../../ui/Field";
import { Col, Eyebrow, Mono, Muted, Row, Spacer } from "../../ui/layout";
import { Segmented } from "../../ui/Segmented";
import { Slider } from "../../ui/Slider";

const Card = styled.div`
  display: flex;
  flex-direction: column;
  gap: ${({ theme }) => theme.space(2)};
  padding: ${({ theme }) => theme.space(2.5)};
  background: ${({ theme }) => theme.rail};
  border: 1px solid ${({ theme }) => theme.line};
  border-radius: ${({ theme }) => theme.radius.md};
`;

const Order = styled(Mono)`
  flex: none;
  width: 18px;
  color: ${({ theme }) => theme.muted};
`;

const Title = styled(Input)`
  flex: 1;
  background: transparent;
  border-color: transparent;
  font-weight: 600;
  padding: 0 ${({ theme }) => theme.space(1.5)};
`;

const Times = styled.label`
  display: flex;
  align-items: center;
  gap: ${({ theme }) => theme.space(1.5)};
  font-size: ${({ theme }) => theme.size.sm};
  color: ${({ theme }) => theme.muted};
  input { width: 48px; text-align: center; }
`;

const Setting = styled.div`
  display: grid;
  grid-template-columns: 132px minmax(0, 1fr) 64px;
  align-items: center;
  gap: ${({ theme }) => theme.space(3)};
  font-size: ${({ theme }) => theme.size.sm};
  color: ${({ theme }) => theme.secondary};
`;

const Value = styled(Mono)`
  text-align: right;
  color: ${({ theme }) => theme.fg};
  small { font-size: 1em; color: ${({ theme }) => theme.muted}; margin-left: 2px; }
`;

type Numeric = Exclude<keyof CallSettings, "script">;

const SETTINGS: { key: Numeric; label: string; unit: string; min: number; max: number; step: number }[] = [
  { key: "calls", label: "Calls at once", unit: "", min: 1, max: 500, step: 1 },
  { key: "seconds", label: "Duration", unit: "s", min: 10, max: 600, step: 10 },
  { key: "callerShare", label: "Caller talks", unit: "%", min: 0, max: 90, step: 5 },
  { key: "callerSpread", label: "Variation", unit: "%", min: 0, max: 200, step: 10 },
  { key: "staggerSeconds", label: "Start spread", unit: "s", min: 0, max: 60, step: 1 },
];

/** What a call sends, in order, and how many calls run for how long. */
export function Script() {
  const { settings, change, running } = useCalls();
  const { defaultLanguage } = useTarget();
  const { script } = settings;
  const edit = (index: number, step: Partial<Step>) => change({ script: script.map((old, at) => (at === index ? { ...old, ...step } : old)) });
  const move = (index: number, by: number) => {
    const next = [...script];
    [next[index], next[index + by]] = [next[index + by], next[index]];
    change({ script: next });
  };
  return (
    <Col $gap={5}>
      <Col $gap={2}>
        <Eyebrow>Requests of a call, in order</Eyebrow>
        {script.map((step, index) => (
          <Card key={index}>
            <Row $gap={1}>
              <Order>{index + 1}</Order>
              <Title value={step.label} placeholder="Name" disabled={running} onChange={(event) => edit(index, { label: event.target.value })} />
              <Times>
                ×
                <NumberInput value={step.times} min={1} max={99} disabled={running} onChange={(times) => times !== undefined && edit(index, { times: Math.max(1, Math.round(times)) })} />
              </Times>
              <IconButton $variant="ghost" $size="sm" aria-label="Earlier" disabled={running || index === 0} onClick={() => move(index, -1)}><ArrowUp size={12} /></IconButton>
              <IconButton $variant="ghost" $size="sm" aria-label="Later" disabled={running || index === script.length - 1} onClick={() => move(index, 1)}><ArrowDown size={12} /></IconButton>
              <IconButton $variant="ghost" $size="sm" aria-label="Remove" disabled={running || script.length === 1} onClick={() => change({ script: script.filter((_, at) => at !== index) })}><X size={12} /></IconButton>
            </Row>
            <Row>
              <Segmented value={step.random ? "random" : "text"} onChange={(kind) => edit(index, { random: kind === "random" })} options={[{ value: "text", label: "Text" }, { value: "random", label: "Random preset" }]} />
              <Spacer />
              <Muted style={{ fontSize: 12 }}>{step.random ? `${textsOf(step, defaultLanguage).length} presets` : `${step.text.trim().length} characters`}</Muted>
            </Row>
            {!step.random && <TextArea value={step.text} rows={2} disabled={running} onChange={(event) => edit(index, { text: event.target.value })} />}
          </Card>
        ))}
        <Button $variant="secondary" $size="sm" disabled={running} style={{ alignSelf: "flex-start" }} onClick={() => change({ script: [...script, { label: "Reply", random: true, text: "", times: 1 }] })}>
          <Plus size={12} /> Request
        </Button>
      </Col>
      <Col $gap={2.5}>
        <Row $justify="space-between">
          <Eyebrow>Load</Eyebrow>
          <Muted style={{ fontSize: 12 }}>About <Mono>{expectedRate(settings, defaultLanguage).toFixed(1)}</Mono> requests/s</Muted>
        </Row>
        {SETTINGS.map(({ key, label, unit, min, max, step }) => (
          <Setting key={key}>
            {label}
            <Slider value={settings[key]} min={min} max={max} step={step} label={label} onChange={(value) => !running && change({ [key]: value })} />
            <Value>{settings[key]}{unit && <small>{unit}</small>}</Value>
          </Setting>
        ))}
      </Col>
    </Col>
  );
}
