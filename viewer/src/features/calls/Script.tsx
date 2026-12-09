import { Plus, X } from "lucide-react";
import styled from "styled-components";

import { useCalls, type Step } from "../../state/calls";
import { Button, IconButton } from "../../ui/Button";
import { Field, Input, NumberInput } from "../../ui/Field";
import { Col, Eyebrow, Row } from "../../ui/layout";

const Line = styled.div`
  display: grid;
  grid-template-columns: 92px minmax(0, 1fr) 52px 26px;
  gap: ${({ theme }) => theme.space(1.5)};
  align-items: center;
`;

const Pair = styled.div`
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: ${({ theme }) => theme.space(3)};
`;

/** What a call sends, in order, and how many calls run for how long. */
export function Script() {
  const { settings, change, running } = useCalls();
  const { script } = settings;
  const edit = (index: number, step: Partial<Step>) => change({ script: script.map((old, at) => (at === index ? { ...old, ...step } : old)) });
  const number = (key: "calls" | "seconds" | "callerShare" | "callerSpread" | "staggerSeconds", label: string, min: number, max: number) => (
    <Field label={label}>
      <NumberInput value={settings[key]} min={min} max={max} disabled={running} onChange={(value) => value !== undefined && change({ [key]: Math.max(min, Math.min(max, value)) })} />
    </Field>
  );
  return (
    <Col $gap={4}>
      <Col $gap={1.5}>
        <Row $justify="space-between">
          <Eyebrow>Requests of a call</Eyebrow>
          <Button $variant="ghost" $size="sm" disabled={running} onClick={() => change({ script: [...script, { label: "Reply", text: "", times: 1 }] })}>
            <Plus size={12} /> Add
          </Button>
        </Row>
        {script.map((step, index) => (
          <Line key={index}>
            <Input value={step.label} placeholder="Name" disabled={running} onChange={(event) => edit(index, { label: event.target.value })} />
            <Input value={step.text} placeholder="Random preset" disabled={running} onChange={(event) => edit(index, { text: event.target.value })} />
            <NumberInput value={step.times} min={1} max={99} disabled={running} onChange={(times) => times !== undefined && edit(index, { times: Math.max(1, Math.round(times)) })} />
            <IconButton $variant="ghost" $size="sm" aria-label="Remove" disabled={running || script.length === 1} onClick={() => change({ script: script.filter((_, at) => at !== index) })}>
              <X size={12} />
            </IconButton>
          </Line>
        ))}
      </Col>
      <Pair>
        {number("calls", "Calls at once", 1, 2000)}
        {number("seconds", "Seconds", 5, 3600)}
        {number("callerShare", "Caller's share of the time, %", 0, 95)}
        {number("callerSpread", "Variation of the caller's time, %", 0, 200)}
        {number("staggerSeconds", "Start spread, s", 0, 120)}
      </Pair>
    </Col>
  );
}
