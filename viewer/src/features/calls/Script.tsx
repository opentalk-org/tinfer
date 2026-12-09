import { ArrowDown, ArrowUp, Plus, X } from "lucide-react";
import styled from "styled-components";

import { Editor } from "../../editor/Editor";
import { useConnection, useTarget } from "../../state/connection";
import { expectedRate, sendsMarkup, textsOf, useCalls, type CallSettings, type Step } from "../../state/calls";
import { useRequest } from "../../state/request";
import { Button, IconButton } from "../../ui/Button";
import { Input, NumberInput } from "../../ui/Field";
import { Col, Eyebrow, Mono, Muted, Row, Spacer } from "../../ui/layout";
import { Segmented } from "../../ui/Segmented";
import { Select } from "../../ui/Select";
import { PresetMenu } from "../studio/PresetMenu";
import { useLintContext } from "../studio/use-lint-context";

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

/** The same editor as the studio's, at the height of a few lines. */
const Message = styled.div`
  display: flex;
  height: 132px;
  overflow: hidden;
  background: ${({ theme }) => theme.surface};
  border: 1px solid ${({ theme }) => theme.line};
  border-radius: ${({ theme }) => theme.radius.sm};
`;

const Settings = styled.div`
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(150px, 1fr));
  gap: ${({ theme }) => theme.space(3)};
`;

const Setting = styled.label`
  display: flex;
  flex-direction: column;
  gap: ${({ theme }) => theme.space(1.5)};
  font-size: ${({ theme }) => theme.size.sm};
  color: ${({ theme }) => theme.secondary};
`;

/** A card's editor reports nothing to the rest of the view. */
const ignore = () => undefined;

type Numeric = Exclude<keyof CallSettings, "script" | "randomVoice" | "serverLog">;

const SETTINGS: { key: Numeric; label: string; min: number; max: number; step: number }[] = [
  { key: "calls", label: "Calls at once", min: 1, max: 500, step: 1 },
  { key: "seconds", label: "Duration, s", min: 10, max: 600, step: 10 },
  { key: "callerShare", label: "Caller talks, %", min: 0, max: 90, step: 5 },
  { key: "callerSpread", label: "Variation, %", min: 0, max: 200, step: 10 },
  { key: "staggerSeconds", label: "Start spread, s", min: 0, max: 60, step: 1 },
];

/** What a call sends, in order, and how many calls run for how long. */
export function Script() {
  const { settings, change, running } = useCalls();
  const { model, voice, voices, defaultLanguage } = useTarget();
  const models = useConnection((state) => state.catalog.models);
  const setModel = useConnection((state) => state.setModel);
  const setVoice = useConnection((state) => state.setVoice);
  const context = useLintContext();
  // Read so the cards follow the endpoint the requests go to.
  useRequest((state) => state.transport);
  const markup = sendsMarkup();
  const { script } = settings;
  const edit = (index: number, step: Partial<Step>) => change({ script: script.map((old, at) => (at === index ? { ...old, ...step } : old)) });
  const move = (index: number, by: number) => {
    const next = [...script];
    [next[index], next[index + by]] = [next[index + by], next[index]];
    change({ script: next });
  };
  const write = (index: number, text: string) => edit(index, markup ? { ssml: text } : { plain: text });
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
              {step.random ? (
                <Muted style={{ fontSize: 12 }}>{textsOf(step, defaultLanguage, context).length} presets</Muted>
              ) : (
                <PresetMenu markup={markup} value={markup ? step.ssml : step.plain} onPick={(text) => write(index, text)} context={context} />
              )}
            </Row>
            {!step.random && (
              <Message>
                <Editor value={markup ? step.ssml : step.plain} onChange={(text) => write(index, text)} mode={markup ? "ssml" : "plain"} context={context} onLint={ignore} onSubmit={ignore} onReady={ignore} />
              </Message>
            )}
          </Card>
        ))}
        <Button $variant="secondary" $size="sm" disabled={running} style={{ alignSelf: "flex-start" }} onClick={() => change({ script: [...script, { label: "Reply", random: true, ssml: "", plain: "", times: 1 }] })}>
          <Plus size={12} /> Request
        </Button>
      </Col>
      <Col $gap={2.5}>
        <Eyebrow>Model and voice</Eyebrow>
        <Select value={model} onChange={(next) => !running && setModel(next)} options={models.map((candidate) => ({ value: candidate.id, label: <Mono>{candidate.id}</Mono> }))} />
        <Row>
          <Segmented value={settings.randomVoice ? "random" : "single"} onChange={(kind) => !running && change({ randomVoice: kind === "random" })} options={[{ value: "single", label: "Single voice" }, { value: "random", label: "Random voice" }]} />
          <Spacer />
          {settings.randomVoice && <Muted style={{ fontSize: 12 }}>{voices.length} voices</Muted>}
        </Row>
        {!settings.randomVoice && <Select value={voice} onChange={(next) => !running && setVoice(next)} options={voices.map((candidate) => ({ value: candidate, label: <Mono>{candidate}</Mono> }))} />}
      </Col>
      <Col $gap={2.5}>
        <Row $justify="space-between">
          <Eyebrow>Load</Eyebrow>
          <Muted style={{ fontSize: 12 }}>About <Mono>{expectedRate(settings, defaultLanguage, context).toFixed(1)}</Mono> requests/s</Muted>
        </Row>
        <Settings>
          {SETTINGS.map(({ key, label, min, max, step }) => (
            <Setting key={key}>
              {label}
              <NumberInput value={settings[key]} min={min} max={max} step={step} disabled={running} onChange={(value) => value !== undefined && change({ [key]: Math.min(max, Math.max(min, value)) })} />
            </Setting>
          ))}
        </Settings>
      </Col>
      <Col $gap={2.5}>
        <Eyebrow>Server log URL</Eyebrow>
        <Input $mono value={settings.serverLog} placeholder="http://host:port/server.log" disabled={running} onChange={(event) => change({ serverLog: event.target.value })} />
      </Col>
    </Col>
  );
}
