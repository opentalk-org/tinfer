import { Copy, Power, RefreshCw, Upload } from "lucide-react";
import { useEffect, useState } from "react";
import styled from "styled-components";

import type { Instance, ModelConfig } from "../../../shared/protocol";
import { Badge } from "../../ui/Badge";
import { Button } from "../../ui/Button";
import { Field, Input, NumberInput } from "../../ui/Field";
import { Col, Mono, Row, Scroll, Spacer } from "../../ui/layout";
import { Select } from "../../ui/Select";
import { useAdmin } from "./admin";
import { SettingsEditor } from "./SettingsEditor";

const Head = styled.div`
  display: flex;
  align-items: center;
  gap: ${({ theme }) => theme.space(2)};
  height: 44px;
  padding: 0 ${({ theme }) => theme.space(4)};
  border-bottom: 1px solid ${({ theme }) => theme.line};
  font-weight: 600;
  flex: none;
`;

const Foot = styled.div`
  display: flex;
  align-items: flex-end;
  gap: ${({ theme }) => theme.space(2)};
  padding: ${({ theme }) => theme.space(3)} ${({ theme }) => theme.space(4)};
  border-top: 1px solid ${({ theme }) => theme.line};
  flex: none;
`;

const Pair = styled.div`
  display: grid;
  grid-template-columns: minmax(0, 1fr) minmax(0, 1fr);
  gap: ${({ theme }) => theme.space(3)};
`;

const KINDS = ["styletts2", "stub", "stub-incremental"];

interface Props {
  /** The serving instance being edited, or null when composing a new one. */
  instance: Instance | null;
  initial: ModelConfig;
  onDuplicate: (config: ModelConfig) => void;
  /** Called with the id of a model this editor just loaded. */
  onLoaded: (id: string) => void;
}

/** One model's configuration, with the lifecycle actions that apply to it. */
export function ModelEditor({ instance, initial, onDuplicate, onLoaded }: Props) {
  const [draft, setDraft] = useState(initial);
  const [drainMs, setDrainMs] = useState(30000);
  const { busy, load, reload, unload } = useAdmin();
  const set = (patch: Partial<ModelConfig>) => setDraft({ ...draft, ...patch });
  const changed = JSON.stringify(draft) !== JSON.stringify(initial);
  const valid = draft.id !== "" && draft.model !== "" && draft.path !== "" && draft.max_batch > 0 && draft.max_streams > 0;

  useEffect(() => setDraft(initial), [initial]);

  return (
    <>
      <Head>
        {instance ? <Mono>{instance.config.id}</Mono> : "New model"}
        {instance && changed && <Badge $tone="accent">edited</Badge>}
        <Spacer />
        {instance && (
          <Button $variant="ghost" $size="sm" onClick={() => onDuplicate({ ...draft, id: `${draft.id}-copy` })}>
            <Copy size={12} /> Duplicate
          </Button>
        )}
      </Head>
      <Scroll style={{ flex: 1 }}>
        <Col $gap={3} style={{ padding: 16 }}>
          <Pair>
            <Field label="Id">
              <Input $mono value={draft.id} disabled={!!instance} spellCheck={false} onChange={(event) => set({ id: event.target.value })} />
            </Field>
            <Field label="Model">
              <Select value={draft.model} custom onChange={(model) => set({ model })} options={KINDS.map((value) => ({ value, label: <Mono>{value}</Mono> }))} />
            </Field>
          </Pair>
          <Field label="Path">
            <Input $mono value={draft.path} spellCheck={false} placeholder="artifacts/models/…" onChange={(event) => set({ path: event.target.value })} />
          </Field>
          <Pair>
            <Field label="Device">
              <Select value={draft.device} custom onChange={(device) => set({ device })} options={["cuda:0", "cuda:1", "auto", "cpu"].map((value) => ({ value, label: <Mono>{value}</Mono> }))} />
            </Field>
            <Pair>
              <Field label="Max batch">
                <NumberInput value={draft.max_batch} min={1} onChange={(value) => set({ max_batch: value ?? 0 })} />
              </Field>
              <Field label="Max streams">
                <NumberInput value={draft.max_streams} min={1} onChange={(value) => set({ max_streams: value ?? 0 })} />
              </Field>
            </Pair>
          </Pair>
          <SettingsEditor value={draft.settings} onChange={(settings) => set({ settings })} />
        </Col>
      </Scroll>
      <Foot>
        {instance && (
          <div style={{ width: 132 }}>
            <Field label="Drain timeout ms">
              <NumberInput value={drainMs} min={0} step={1000} onChange={(value) => setDrainMs(value ?? 0)} />
            </Field>
          </div>
        )}
        <Spacer />
        {busy && <Row $gap={2} style={{ height: 30 }}><Badge $tone="accent">{busy}</Badge></Row>}
        {instance ? (
          <>
            <Button $variant="danger" disabled={!!busy} onClick={() => void unload(instance.config.id, drainMs)}>
              <Power size={13} /> Unload
            </Button>
            <Button $variant="primary" disabled={!!busy || !valid} onClick={() => void reload(draft, drainMs)}>
              <RefreshCw size={13} /> {changed ? "Apply and reload" : "Reload"}
            </Button>
          </>
        ) : (
          <Button $variant="primary" disabled={!!busy || !valid} onClick={() => void load(draft).then((loaded) => loaded && onLoaded(draft.id))}>
            <Upload size={13} /> Load
          </Button>
        )}
      </Foot>
    </>
  );
}
