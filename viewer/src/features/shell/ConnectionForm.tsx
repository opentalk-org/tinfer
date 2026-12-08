import { ArrowRight, LoaderCircle } from "lucide-react";
import { useState } from "react";
import styled, { keyframes } from "styled-components";

import type { Endpoints, ProbeResult } from "../../../shared/protocol";
import { useConnection } from "../../state/connection";
import { Dot } from "../../ui/Badge";
import { Button } from "../../ui/Button";
import { Field, Input, NumberInput } from "../../ui/Field";
import { Mono, Muted, Row, Truncate } from "../../ui/layout";
import { Switch } from "../../ui/Switch";

const Form = styled.form`
  display: flex;
  flex-direction: column;
  gap: ${({ theme }) => theme.space(4)};
`;

const Ports = styled.div`
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: ${({ theme }) => theme.space(2.5)};
`;

const Status = styled.div`
  display: flex;
  align-items: center;
  gap: 6px;
  height: 18px;
  font-size: ${({ theme }) => theme.size.xs};
  color: ${({ theme }) => theme.muted};
`;

const spin = keyframes`to { transform: rotate(360deg); }`;

const Spinner = styled(LoaderCircle)`
  animation: ${spin} 0.9s linear infinite;
`;

const Recent = styled.button`
  display: flex;
  align-items: center;
  gap: ${({ theme }) => theme.space(2)};
  width: 100%;
  height: 30px;
  padding: 0 ${({ theme }) => theme.space(2)};
  border: 0;
  border-radius: ${({ theme }) => theme.radius.sm};
  background: transparent;
  color: ${({ theme }) => theme.secondary};
  text-align: left;
  &:hover { background: ${({ theme }) => theme.hover}; color: ${({ theme }) => theme.fg}; }
  svg { margin-left: auto; opacity: 0; }
  &:hover svg { opacity: 1; }
`;

function PortStatus({ result }: { result: ProbeResult | undefined }) {
  if (!result) return <Status />;
  return (
    <Status>
      <Dot $tone={result.ok ? "good" : "bad"} />
      <Truncate>{result.ok ? `${result.ms.toFixed(0)} ms` : result.detail}</Truncate>
    </Status>
  );
}

/** Address of a server: one host and the three ports it listens on. */
export function ConnectionForm({ onConnected }: { onConnected?: () => void }) {
  const saved = useConnection((state) => state.endpoints);
  const status = useConnection((state) => state.status);
  const probe = useConnection((state) => state.probe);
  const recent = useConnection((state) => state.recent);
  const connect = useConnection((state) => state.connect);
  const [draft, setDraft] = useState<Endpoints>(saved);
  const set = (patch: Partial<Endpoints>) => setDraft({ ...draft, ...patch });
  const submit = async (endpoints: Endpoints) => {
    setDraft(endpoints);
    if (await connect(endpoints)) onConnected?.();
  };
  const busy = status === "connecting";
  return (
    <Form
      onSubmit={(event) => {
        event.preventDefault();
        void submit(draft);
      }}
    >
      <Field label="Host">
        <Input $mono autoFocus value={draft.host} placeholder="127.0.0.1" spellCheck={false} onChange={(event) => set({ host: event.target.value.trim() })} />
      </Field>
      <Ports>
        <Field label="gRPC">
          <NumberInput value={draft.grpcPort} min={1} max={65535} onChange={(value) => set({ grpcPort: value ?? 0 })} />
          <PortStatus result={probe?.grpc} />
        </Field>
        <Field label="HTTP · WebSocket">
          <NumberInput value={draft.httpPort} min={1} max={65535} onChange={(value) => set({ httpPort: value ?? 0 })} />
          <PortStatus result={probe?.http} />
        </Field>
        <Field label="Admin">
          <NumberInput value={draft.adminPort} min={1} max={65535} onChange={(value) => set({ adminPort: value ?? 0 })} />
          <PortStatus result={probe?.admin} />
        </Field>
      </Ports>
      <Row $justify="space-between">
        <Row $gap={2}>
          <Switch label="TLS" checked={draft.tls} onChange={(tls) => set({ tls })} />
          <Muted>TLS</Muted>
        </Row>
        <Button type="submit" $variant="primary" $size="lg" disabled={busy || !draft.host}>
          {busy ? <Spinner size={15} /> : <ArrowRight size={15} />} Connect
        </Button>
      </Row>
      {recent.length > 0 && (
        <div>
          <Muted style={{ fontSize: 12, fontWeight: 600 }}>Recent</Muted>
          {recent.map((endpoints) => (
            <Recent key={`${endpoints.host}:${endpoints.grpcPort}:${endpoints.httpPort}`} type="button" onClick={() => void submit(endpoints)}>
              <Mono>{endpoints.host}</Mono>
              <Muted>
                <Mono>{endpoints.grpcPort} · {endpoints.httpPort} · {endpoints.adminPort}</Mono>
              </Muted>
              <ArrowRight size={13} />
            </Recent>
          ))}
        </div>
      )}
    </Form>
  );
}
