import { CircleAlert, Eraser, Play, RotateCcw, Square, TriangleAlert } from "lucide-react";
import { useState } from "react";
import styled from "styled-components";

import type { GrpcMethod, HttpEndpoint } from "../../../shared/protocol";
import { Editor } from "../../editor/Editor";
import { byteLength } from "../../speech/bytes";
import { SUPPORT_TONE, supportOf } from "../../speech/features";
import type { LintResult } from "../../speech/lint";
import { stripTags } from "../../speech/scan";
import { starterDocument } from "../../speech/starter";
import { useConnection, useTarget } from "../../state/connection";
import { useDocument } from "../../state/document";
import { useRequest, type Transport } from "../../state/request";
import { useActiveRun, useRuns } from "../../state/runs";
import { Badge } from "../../ui/Badge";
import { IconButton } from "../../ui/Button";
import { Mono, Muted, Spacer } from "../../ui/layout";
import { Segmented } from "../../ui/Segmented";
import { Tooltip } from "../../ui/Tooltip";
import { PresetMenu } from "./PresetMenu";
import { useLintContext } from "./use-lint-context";

const Panel = styled.section`
  flex: 1;
  display: flex;
  flex-direction: column;
  min-height: 0;
  background: ${({ theme }) => theme.surface};
  border: 1px solid ${({ theme }) => theme.line};
  border-radius: ${({ theme }) => theme.radius.lg};
  box-shadow: ${({ theme }) => theme.lift};
  overflow: hidden;
  transition: border-color 160ms;
  &:focus-within { border-color: ${({ theme }) => theme.strong}; }
`;

const Head = styled.div`
  display: flex;
  align-items: center;
  gap: ${({ theme }) => theme.space(2)};
  height: 44px;
  padding: 0 ${({ theme }) => theme.space(2)} 0 ${({ theme }) => theme.space(2.5)};
  border-bottom: 1px solid ${({ theme }) => theme.line};
  flex: none;
`;

const Foot = styled.div`
  display: flex;
  align-items: center;
  gap: ${({ theme }) => theme.space(2.5)};
  min-height: 52px;
  padding: ${({ theme }) => theme.space(2)} ${({ theme }) => theme.space(2.5)} ${({ theme }) => theme.space(2)} ${({ theme }) => theme.space(3)};
  border-top: 1px solid ${({ theme }) => theme.line};
  flex: none;
`;

const Used = styled.div`
  display: flex;
  gap: ${({ theme }) => theme.space(3)};
  min-width: 0;
  overflow: hidden;
  mask-image: linear-gradient(to right, black calc(100% - 28px), transparent);
`;

const Go = styled.button`
  display: inline-flex;
  align-items: center;
  gap: ${({ theme }) => theme.space(2)};
  flex: none;
  height: 36px;
  padding: 0 ${({ theme }) => theme.space(3)} 0 ${({ theme }) => theme.space(3.5)};
  border: 0;
  border-radius: ${({ theme }) => theme.radius.md};
  background: ${({ theme }) => theme.fg};
  color: ${({ theme }) => theme.canvas};
  font-size: ${({ theme }) => theme.size.md};
  font-weight: 600;
  letter-spacing: -0.005em;
  transition: opacity 120ms, transform 80ms;
  &:hover:not(:disabled) { opacity: 0.88; }
  &:active:not(:disabled) { transform: translateY(0.5px); }
  &:disabled { opacity: 0.35; cursor: not-allowed; }
`;

const Stop = styled(Go)`
  background: ${({ theme }) => theme.badSoft};
  color: ${({ theme }) => theme.bad};
`;

const Keys = styled.span`
  margin-left: ${({ theme }) => theme.space(1.5)};
  font-size: ${({ theme }) => theme.size.sm};
  font-weight: 500;
  opacity: 0.5;
  letter-spacing: 0.08em;
`;

const METHODS: { value: GrpcMethod; label: string }[] = [
  { value: "unary", label: "Unary" },
  { value: "stream", label: "Stream" },
  { value: "incremental", label: "Incremental" },
];

const ENDPOINTS: { value: HttpEndpoint; label: string }[] = [
  { value: "full", label: "Full" },
  { value: "stream", label: "Stream" },
  { value: "timestamps", label: "Timed" },
  { value: "stream-timestamps", label: "Timed stream" },
];

function sizeLabel(bytes: number, limit: number | undefined): string {
  const amount = bytes < 1024 ? `${bytes} B` : `${(bytes / 1024).toFixed(1)} kB`;
  return limit ? `${amount} / ${Math.round(limit / 1024 / 1024)} MB` : amount;
}

/** Where a request is written and sent. */
export function Composer() {
  const { capabilities, defaultLanguage } = useTarget();
  const probe = useConnection((state) => state.probe);
  const { transport, grpc, web, setTransport, setGrpc, setWeb } = useRequest();
  const document = useDocument();
  const start = useRuns((state) => state.start);
  const cancel = useRuns((state) => state.cancel);
  const running = useActiveRun()?.status === "running";
  const context = useLintContext();
  const [lint, setLint] = useState<LintResult>({ problems: [], used: [] });
  const markup = transport === "grpc";
  const text = markup ? document.ssml : document.plain;
  const errors = lint.problems.filter((problem) => problem.severity === "error").length;
  const warnings = lint.problems.length - errors;
  const limit = markup ? ((capabilities?.constraints.limits as { xml_bytes?: number } | undefined)?.xml_bytes) : undefined;

  const pick = (next: Transport) => {
    if (next !== "grpc" && !document.plain.trim()) document.setPlain(stripTags(document.ssml));
    setTransport(next);
  };

  return (
    <Panel>
      <Head>
        <Segmented
          value={transport}
          onChange={pick}
          options={[
            { value: "grpc", label: "gRPC", disabled: probe ? !probe.grpc.ok : false },
            { value: "http", label: "HTTP", disabled: probe ? !probe.http.ok : false },
            { value: "ws", label: "WebSocket", disabled: probe ? !probe.http.ok : false },
          ]}
        />
        {transport === "grpc" && <Segmented value={grpc.method} onChange={(method) => setGrpc({ method })} options={METHODS} />}
        {transport === "http" && <Segmented value={web.httpEndpoint} onChange={(httpEndpoint) => setWeb({ httpEndpoint })} options={ENDPOINTS} />}
        <Spacer />
        <Muted style={{ fontSize: 12 }}>{markup ? "SSML" : "Plain text"}</Muted>
        <PresetMenu markup={markup} value={text} onPick={markup ? document.setSsml : document.setPlain} context={context} />
        {markup ? (
          <Tooltip content="Starter document">
            <IconButton $variant="ghost" $size="sm" aria-label="Starter document" onClick={() => document.setSsml(starterDocument(defaultLanguage))}>
              <RotateCcw size={13} />
            </IconButton>
          </Tooltip>
        ) : (
          <Tooltip content="Text from SSML">
            <IconButton $variant="ghost" $size="sm" aria-label="Text from SSML" onClick={() => document.setPlain(stripTags(document.ssml))}>
              <Eraser size={13} />
            </IconButton>
          </Tooltip>
        )}
      </Head>
      <Editor
        value={text}
        onChange={markup ? document.setSsml : document.setPlain}
        mode={markup ? "ssml" : "plain"}
        context={context}
        onLint={setLint}
        onSubmit={() => void start()}
        onReady={document.setEditor}
      />
      <Foot>
        {errors > 0 && <Badge $tone="bad"><CircleAlert size={11} /> {errors}</Badge>}
        {warnings > 0 && <Badge $tone="warn"><TriangleAlert size={11} /> {warnings}</Badge>}
        <Mono style={{ fontSize: 11.5, opacity: 0.7, whiteSpace: "nowrap" }}>{sizeLabel(byteLength(text), limit)}</Mono>
        <Used>
          {lint.used.map((feature) => {
            const { support } = supportOf(capabilities, feature);
            return (
              <Badge key={feature} $tone={SUPPORT_TONE[support]} title={support}>
                <Mono>{feature}</Mono>
              </Badge>
            );
          })}
        </Used>
        <Spacer />
        {running ? (
          <Stop onClick={cancel}>
            <Square size={11} fill="currentColor" /> Stop
          </Stop>
        ) : (
          <Go disabled={!text.trim()} onClick={() => void start()}>
            <Play size={12} fill="currentColor" /> Synthesize
            <Keys>⌘↵</Keys>
          </Go>
        )}
      </Foot>
    </Panel>
  );
}
