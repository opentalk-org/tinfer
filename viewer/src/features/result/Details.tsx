import { Copy } from "lucide-react";
import styled from "styled-components";

import { SUPPORT_TONE, type Support } from "../../speech/features";
import type { Run } from "../../state/run-model";
import { Badge } from "../../ui/Badge";
import { Button } from "../../ui/Button";
import { Code, JsonView } from "../../ui/JsonView";
import { Eyebrow, Mono, Row, Scroll } from "../../ui/layout";
import { toast } from "../../ui/Toast";
import { commandOf, payloadOf } from "./command";

const Columns = styled.div`
  display: grid;
  grid-template-columns: minmax(0, 1fr) minmax(0, 1fr);
  height: 100%;
  min-height: 0;
  & > div + div { border-left: 1px solid ${({ theme }) => theme.line}; }
`;

const Head = styled(Row)`
  height: 32px;
  padding: 0 ${({ theme }) => theme.space(3)};
  border-bottom: 1px solid ${({ theme }) => theme.line};
  justify-content: space-between;
  position: sticky;
  top: 0;
  background: ${({ theme }) => theme.surface};
`;

const Applied = styled.div`
  display: flex;
  flex-wrap: wrap;
  gap: ${({ theme }) => theme.space(1.5)};
  padding: ${({ theme }) => theme.space(3)};
`;

async function copy(text: string): Promise<void> {
  await navigator.clipboard.writeText(text);
  toast("good", "Copied");
}

/** What was sent, and a command that sends it again. */
export function RequestDetails({ run }: { run: Run }) {
  const command = commandOf(run.spec);
  const payload = payloadOf(run.spec);
  return (
    <Columns>
      <Scroll>
        <Head>
          <Eyebrow>Payload</Eyebrow>
          <Button $variant="ghost" $size="sm" onClick={() => void copy(JSON.stringify(payload, null, 2))}>
            <Copy size={12} /> Copy
          </Button>
        </Head>
        <JsonView value={payload} />
      </Scroll>
      <Scroll>
        <Head>
          <Eyebrow>Command</Eyebrow>
          <Button $variant="ghost" $size="sm" onClick={() => void copy(command)}>
            <Copy size={12} /> Copy
          </Button>
        </Head>
        <Code>{command}</Code>
      </Scroll>
    </Columns>
  );
}

/** What the server resolved: the effective configuration and each feature decision. */
export function ResolvedDetails({ run }: { run: Run }) {
  return (
    <Columns>
      <Scroll>
        <Head>
          <Eyebrow>Effective config</Eyebrow>
          <Mono>{run.generationId}</Mono>
        </Head>
        <JsonView value={run.effective} />
      </Scroll>
      <Scroll>
        <Head>
          <Eyebrow>Applied features</Eyebrow>
        </Head>
        <Applied>
          {run.applied.map((feature, index) => (
            <Badge key={`${feature.id}-${index}`} $tone={SUPPORT_TONE[feature.implementation as Support] ?? "idle"} title={feature.detail}>
              <Mono>{feature.id}</Mono>
            </Badge>
          ))}
        </Applied>
      </Scroll>
    </Columns>
  );
}
