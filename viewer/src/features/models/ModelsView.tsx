import { Plus } from "lucide-react";
import { useEffect, useState } from "react";
import styled from "styled-components";

import type { ModelConfig } from "../../../shared/protocol";
import { useConnection } from "../../state/connection";
import { Count } from "../../ui/Badge";
import { Button } from "../../ui/Button";
import { Code } from "../../ui/JsonView";
import { Card, Eyebrow, Scroll } from "../../ui/layout";
import { Tabs } from "../../ui/Tabs";
import { BLANK, useAdmin } from "./admin";
import { CapabilityMatrix } from "./CapabilityMatrix";
import { InstanceList } from "./InstanceList";
import { Limits } from "./Limits";
import { ModelEditor } from "./ModelEditor";
import { Variants } from "./Variants";
import { Voices } from "./Voices";

const Page = styled.div`
  display: grid;
  grid-template-columns: 380px minmax(0, 1fr);
  grid-template-rows: minmax(0, 1.15fr) minmax(0, 1fr);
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
  gap: ${({ theme }) => theme.space(2)};
  height: 44px;
  padding: 0 ${({ theme }) => theme.space(3)} 0 ${({ theme }) => theme.space(4)};
  border-bottom: 1px solid ${({ theme }) => theme.line};
  font-weight: 600;
  flex: none;
  & > :last-child { margin-left: auto; }
`;

const Offline = styled.div`
  display: flex;
  flex-direction: column;
  gap: ${({ theme }) => theme.space(2)};
  padding: ${({ theme }) => theme.space(4)};
  color: ${({ theme }) => theme.muted};
  pre { background: ${({ theme }) => theme.inset}; border-radius: ${({ theme }) => theme.radius.sm}; }
`;

/** Model lifecycle and a side-by-side view of what each model can do. */
export function ModelsView() {
  const { instances, unreachable, poll } = useAdmin();
  const endpoints = useConnection((state) => state.endpoints);
  const [selected, setSelected] = useState<string | null>(null);
  const [draft, setDraft] = useState<ModelConfig | null>(null);
  const [tab, setTab] = useState<"features" | "limits" | "voices" | "variants">("features");
  const instance = instances.find((candidate) => candidate.config.id === selected) ?? (draft ? null : (instances[0] ?? null));

  useEffect(() => {
    void poll();
    const timer = window.setInterval(() => void poll(), 1500);
    return () => window.clearInterval(timer);
  }, [poll]);

  return (
    <Page>
      <Pane style={{ gridRow: "1 / -1" }}>
        <Head>
          Instances <Count>{instances.length}</Count>
          <Button $size="sm" disabled={!!unreachable} onClick={() => { setSelected(null); setDraft(BLANK); }}>
            <Plus size={12} /> Load model
          </Button>
        </Head>
        {unreachable ? (
          <Offline>
            <Eyebrow>Admin port unreachable · {unreachable}</Eyebrow>
            <Code>{`ssh -L ${endpoints.adminPort}:127.0.0.1:${endpoints.adminPort} ${endpoints.host}`}</Code>
          </Offline>
        ) : (
          <Scroll style={{ flex: 1 }}>
            <InstanceList instances={instances} selected={instance?.instance ?? null} onSelect={(next) => { setDraft(null); setSelected(next.config.id); }} />
          </Scroll>
        )}
      </Pane>
      <Pane>
        {(instance || draft) && !unreachable && (
          <ModelEditor
            key={instance ? `instance-${instance.instance}` : "draft"}
            instance={instance}
            initial={instance?.config ?? draft!}
            onDuplicate={(config) => { setSelected(null); setDraft(config); }}
            onLoaded={(id) => { setDraft(null); setSelected(id); }}
          />
        )}
      </Pane>
      <Pane>
        <Tabs value={tab} onChange={setTab} tabs={[{ value: "features", label: "Features" }, { value: "limits", label: "Limits" }, { value: "voices", label: "Voices" }, { value: "variants", label: "Variants" }]} />
        <div style={{ flex: 1, minHeight: 0 }}>
          {tab === "features" && <CapabilityMatrix />}
          {tab === "limits" && <Limits />}
          {tab === "voices" && instance && <Voices model={instance.config.id} />}
          {tab === "variants" && instance && <Variants model={instance.config.id} />}
        </div>
      </Pane>
    </Page>
  );
}
