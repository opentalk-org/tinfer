import { Moon, RefreshCw, Sun } from "lucide-react";
import styled from "styled-components";

import type { ProbeResult } from "../../../shared/protocol";
import { bridge } from "../../state/bridge";
import { useConnection } from "../../state/connection";
import { useUi, type View } from "../../state/ui";
import { Dot } from "../../ui/Badge";
import { IconButton } from "../../ui/Button";
import { Mono, Spacer } from "../../ui/layout";
import { Segmented } from "../../ui/Segmented";
import { Tooltip } from "../../ui/Tooltip";
import { Brand } from "./Brand";

const Bar = styled.header<{ $inset: boolean }>`
  display: flex;
  align-items: center;
  gap: ${({ theme }) => theme.space(3)};
  height: 46px;
  padding: 0 ${({ theme }) => theme.space(3)} 0 ${({ theme, $inset }) => ($inset ? "84px" : theme.space(3.5))};
  background: ${({ theme }) => theme.surface};
  border-bottom: 1px solid ${({ theme }) => theme.line};
  flex: none;
  -webkit-app-region: drag;
  button, [role="tablist"] { -webkit-app-region: no-drag; }
`;

const Name = styled.div`
  display: flex;
  align-items: center;
  gap: ${({ theme }) => theme.space(2)};
  font-weight: 650;
  font-size: ${({ theme }) => theme.size.lg};
  letter-spacing: -0.02em;
`;

const Server = styled.button`
  display: flex;
  align-items: center;
  gap: ${({ theme }) => theme.space(3)};
  height: 30px;
  padding: 0 ${({ theme }) => theme.space(3)};
  border: 1px solid ${({ theme }) => theme.line};
  border-radius: ${({ theme }) => theme.radius.pill};
  background: ${({ theme }) => theme.inset};
  font-size: ${({ theme }) => theme.size.sm};
  transition: border-color 120ms;
  &:hover { border-color: ${({ theme }) => theme.strong}; }
`;

const Port = styled.span`
  display: inline-flex;
  align-items: center;
  gap: 5px;
  color: ${({ theme }) => theme.muted};
`;

function PortDot({ label, result }: { label: string; result: ProbeResult | undefined }) {
  return (
    <Port>
      <Dot $size={6} $tone={result?.ok ? "good" : "bad"} />
      {label}
    </Port>
  );
}

export function TopBar() {
  const { view, setView, theme, toggleTheme, setConnectionOpen } = useUi();
  const endpoints = useConnection((state) => state.endpoints);
  const probe = useConnection((state) => state.probe);
  const refresh = useConnection((state) => state.refresh);
  return (
    <Bar $inset={bridge.platform === "darwin"}>
      <Name>
        <Brand size={18} />
        tinfer
      </Name>
      <Segmented<View>
        value={view}
        onChange={setView}
        options={[
          { value: "studio", label: "Studio" },
          { value: "models", label: "Models" },
        ]}
      />
      <Spacer />
      <Server onClick={() => setConnectionOpen(true)}>
        <Mono>{endpoints.host}</Mono>
        <PortDot label={`gRPC ${endpoints.grpcPort}`} result={probe?.grpc} />
        <PortDot label={`HTTP ${endpoints.httpPort}`} result={probe?.http} />
        <PortDot label={`Admin ${endpoints.adminPort}`} result={probe?.admin} />
      </Server>
      <Tooltip content="Refresh">
        <IconButton $variant="ghost" aria-label="Refresh" onClick={() => void refresh()}>
          <RefreshCw size={14} />
        </IconButton>
      </Tooltip>
      <Tooltip content={theme === "dark" ? "Light" : "Dark"}>
        <IconButton $variant="ghost" aria-label="Theme" onClick={toggleTheme}>
          {theme === "dark" ? <Sun size={14} /> : <Moon size={14} />}
        </IconButton>
      </Tooltip>
    </Bar>
  );
}
