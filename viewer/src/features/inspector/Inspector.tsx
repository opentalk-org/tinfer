import { RotateCcw } from "lucide-react";
import styled from "styled-components";

import { changedCount, useRequest } from "../../state/request";
import { Badge } from "../../ui/Badge";
import { IconButton } from "../../ui/Button";
import { Scroll } from "../../ui/layout";
import { Tooltip } from "../../ui/Tooltip";
import { GrpcPanel } from "./GrpcPanel";
import { WebPanel } from "./WebPanel";

const Head = styled.div`
  display: flex;
  align-items: center;
  gap: ${({ theme }) => theme.space(2)};
  height: 44px;
  padding: 0 ${({ theme }) => theme.space(2)} 0 ${({ theme }) => theme.space(3)};
  border-bottom: 1px solid ${({ theme }) => theme.line};
  flex: none;
  font-weight: 600;
  & > :last-child { margin-left: auto; }
`;

const TITLES = { grpc: "gRPC request", http: "HTTP request", ws: "WebSocket request" };

/** Everything about the request except its text. */
export function Inspector() {
  const transport = useRequest((state) => state.transport);
  const grpc = useRequest((state) => state.grpc);
  const web = useRequest((state) => state.web);
  const resetGrpc = useRequest((state) => state.resetGrpc);
  const resetWeb = useRequest((state) => state.resetWeb);
  const changed = transport === "grpc" ? changedCount(grpc, "grpc") : changedCount(web, "web");
  return (
    <>
      <Head>
        {TITLES[transport]}
        {changed > 0 && <Badge $tone="accent">{changed} changed</Badge>}
        <Tooltip content="Reset">
          <IconButton $variant="ghost" $size="sm" aria-label="Reset" disabled={changed === 0} onClick={transport === "grpc" ? resetGrpc : resetWeb}>
            <RotateCcw size={13} />
          </IconButton>
        </Tooltip>
      </Head>
      <Scroll style={{ flex: 1 }}>{transport === "grpc" ? <GrpcPanel /> : <WebPanel />}</Scroll>
    </>
  );
}
