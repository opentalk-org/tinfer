import styled from "styled-components";

import type { Instance } from "../../../shared/protocol";
import { useConnection } from "../../state/connection";
import { Badge, Count, Dot } from "../../ui/Badge";
import { Mono, Muted, Row } from "../../ui/layout";

const Item = styled.button<{ $on: boolean }>`
  display: grid;
  grid-template-columns: minmax(0, 1fr) auto;
  gap: ${({ theme }) => theme.space(1.5)} ${({ theme }) => theme.space(3)};
  width: 100%;
  padding: ${({ theme }) => theme.space(3)} ${({ theme }) => theme.space(4)};
  border: 0;
  border-bottom: 1px solid ${({ theme }) => theme.line};
  box-shadow: inset 2px 0 0 ${({ theme, $on }) => ($on ? theme.accent : "transparent")};
  background: ${({ theme, $on }) => ($on ? theme.accentSoft : "transparent")};
  text-align: left;
  &:hover { background: ${({ theme, $on }) => ($on ? theme.accentSoft : theme.hover)}; }
`;

const Title = styled(Mono)`
  font-size: ${({ theme }) => theme.size.lg};
  font-weight: 600;
`;

const Meter = styled.div`
  grid-column: 1 / -1;
  height: 3px;
  border-radius: 2px;
  background: ${({ theme }) => theme.line};
  overflow: hidden;
  i { display: block; height: 100%; background: ${({ theme }) => theme.accent}; transition: width 300ms; }
`;

const Facts = styled(Row)`
  grid-column: 1 / -1;
  font-size: ${({ theme }) => theme.size.sm};
  color: ${({ theme }) => theme.muted};
`;

interface Props {
  instances: Instance[];
  selected: number | null;
  onSelect: (instance: Instance) => void;
}

/** Every instance the server holds, including those draining away after a reload. */
export function InstanceList({ instances, selected, onSelect }: Props) {
  const voices = useConnection((state) => state.catalog.voices);
  return (
    <>
      {instances.map((instance) => {
        const { config } = instance;
        const count = voices.filter((voice) => voice.model === config.id).length;
        return (
          <Item key={instance.instance} $on={instance.instance === selected} onClick={() => onSelect(instance)}>
            <Row $gap={2}>
              <Title>{config.id}</Title>
              <Count>{config.model}</Count>
            </Row>
            <Badge $tone={instance.state === "ready" ? "good" : "warn"}>
              <Dot $size={6} $tone={instance.state === "ready" ? "good" : "warn"} $live={instance.state === "draining"} />
              {instance.state}
            </Badge>
            <Facts $gap={3}>
              <span>{config.device}</span>
              <span>batch {config.max_batch}</span>
              <span>{count} voices</span>
              <span style={{ marginLeft: "auto" }}>
                <Mono>{instance.streams}</Mono> <Muted>/ {config.max_streams} streams</Muted>
              </span>
            </Facts>
            <Meter>
              <i style={{ width: `${Math.min(100, (instance.streams / config.max_streams) * 100)}%` }} />
            </Meter>
          </Item>
        );
      })}
    </>
  );
}
