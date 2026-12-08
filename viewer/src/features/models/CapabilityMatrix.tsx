import styled from "styled-components";

import { allFeatures, FEATURE_GROUPS, SUPPORT_TONE, supportOf } from "../../speech/features";
import { useConnection } from "../../state/connection";
import { Dot } from "../../ui/Badge";
import { Mono, Scroll } from "../../ui/layout";
import { Tooltip } from "../../ui/Tooltip";

const Table = styled.table`
  border-collapse: collapse;
  font-size: ${({ theme }) => theme.size.sm};
  width: 100%;
  th, td { height: 28px; padding: 0 ${({ theme }) => theme.space(4)}; text-align: left; white-space: nowrap; }
  thead th {
    position: sticky;
    top: 0;
    z-index: 1;
    height: 40px;
    background: ${({ theme }) => theme.surface};
    box-shadow: inset 0 -1px 0 ${({ theme }) => theme.line};
    font-size: ${({ theme }) => theme.size.md};
  }
  tbody tr:hover td { background: ${({ theme }) => theme.hover}; }
  td:nth-child(2) { color: ${({ theme }) => theme.muted}; }
  td:nth-child(n + 3), th:nth-child(n + 3) { width: 150px; }
`;

const Group = styled.tr`
  td {
    height: 34px;
    vertical-align: bottom;
    padding-bottom: 5px;
    font-weight: 600;
    color: ${({ theme }) => theme.disabled};
    font-size: ${({ theme }) => theme.size.xs};
    background: transparent !important;
  }
`;

const Cell = styled.span<{ $off: boolean }>`
  display: inline-flex;
  align-items: center;
  gap: 7px;
  color: ${({ theme, $off }) => ($off ? theme.disabled : theme.fg)};
`;

/** Which model supports what: every known feature against every loaded model. */
export function CapabilityMatrix() {
  const models = useConnection((state) => state.catalog.models);
  const capabilities = useConnection((state) => state.capabilities);
  const features = allFeatures(Object.values(capabilities));
  const groups = [...FEATURE_GROUPS, "Other"].filter((group) => features.some((feature) => feature.group === group));
  return (
    <Scroll style={{ height: "100%" }}>
      <Table>
        <thead>
          <tr>
            <th>Feature</th>
            <th />
            {models.map((model) => (
              <th key={model.id}><Mono>{model.id}</Mono></th>
            ))}
            <th style={{ width: "auto" }} />
          </tr>
        </thead>
        <tbody>
          {groups.flatMap((group) => [
            <Group key={group}>
              <td colSpan={models.length + 3}>{group}</td>
            </Group>,
            ...features
              .filter((feature) => feature.group === group)
              .map((feature) => (
                <tr key={feature.id}>
                  <td><Mono>{feature.id}</Mono></td>
                  <td>{feature.title}</td>
                  {models.map((model) => {
                    const { support, detail } = supportOf(capabilities[model.id] ?? null, feature.id);
                    return (
                      <td key={model.id}>
                        <Tooltip content={detail}>
                          <Cell $off={support === "unsupported"}>
                            <Dot $tone={SUPPORT_TONE[support]} />
                            {support === "unsupported" ? "—" : support}
                          </Cell>
                        </Tooltip>
                      </td>
                    );
                  })}
                  <td />
                </tr>
              )),
          ])}
        </tbody>
      </Table>
    </Scroll>
  );
}
