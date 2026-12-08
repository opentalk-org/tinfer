import styled from "styled-components";

import { useConnection } from "../../state/connection";
import { Mono, Scroll } from "../../ui/layout";

const Table = styled.table`
  border-collapse: collapse;
  font-size: ${({ theme }) => theme.size.sm};
  width: 100%;
  th, td { height: 28px; padding: 0 ${({ theme }) => theme.space(4)}; text-align: left; white-space: nowrap; }
  thead th { height: 40px; box-shadow: inset 0 -1px 0 ${({ theme }) => theme.line}; font-size: ${({ theme }) => theme.size.md}; }
  td:first-child { color: ${({ theme }) => theme.secondary}; }
  td:nth-child(n + 2), th:nth-child(n + 2) { width: 190px; }
  tbody tr:hover td { background: ${({ theme }) => theme.hover}; }
`;

const label = (key: string) => key.replace(/_/g, " ").replace(/^./, (first) => first.toUpperCase());

function show(value: unknown): string {
  if (typeof value === "number") return value.toLocaleString();
  if (Array.isArray(value)) return value.join(", ") || "—";
  return String(value);
}

/** The bounds and protocol options each model's service advertises. */
export function Limits() {
  const models = useConnection((state) => state.catalog.models);
  const capabilities = useConnection((state) => state.capabilities);
  const constraints = (id: string) => capabilities[id]?.constraints ?? {};
  const limits = (id: string) => (constraints(id).limits ?? {}) as Record<string, unknown>;
  const limitKeys = [...new Set(models.flatMap((model) => Object.keys(limits(model.id))))];
  const flags = ["unary", "server_stream", "incremental", "audio_framings", "annotation_origins", "completion_evidence"];
  return (
    <Scroll style={{ height: "100%" }}>
      <Table>
        <thead>
          <tr>
            <th>Limit</th>
            {models.map((model) => (
              <th key={model.id}><Mono>{model.id}</Mono></th>
            ))}
            <th style={{ width: "auto" }} />
          </tr>
        </thead>
        <tbody>
          {models.length > 0 && (
            <tr>
              <td>Languages</td>
              {models.map((model) => (
                <td key={model.id}><Mono>{model.languages.join(", ")}</Mono></td>
              ))}
              <td />
            </tr>
          )}
          {flags.map((key) => (
            <tr key={key}>
              <td>{label(key)}</td>
              {models.map((model) => (
                <td key={model.id}><Mono>{show(constraints(model.id)[key] ?? "—")}</Mono></td>
              ))}
              <td />
            </tr>
          ))}
          {limitKeys.map((key) => (
            <tr key={key}>
              <td>{label(key)}</td>
              {models.map((model) => (
                <td key={model.id}><Mono>{show(limits(model.id)[key] ?? "—")}</Mono></td>
              ))}
              <td />
            </tr>
          ))}
        </tbody>
      </Table>
    </Scroll>
  );
}
