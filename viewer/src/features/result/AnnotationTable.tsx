import styled from "styled-components";

import type { Annotation } from "../../../shared/protocol";
import { player } from "../../audio/player";
import { displayAnnotations } from "../../state/annotations";
import type { Run } from "../../state/run-model";
import { Mono, Scroll } from "../../ui/layout";

const Table = styled.table`
  width: 100%;
  border-collapse: collapse;
  font-size: ${({ theme }) => theme.size.sm};
  font-variant-numeric: tabular-nums;
  th, td { height: 26px; padding: 0 ${({ theme }) => theme.space(3)}; text-align: right; white-space: nowrap; }
  th:nth-child(-n + 2), td:nth-child(-n + 2), th:last-child, td:last-child { text-align: left; }
  th {
    position: sticky;
    top: 0;
    background: ${({ theme }) => theme.surface};
    color: ${({ theme }) => theme.muted};
    font-weight: 500;
    box-shadow: inset 0 -1px 0 ${({ theme }) => theme.line};
  }
  tbody tr { cursor: pointer; content-visibility: auto; contain-intrinsic-size: 26px; }
  tbody tr:hover { background: ${({ theme }) => theme.hover}; }
  td:nth-child(2) { max-width: 320px; overflow: hidden; text-overflow: ellipsis; font-weight: 500; }
`;

const Kind = styled.span`
  color: ${({ theme }) => theme.muted};
`;

const seconds = (us: number | undefined) => (us === undefined ? "—" : (us / 1e6).toFixed(3));

function length(item: Annotation): string {
  return item.startUs === undefined || item.endUs === undefined ? "—" : `${((item.endUs - item.startUs) / 1000).toFixed(0)}`;
}

export function AnnotationTable({ run }: { run: Run }) {
  return (
    <Scroll style={{ height: "100%" }}>
      <Table>
        <thead>
          <tr>
            <th>Kind</th>
            <th>Value</th>
            <th>Start s</th>
            <th>End s</th>
            <th>Length ms</th>
            <th>Bytes</th>
            <th>Source</th>
          </tr>
        </thead>
        <tbody>
          {displayAnnotations(run).map((item, index) => (
            <tr key={index} onClick={() => player.seek((item.startUs ?? 0) / 1e6)}>
              <td><Kind>{item.kind}</Kind></td>
              <td>{item.value}</td>
              <td><Mono>{seconds(item.startUs)}</Mono></td>
              <td title={item.estimatedEnd ? "Estimated end" : undefined}><Mono>{item.estimatedEnd && "≈"}{seconds(item.endUs)}</Mono></td>
              <td title={item.estimatedEnd ? "Estimated length" : undefined}><Mono>{item.estimatedEnd && "≈"}{length(item)}</Mono></td>
              <td><Mono>{item.sources.map((source) => `${source.start}–${source.end}`).join(" ") || "—"}</Mono></td>
              <td><Kind>{item.provenance}</Kind></td>
            </tr>
          ))}
        </tbody>
      </Table>
    </Scroll>
  );
}
