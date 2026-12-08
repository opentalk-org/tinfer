import { X } from "lucide-react";
import styled from "styled-components";

import type { Run, RunStatus } from "../../state/run-model";
import { runStore, useRuns } from "../../state/runs";
import { Dot, type Tone } from "../../ui/Badge";
import { Mono } from "../../ui/layout";

const Strip = styled.div`
  display: flex;
  align-items: center;
  gap: ${({ theme }) => theme.space(4)};
  min-width: 0;
  overflow-x: auto;
  &::-webkit-scrollbar { display: none; }
`;

const Take = styled.div<{ $on: boolean }>`
  display: inline-flex;
  align-items: center;
  gap: ${({ theme }) => theme.space(2)};
  flex: none;
  height: 28px;
  color: ${({ theme, $on }) => ($on ? theme.fg : theme.muted)};
  font-size: ${({ theme }) => theme.size.sm};
  font-weight: ${({ $on }) => ($on ? 600 : 400)};
  cursor: pointer;
  transition: color 120ms;
  &:hover { color: ${({ theme }) => theme.fg}; }
  button {
    display: grid;
    place-items: center;
    width: 16px;
    height: 16px;
    padding: 0;
    border: 0;
    background: transparent;
    color: ${({ theme }) => theme.muted};
    opacity: 0;
  }
  &:hover button { opacity: 1; }
  button:hover { color: ${({ theme }) => theme.fg}; }
`;

export const STATUS_TONE: Record<RunStatus, Tone> = { running: "accent", done: "good", error: "bad", cancelled: "idle" };

function TakeChip({ run, on }: { run: Run; on: boolean }) {
  const select = useRuns((state) => state.select);
  const remove = useRuns((state) => state.remove);
  const duration = runStore(run.id)?.duration ?? 0;
  return (
    <Take $on={on} onClick={() => select(run.id)}>
      <Dot $tone={STATUS_TONE[run.status]} $live={run.status === "running"} />
      {run.id} · {run.label}
      <Mono style={{ opacity: 0.7 }}>{duration.toFixed(1)}s</Mono>
      <button
        aria-label="Remove take"
        disabled={run.status === "running"}
        onClick={(event) => {
          event.stopPropagation();
          remove(run.id);
        }}
      >
        <X size={11} />
      </button>
    </Take>
  );
}

/** Earlier results, newest first; picking one shows and plays it. */
export function Takes() {
  const runs = useRuns((state) => state.runs);
  const activeId = useRuns((state) => state.activeId);
  return (
    <Strip>
      {runs.map((run) => (
        <TakeChip key={run.id} run={run} on={run.id === activeId} />
      ))}
    </Strip>
  );
}
