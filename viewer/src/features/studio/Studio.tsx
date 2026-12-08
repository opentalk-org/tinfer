import { useRef, useState, type PointerEvent } from "react";
import styled from "styled-components";

import { load, save } from "../../state/persist";
import { Inspector } from "../inspector/Inspector";
import { ResultPanel } from "../result/ResultPanel";
import { Composer } from "./Composer";
import { Palette } from "./Palette";
import { TargetPanel } from "./TargetPanel";

const Layout = styled.div`
  display: grid;
  grid-template-columns: 264px minmax(0, 1fr) 332px;
  height: 100%;
  min-height: 0;
`;

const Rail = styled.aside<{ $side: "left" | "right" }>`
  display: flex;
  flex-direction: column;
  min-height: 0;
  background: ${({ theme }) => theme.surface};
  border-${({ $side }) => ($side === "left" ? "right" : "left")}: 1px solid ${({ theme }) => theme.line};
`;

const Centre = styled.main`
  display: flex;
  flex-direction: column;
  min-height: 0;
  min-width: 0;
  padding: ${({ theme }) => theme.space(3)};
`;

const Grip = styled.div`
  flex: none;
  height: ${({ theme }) => theme.space(3)};
  cursor: row-resize;
  position: relative;
  touch-action: none;
  &::after {
    content: "";
    position: absolute;
    left: calc(50% - 16px);
    top: 4px;
    width: 32px;
    height: 3px;
    border-radius: 2px;
    background: ${({ theme }) => theme.line};
    transition: background 120ms;
  }
  &:hover::after { background: ${({ theme }) => theme.strong}; }
`;

/** The workspace: target and markup on the left, document and result in the middle, request on the right. */
export function Studio() {
  const centre = useRef<HTMLElement>(null);
  const [share, setShare] = useState(() => load("composer-share", 0.36));
  const drag = (event: PointerEvent) => {
    if (event.buttons !== 1) return;
    const box = centre.current!.getBoundingClientRect();
    const next = Math.max(0.18, Math.min(0.7, (event.clientY - box.top) / box.height));
    setShare(next);
    save("composer-share", next);
  };
  return (
    <Layout>
      <Rail $side="left">
        <TargetPanel />
        <Palette />
      </Rail>
      <Centre ref={centre}>
        <div style={{ flex: `0 0 ${share * 100}%`, minHeight: 0, display: "flex", flexDirection: "column" }}>
          <Composer />
        </div>
        <Grip onPointerDown={(event) => event.currentTarget.setPointerCapture(event.pointerId)} onPointerMove={drag} />
        <ResultPanel />
      </Centre>
      <Rail $side="right">
        <Inspector />
      </Rail>
    </Layout>
  );
}
