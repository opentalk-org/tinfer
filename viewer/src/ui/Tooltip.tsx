import { useRef, useState, type ReactNode } from "react";
import { createPortal } from "react-dom";
import styled, { keyframes } from "styled-components";

const appear = keyframes`
  from { opacity: 0; transform: translateY(2px); }
  to { opacity: 1; transform: none; }
`;

export const Tip = styled.div`
  position: fixed;
  z-index: 80;
  max-width: 320px;
  padding: ${({ theme }) => theme.space(1.5)} ${({ theme }) => theme.space(2.5)};
  background: ${({ theme }) => theme.raised};
  border: 1px solid ${({ theme }) => theme.strong};
  border-radius: ${({ theme }) => theme.radius.sm};
  box-shadow: ${({ theme }) => theme.shadow};
  font-size: ${({ theme }) => theme.size.sm};
  line-height: 1.4;
  pointer-events: none;
  animation: ${appear} 120ms ease-out;
`;

const Host = styled.span<{ $block?: boolean }>`
  display: ${({ $block }) => ($block ? "flex" : "inline-flex")};
  min-width: 0;
`;

interface Props {
  content: ReactNode;
  children: ReactNode;
  side?: "top" | "bottom" | "right";
  /** Fill the row, for wrapping list items. */
  block?: boolean;
}

/** Shows `content` next to its children after a short hover. */
export function Tooltip({ content, children, side, block }: Props) {
  const host = useRef<HTMLSpanElement>(null);
  const timer = useRef<number>(undefined);
  const [box, setBox] = useState<DOMRect | null>(null);
  const show = () => {
    timer.current = window.setTimeout(() => setBox(host.current!.getBoundingClientRect()), 350);
  };
  const hide = () => {
    window.clearTimeout(timer.current);
    setBox(null);
  };
  const style = box && {
    top: { left: box.left + box.width / 2, top: box.top - 6, transform: "translate(-50%, -100%)" },
    bottom: { left: box.left + box.width / 2, top: box.bottom + 6, transform: "translateX(-50%)" },
    right: { left: box.right + 8, top: box.top + box.height / 2, transform: "translateY(-50%)" },
  }[side ?? "bottom"];
  return (
    <Host ref={host} $block={block} onPointerEnter={show} onPointerLeave={hide} onPointerDown={hide}>
      {children}
      {style && content && createPortal(<Tip style={{ ...style, animation: "none" }}>{content}</Tip>, document.body)}
    </Host>
  );
}
