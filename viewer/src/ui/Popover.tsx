import { useEffect, useLayoutEffect, useRef, useState, type ReactNode, type RefObject } from "react";
import { createPortal } from "react-dom";
import styled, { keyframes } from "styled-components";

const rise = keyframes`
  from { opacity: 0; transform: translateY(-4px) scale(0.985); }
  to { opacity: 1; transform: none; }
`;

const Layer = styled.div`
  position: fixed;
  z-index: 50;
  background: ${({ theme }) => theme.raised};
  border: 1px solid ${({ theme }) => theme.strong};
  border-radius: ${({ theme }) => theme.radius.md};
  box-shadow: ${({ theme }) => theme.shadow};
  animation: ${rise} 140ms ${({ theme }) => theme.ease};
  overflow: hidden;
`;

interface Props {
  anchor: RefObject<HTMLElement | null>;
  open: boolean;
  onClose: () => void;
  /** Match the anchor's width, as a dropdown does. */
  fit?: boolean;
  align?: "start" | "end";
  children: ReactNode;
}

interface Place {
  left: number;
  top: number;
  width?: number;
  maxHeight: number;
}

/** A floating panel attached to an element. It flips above when there is no room below. */
export function Popover({ anchor, open, onClose, fit, align, children }: Props) {
  const layer = useRef<HTMLDivElement>(null);
  const [place, setPlace] = useState<Place | null>(null);

  useLayoutEffect(() => {
    if (!open || !anchor.current) return setPlace(null);
    const box = anchor.current.getBoundingClientRect();
    const below = window.innerHeight - box.bottom - 12;
    const above = box.top - 12;
    const height = layer.current?.offsetHeight ?? 0;
    const flip = below < Math.min(height, 220) && above > below;
    const width = layer.current?.offsetWidth ?? box.width;
    const left = align === "end" ? box.right - (fit ? box.width : width) : box.left;
    setPlace({
      left: Math.max(8, Math.min(left, window.innerWidth - (fit ? box.width : width) - 8)),
      top: flip ? Math.max(8, box.top - 4 - Math.min(height, above)) : box.bottom + 4,
      width: fit ? box.width : undefined,
      maxHeight: flip ? above : below,
    });
  }, [open, anchor, fit, align, children]);

  useEffect(() => {
    if (!open) return;
    const outside = (event: PointerEvent) => {
      const target = event.target as Node;
      if (!layer.current?.contains(target) && !anchor.current?.contains(target)) onClose();
    };
    const escape = (event: KeyboardEvent) => event.key === "Escape" && onClose();
    window.addEventListener("pointerdown", outside, true);
    window.addEventListener("keydown", escape);
    return () => {
      window.removeEventListener("pointerdown", outside, true);
      window.removeEventListener("keydown", escape);
    };
  }, [open, onClose, anchor]);

  if (!open) return null;
  return createPortal(
    <Layer ref={layer} style={{ left: place?.left ?? -9999, top: place?.top ?? 0, width: place?.width, maxHeight: place?.maxHeight, visibility: place ? "visible" : "hidden" }}>
      {children}
    </Layer>,
    document.body,
  );
}
