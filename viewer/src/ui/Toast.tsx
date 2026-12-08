import { useEffect } from "react";
import { createPortal } from "react-dom";
import styled, { keyframes } from "styled-components";
import { create } from "zustand";

import { Dot, type Tone } from "./Badge";

interface ToastItem {
  id: number;
  tone: Tone;
  text: string;
}

interface ToastState {
  items: ToastItem[];
  push: (tone: Tone, text: string) => void;
  drop: (id: number) => void;
}

let next = 1;

export const useToasts = create<ToastState>((set) => ({
  items: [],
  push: (tone, text) => set((state) => ({ items: [...state.items.slice(-3), { id: next++, tone, text }] })),
  drop: (id) => set((state) => ({ items: state.items.filter((item) => item.id !== id) })),
}));

/** Reports the outcome of an action the user started. */
export function toast(tone: Tone, text: string): void {
  useToasts.getState().push(tone, text);
}

const slide = keyframes`
  from { opacity: 0; transform: translateY(8px); }
  to { opacity: 1; transform: none; }
`;

const Stack = styled.div`
  position: fixed;
  left: 50%;
  bottom: 20px;
  z-index: 90;
  display: flex;
  flex-direction: column;
  align-items: center;
  gap: ${({ theme }) => theme.space(2)};
  transform: translateX(-50%);
  pointer-events: none;
`;

const Item = styled.div`
  display: flex;
  align-items: center;
  gap: ${({ theme }) => theme.space(2)};
  max-width: 560px;
  padding: ${({ theme }) => theme.space(2)} ${({ theme }) => theme.space(3.5)};
  background: ${({ theme }) => theme.raised};
  border: 1px solid ${({ theme }) => theme.strong};
  border-radius: ${({ theme }) => theme.radius.pill};
  box-shadow: ${({ theme }) => theme.shadow};
  animation: ${slide} 180ms ${({ theme }) => theme.ease};
`;

function Entry({ item }: { item: ToastItem }) {
  const drop = useToasts((state) => state.drop);
  useEffect(() => {
    const timer = window.setTimeout(() => drop(item.id), item.tone === "bad" ? 6000 : 3200);
    return () => window.clearTimeout(timer);
  }, [item, drop]);
  return (
    <Item>
      <Dot $tone={item.tone} />
      {item.text}
    </Item>
  );
}

export function Toasts() {
  const items = useToasts((state) => state.items);
  return createPortal(<Stack>{items.map((item) => <Entry key={item.id} item={item} />)}</Stack>, document.body);
}
