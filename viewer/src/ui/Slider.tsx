import { useRef } from "react";
import styled from "styled-components";

const Track = styled.div`
  position: relative;
  flex: 1;
  height: ${({ theme }) => theme.control};
  min-width: 60px;
  cursor: ew-resize;
  touch-action: none;
  &::before {
    content: "";
    position: absolute;
    inset: 13px 0;
    border-radius: 2px;
    background: ${({ theme }) => theme.line};
  }
  &:focus-visible { outline: none; }
  &:focus-visible > i { box-shadow: 0 0 0 3px ${({ theme }) => theme.accentSoft}; }
`;

const Fill = styled.span`
  position: absolute;
  top: 13px;
  bottom: 13px;
  border-radius: 2px;
  background: ${({ theme }) => theme.accent};
`;

const Mark = styled.span`
  position: absolute;
  top: 10px;
  bottom: 10px;
  width: 1px;
  background: ${({ theme }) => theme.strong};
`;

const Thumb = styled.i`
  position: absolute;
  top: 8px;
  width: 14px;
  height: 14px;
  margin-left: -7px;
  border-radius: 50%;
  background: ${({ theme }) => theme.fg};
  border: 2px solid ${({ theme }) => theme.surface};
  box-shadow: 0 0 0 1px ${({ theme }) => theme.strong};
  transition: transform 100ms;
  ${Track}:hover & { transform: scale(1.12); }
`;

interface Props {
  value: number;
  min: number;
  max: number;
  step: number;
  /** Where the fill starts and where a tick is drawn: the neutral value. */
  origin?: number;
  onChange: (value: number) => void;
  label?: string;
}

/** A pointer slider. Drag, click, or use the arrow keys; double-click returns to the origin. */
export function Slider({ value, min, max, step, origin, onChange, label }: Props) {
  const track = useRef<HTMLDivElement>(null);
  const ratio = (amount: number) => ((Math.min(max, Math.max(min, amount)) - min) / (max - min)) * 100;
  const snap = (amount: number) => Number((Math.round(Math.min(max, Math.max(min, amount)) / step) * step).toFixed(6));
  const move = (clientX: number) => {
    const box = track.current!.getBoundingClientRect();
    onChange(snap(min + ((clientX - box.left) / box.width) * (max - min)));
  };
  const from = ratio(origin ?? min);
  const to = ratio(value);
  return (
    <Track
      ref={track}
      role="slider"
      tabIndex={0}
      aria-label={label}
      aria-valuemin={min}
      aria-valuemax={max}
      aria-valuenow={value}
      onPointerDown={(event) => {
        event.currentTarget.setPointerCapture(event.pointerId);
        move(event.clientX);
      }}
      onPointerMove={(event) => event.buttons === 1 && move(event.clientX)}
      onDoubleClick={() => origin !== undefined && onChange(origin)}
      onKeyDown={(event) => {
        if (event.key === "ArrowLeft") onChange(snap(value - step));
        if (event.key === "ArrowRight") onChange(snap(value + step));
      }}
    >
      <Fill style={{ left: `${Math.min(from, to)}%`, width: `${Math.abs(to - from)}%` }} />
      {origin !== undefined && <Mark style={{ left: `${from}%` }} />}
      <Thumb style={{ left: `${to}%` }} />
    </Track>
  );
}
