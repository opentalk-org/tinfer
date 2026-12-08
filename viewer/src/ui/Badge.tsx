import styled, { css, keyframes } from "styled-components";

export type Tone = "good" | "warn" | "bad" | "idle" | "accent";

/** A short status word, set in its tone's colour with no frame around it. */
export const Badge = styled.span<{ $tone?: Tone }>`
  display: inline-flex;
  align-items: center;
  gap: ${({ theme }) => theme.space(1.25)};
  flex: none;
  font-size: ${({ theme }) => theme.size.sm};
  font-weight: 500;
  white-space: nowrap;
  color: ${({ theme, $tone }) => theme[$tone ?? "idle"]};
`;

const pulse = keyframes`
  0% { box-shadow: 0 0 0 0 currentColor; opacity: 1; }
  70% { box-shadow: 0 0 0 5px transparent; opacity: 0.75; }
  100% { box-shadow: 0 0 0 0 transparent; opacity: 1; }
`;

export const Dot = styled.span<{ $tone?: Tone; $live?: boolean; $size?: number }>`
  flex: none;
  width: ${({ $size }) => $size ?? 7}px;
  height: ${({ $size }) => $size ?? 7}px;
  border-radius: 50%;
  background: currentColor;
  color: ${({ theme, $tone }) => theme[$tone ?? "idle"]};
  ${({ $live }) => $live && css`animation: ${pulse} 1.6s ease-out infinite;`}
`;

/** A count next to a heading. */
export const Count = styled.span`
  font-size: ${({ theme }) => theme.size.sm};
  font-weight: 400;
  font-variant-numeric: tabular-nums;
  color: ${({ theme }) => theme.disabled};
`;
