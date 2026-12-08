import styled, { css, keyframes } from "styled-components";

export type Tone = "good" | "warn" | "bad" | "idle" | "accent";

const soft = { good: "goodSoft", warn: "warnSoft", bad: "badSoft", idle: "idleSoft", accent: "accentSoft" } as const;

export const Badge = styled.span<{ $tone?: Tone; $outline?: boolean }>`
  display: inline-flex;
  align-items: center;
  gap: ${({ theme }) => theme.space(1.25)};
  flex: none;
  height: 20px;
  padding: 0 ${({ theme }) => theme.space(2)};
  border-radius: ${({ theme }) => theme.radius.pill};
  font-size: ${({ theme }) => theme.size.xs};
  font-weight: 600;
  white-space: nowrap;
  color: ${({ theme, $tone }) => theme[$tone ?? "idle"]};
  background: ${({ theme, $tone, $outline }) => ($outline ? "transparent" : theme[soft[$tone ?? "idle"]])};
  box-shadow: ${({ theme, $tone, $outline }) => ($outline ? `inset 0 0 0 1px ${theme[$tone ?? "idle"]}55` : "none")};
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

export const Kbd = styled.kbd`
  display: inline-flex;
  align-items: center;
  height: 18px;
  padding: 0 5px;
  border-radius: 4px;
  border: 1px solid currentColor;
  font-family: ${({ theme }) => theme.font.sans};
  font-size: ${({ theme }) => theme.size.xs};
  font-weight: 600;
  opacity: 0.72;
`;

/** A count next to a heading. */
export const Count = styled.span`
  font-size: ${({ theme }) => theme.size.xs};
  font-variant-numeric: tabular-nums;
  color: ${({ theme }) => theme.muted};
  padding: 1px 6px;
  border-radius: ${({ theme }) => theme.radius.pill};
  background: ${({ theme }) => theme.inset};
  border: 1px solid ${({ theme }) => theme.line};
`;
