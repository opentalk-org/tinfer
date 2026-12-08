import styled, { css } from "styled-components";

export const Row = styled.div<{ $gap?: number; $align?: string; $justify?: string; $wrap?: boolean }>`
  display: flex;
  align-items: ${({ $align }) => $align ?? "center"};
  justify-content: ${({ $justify }) => $justify ?? "flex-start"};
  gap: ${({ $gap, theme }) => theme.space($gap ?? 2)};
  flex-wrap: ${({ $wrap }) => ($wrap ? "wrap" : "nowrap")};
  min-width: 0;
`;

export const Col = styled.div<{ $gap?: number }>`
  display: flex;
  flex-direction: column;
  gap: ${({ $gap, theme }) => theme.space($gap ?? 2)};
  min-width: 0;
`;

export const Spacer = styled.div`
  flex: 1;
`;

export const Scroll = styled.div`
  overflow: auto;
  min-height: 0;
  min-width: 0;
`;

export const Mono = styled.span`
  font-family: ${({ theme }) => theme.font.mono};
  font-size: 0.94em;
  font-variant-ligatures: none;
`;

export const Muted = styled.span`
  color: ${({ theme }) => theme.muted};
`;

/** Small heading over a group of controls. Sentence case; never tracked-out capitals. */
export const Eyebrow = styled.div`
  font-size: ${({ theme }) => theme.size.sm};
  font-weight: 600;
  color: ${({ theme }) => theme.muted};
`;

export const Truncate = styled.span`
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
  min-width: 0;
`;

export const Card = styled.div`
  background: ${({ theme }) => theme.surface};
  border: 1px solid ${({ theme }) => theme.line};
  border-radius: ${({ theme }) => theme.radius.lg};
  box-shadow: ${({ theme }) => theme.lift};
`;

export const selectable = css`
  user-select: text;
  cursor: text;
`;

export const Divider = styled.div`
  height: 1px;
  background: ${({ theme }) => theme.line};
  flex: none;
`;
