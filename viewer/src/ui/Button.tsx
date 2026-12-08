import styled, { css } from "styled-components";

type Variant = "primary" | "secondary" | "ghost" | "danger";

const variants = {
  primary: css`
    background: ${({ theme }) => theme.accent};
    color: ${({ theme }) => theme.accentFg};
    border-color: transparent;
    font-weight: 600;
    &:hover:not(:disabled) { background: ${({ theme }) => theme.accentHover}; }
  `,
  secondary: css`
    background: ${({ theme }) => theme.raised};
    border-color: ${({ theme }) => theme.line};
    &:hover:not(:disabled) { background: ${({ theme }) => theme.hover}; border-color: ${({ theme }) => theme.strong}; }
  `,
  ghost: css`
    background: transparent;
    border-color: transparent;
    color: ${({ theme }) => theme.secondary};
    &:hover:not(:disabled) { background: ${({ theme }) => theme.hover}; color: ${({ theme }) => theme.fg}; }
  `,
  danger: css`
    background: ${({ theme }) => theme.badSoft};
    border-color: transparent;
    color: ${({ theme }) => theme.bad};
    font-weight: 600;
    &:hover:not(:disabled) { border-color: ${({ theme }) => theme.bad}; }
  `,
};

export const Button = styled.button<{ $variant?: Variant; $size?: "sm" | "md" | "lg"; $active?: boolean }>`
  display: inline-flex;
  align-items: center;
  justify-content: center;
  gap: ${({ theme }) => theme.space(1.5)};
  flex: none;
  height: ${({ $size, theme }) => ($size === "sm" ? "24px" : $size === "lg" ? "38px" : theme.control)};
  padding: 0 ${({ $size, theme }) => theme.space($size === "sm" ? 2 : $size === "lg" ? 4.5 : 3)};
  border: 1px solid;
  border-radius: ${({ $size, theme }) => ($size === "lg" ? theme.radius.md : theme.radius.sm)};
  font-size: ${({ $size, theme }) => ($size === "sm" ? theme.size.sm : $size === "lg" ? theme.size.lg : theme.size.md)};
  white-space: nowrap;
  transition: background 120ms, border-color 120ms, color 120ms, transform 80ms;
  ${({ $variant }) => variants[$variant ?? "secondary"]}
  ${({ $active, theme }) => $active && css`background: ${theme.accentSoft}; color: ${theme.accent}; border-color: transparent;`}
  &:active:not(:disabled) { transform: translateY(0.5px); }
  &:disabled { opacity: 0.45; cursor: not-allowed; }
  svg { flex: none; }
`;

export const IconButton = styled(Button)`
  width: ${({ $size, theme }) => ($size === "sm" ? "24px" : theme.control)};
  padding: 0;
`;
