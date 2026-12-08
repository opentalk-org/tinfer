import styled from "styled-components";

const Track = styled.button<{ $on: boolean }>`
  position: relative;
  flex: none;
  width: 32px;
  height: 18px;
  padding: 0;
  border: 1px solid ${({ theme, $on }) => ($on ? "transparent" : theme.strong)};
  border-radius: ${({ theme }) => theme.radius.pill};
  background: ${({ theme, $on }) => ($on ? theme.accent : theme.inset)};
  transition: background 140ms, border-color 140ms;
  &::after {
    content: "";
    position: absolute;
    top: 2px;
    left: 2px;
    width: 12px;
    height: 12px;
    border-radius: 50%;
    background: ${({ theme, $on }) => ($on ? theme.accentFg : theme.muted)};
    transform: translateX(${({ $on }) => ($on ? "14px" : "0")});
    transition: transform 160ms ${({ theme }) => theme.ease}, background 140ms;
  }
  &:disabled { opacity: 0.45; cursor: not-allowed; }
`;

interface Props {
  checked: boolean;
  onChange: (checked: boolean) => void;
  disabled?: boolean;
  label?: string;
}

export function Switch({ checked, onChange, disabled, label }: Props) {
  return <Track type="button" role="switch" aria-checked={checked} aria-label={label} $on={checked} disabled={disabled} onClick={() => onChange(!checked)} />;
}

/** One item of a short multi-pick set: plain text with a marker that fills when picked. */
export const ToggleChip = styled.button<{ $on: boolean; $tone?: "bad" | "warn" }>`
  display: inline-flex;
  align-items: center;
  gap: ${({ theme }) => theme.space(1.5)};
  height: 22px;
  padding: 0;
  border: 0;
  background: transparent;
  color: ${({ theme, $on, $tone }) => ($on ? theme.fg : $tone ? theme.disabled : theme.muted)};
  font-size: ${({ theme }) => theme.size.sm};
  font-weight: ${({ $on }) => ($on ? 600 : 400)};
  text-decoration: ${({ $tone, $on }) => ($tone === "bad" && !$on ? "line-through" : "none")};
  transition: color 120ms;
  &::before {
    content: "";
    width: 6px;
    height: 6px;
    border-radius: 2px;
    background: ${({ theme, $on }) => ($on ? theme.accent : "transparent")};
    box-shadow: ${({ theme, $on }) => ($on ? "none" : `inset 0 0 0 1px ${theme.strong}`)};
    transition: background 120ms;
  }
  &:hover { color: ${({ theme }) => theme.fg}; }
`;
