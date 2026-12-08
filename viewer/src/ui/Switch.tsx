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

/** A pill that is either on or off; used for picking several items from a short set. */
export const ToggleChip = styled.button<{ $on: boolean; $tone?: "bad" | "warn" }>`
  display: inline-flex;
  align-items: center;
  gap: ${({ theme }) => theme.space(1.5)};
  height: 24px;
  padding: 0 ${({ theme }) => theme.space(2.5)};
  border: 1px solid ${({ theme, $on }) => ($on ? theme.accent : theme.line)};
  border-radius: ${({ theme }) => theme.radius.pill};
  background: ${({ theme, $on }) => ($on ? theme.accentSoft : "transparent")};
  color: ${({ theme, $on, $tone }) => ($on ? theme.accent : $tone ? theme.disabled : theme.secondary)};
  font-size: ${({ theme }) => theme.size.sm};
  font-weight: 500;
  text-decoration: ${({ $tone, $on }) => ($tone === "bad" && !$on ? "line-through" : "none")};
  transition: background 120ms, border-color 120ms, color 120ms;
  &:hover { border-color: ${({ theme, $on }) => ($on ? theme.accentHover : theme.strong)}; }
`;
