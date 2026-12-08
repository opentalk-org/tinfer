import type { ReactNode } from "react";
import styled from "styled-components";

const Track = styled.div<{ $stretch?: boolean }>`
  display: ${({ $stretch }) => ($stretch ? "flex" : "inline-flex")};
  padding: 2px;
  gap: 2px;
  background: ${({ theme }) => theme.inset};
  border: 1px solid ${({ theme }) => theme.line};
  border-radius: ${({ theme }) => theme.radius.md};
  flex: none;
`;

const Option = styled.button<{ $on: boolean; $stretch?: boolean }>`
  display: inline-flex;
  align-items: center;
  justify-content: center;
  gap: ${({ theme }) => theme.space(1.5)};
  flex: ${({ $stretch }) => ($stretch ? 1 : "none")};
  height: 24px;
  padding: 0 ${({ theme }) => theme.space(2.5)};
  border: 0;
  border-radius: ${({ theme }) => theme.radius.sm};
  background: ${({ theme, $on }) => ($on ? theme.raised : "transparent")};
  box-shadow: ${({ theme, $on }) => ($on ? `0 0 0 1px ${theme.strong}` : "none")};
  color: ${({ theme, $on }) => ($on ? theme.fg : theme.muted)};
  font-size: ${({ theme }) => theme.size.sm};
  font-weight: ${({ $on }) => ($on ? 600 : 500)};
  white-space: nowrap;
  transition: background 120ms, color 120ms;
  &:hover { color: ${({ theme }) => theme.fg}; }
  &:disabled { opacity: 0.4; cursor: not-allowed; }
`;

interface Choice<T extends string> {
  value: T;
  label: ReactNode;
  title?: string;
  disabled?: boolean;
}

interface Props<T extends string> {
  value: T;
  options: Choice<T>[];
  onChange: (value: T) => void;
  stretch?: boolean;
}

export function Segmented<T extends string>({ value, options, onChange, stretch }: Props<T>) {
  return (
    <Track $stretch={stretch} role="tablist">
      {options.map((option) => (
        <Option
          key={option.value}
          $on={option.value === value}
          $stretch={stretch}
          role="tab"
          aria-selected={option.value === value}
          title={option.title}
          disabled={option.disabled}
          onClick={() => onChange(option.value)}
        >
          {option.label}
        </Option>
      ))}
    </Track>
  );
}
