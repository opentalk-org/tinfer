import type { ReactNode } from "react";
import styled from "styled-components";

const Bar = styled.div`
  display: flex;
  align-items: stretch;
  gap: ${({ theme }) => theme.space(1)};
  padding: 0 ${({ theme }) => theme.space(2)};
  border-bottom: 1px solid ${({ theme }) => theme.line};
  flex: none;
  min-width: 0;
`;

const Tab = styled.button<{ $on: boolean }>`
  position: relative;
  display: inline-flex;
  align-items: center;
  gap: ${({ theme }) => theme.space(1.5)};
  height: 36px;
  padding: 0 ${({ theme }) => theme.space(2)};
  border: 0;
  background: transparent;
  color: ${({ theme, $on }) => ($on ? theme.fg : theme.muted)};
  font-weight: ${({ $on }) => ($on ? 600 : 500)};
  white-space: nowrap;
  transition: color 120ms;
  &:hover { color: ${({ theme }) => theme.fg}; }
  &::after {
    content: "";
    position: absolute;
    left: ${({ theme }) => theme.space(2)};
    right: ${({ theme }) => theme.space(2)};
    bottom: -1px;
    height: 2px;
    border-radius: 2px 2px 0 0;
    background: ${({ theme, $on }) => ($on ? theme.accent : "transparent")};
  }
`;

const Trailing = styled.div`
  display: flex;
  align-items: center;
  gap: ${({ theme }) => theme.space(2)};
  margin-left: auto;
`;

interface Props<T extends string> {
  value: T;
  tabs: { value: T; label: ReactNode }[];
  onChange: (value: T) => void;
  trailing?: ReactNode;
}

export function Tabs<T extends string>({ value, tabs, onChange, trailing }: Props<T>) {
  return (
    <Bar role="tablist">
      {tabs.map((tab) => (
        <Tab key={tab.value} type="button" role="tab" aria-selected={tab.value === value} $on={tab.value === value} onClick={() => onChange(tab.value)}>
          {tab.label}
        </Tab>
      ))}
      <Trailing>{trailing}</Trailing>
    </Bar>
  );
}
