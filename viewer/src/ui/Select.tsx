import { Check, ChevronsUpDown } from "lucide-react";
import { useRef, useState, type ReactNode } from "react";
import styled from "styled-components";

import { Truncate } from "./layout";
import { Popover } from "./Popover";

const Trigger = styled.button<{ $open: boolean; $invalid?: boolean }>`
  display: flex;
  align-items: center;
  gap: ${({ theme }) => theme.space(2)};
  width: 100%;
  min-width: 0;
  height: ${({ theme }) => theme.control};
  padding: 0 ${({ theme }) => theme.space(2)} 0 ${({ theme }) => theme.space(2.5)};
  background: ${({ theme }) => theme.inset};
  border: 1px solid ${({ theme, $open, $invalid }) => ($invalid ? theme.bad : $open ? theme.accent : theme.line)};
  border-radius: ${({ theme }) => theme.radius.sm};
  text-align: left;
  transition: border-color 120ms;
  &:hover { border-color: ${({ theme, $open }) => ($open ? theme.accent : theme.strong)}; }
  & > svg { color: ${({ theme }) => theme.muted}; flex: none; }
`;

const Search = styled.input`
  width: 100%;
  height: 32px;
  padding: 0 ${({ theme }) => theme.space(3)};
  background: transparent;
  border: 0;
  border-bottom: 1px solid ${({ theme }) => theme.line};
  user-select: text;
  &:focus { outline: none; }
  &::placeholder { color: ${({ theme }) => theme.disabled}; }
`;

const List = styled.div`
  max-height: 280px;
  overflow: auto;
  padding: ${({ theme }) => theme.space(1)};
`;

const Item = styled.button<{ $on: boolean }>`
  display: flex;
  align-items: center;
  gap: ${({ theme }) => theme.space(2)};
  width: 100%;
  min-height: 28px;
  padding: ${({ theme }) => theme.space(1)} ${({ theme }) => theme.space(2)};
  border: 0;
  border-radius: ${({ theme }) => theme.radius.sm};
  background: ${({ theme, $on }) => ($on ? theme.accentSoft : "transparent")};
  color: ${({ theme, $on }) => ($on ? theme.accent : theme.fg)};
  text-align: left;
  &:hover { background: ${({ theme, $on }) => ($on ? theme.accentSoft : theme.hover)}; }
  & > svg { flex: none; margin-left: auto; }
`;

const Empty = styled.div`
  padding: ${({ theme }) => theme.space(3)};
  color: ${({ theme }) => theme.muted};
  font-size: ${({ theme }) => theme.size.sm};
`;

export interface SelectOption {
  value: string;
  label: ReactNode;
  /** Shown after the label in the list, e.g. a status. */
  detail?: ReactNode;
  /** Text the search matches; defaults to the value. */
  search?: string;
}

interface Props {
  value: string;
  options: SelectOption[];
  onChange: (value: string) => void;
  placeholder?: string;
  /** Show a search box; with `custom`, a typed value that matches nothing can be chosen. */
  searchable?: boolean;
  custom?: boolean;
  invalid?: boolean;
}

export function Select({ value, options, onChange, placeholder, searchable, custom, invalid }: Props) {
  const anchor = useRef<HTMLButtonElement>(null);
  const [open, setOpen] = useState(false);
  const [query, setQuery] = useState("");
  const current = options.find((option) => option.value === value);
  const shown = options.filter((option) => (option.search ?? option.value).toLowerCase().includes(query.toLowerCase()));
  const choose = (next: string) => {
    onChange(next);
    setOpen(false);
    setQuery("");
  };
  return (
    <>
      <Trigger ref={anchor} type="button" $open={open} $invalid={invalid} onClick={() => setOpen(!open)}>
        <Truncate style={{ flex: 1, opacity: current || value ? 1 : 0.5 }}>{current?.label ?? (value || placeholder)}</Truncate>
        <ChevronsUpDown size={13} />
      </Trigger>
      <Popover anchor={anchor} open={open} onClose={() => setOpen(false)} fit>
        {(searchable || custom) && (
          <Search
            autoFocus
            value={query}
            placeholder={custom ? "Search or type an id" : "Search"}
            onChange={(event) => setQuery(event.target.value)}
            onKeyDown={(event) => {
              if (event.key !== "Enter") return;
              if (shown.length > 0) choose(shown[0].value);
              else if (custom && query) choose(query);
            }}
          />
        )}
        <List>
          {shown.map((option) => (
            <Item key={option.value} type="button" $on={option.value === value} onClick={() => choose(option.value)}>
              <Truncate>{option.label}</Truncate>
              {option.detail}
              {option.value === value && <Check size={13} />}
            </Item>
          ))}
          {shown.length === 0 && <Empty>{custom && query ? `Press Enter to use “${query}”` : "Nothing matches"}</Empty>}
        </List>
      </Popover>
    </>
  );
}
