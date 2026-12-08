import type { ReactNode } from "react";
import styled from "styled-components";

import { Row } from "./layout";

const Wrap = styled.label<{ $inline?: boolean }>`
  display: ${({ $inline }) => ($inline ? "grid" : "flex")};
  grid-template-columns: minmax(0, 1fr) minmax(0, 1.25fr);
  align-items: ${({ $inline }) => ($inline ? "center" : "stretch")};
  flex-direction: column;
  gap: ${({ theme, $inline }) => theme.space($inline ? 3 : 1.5)};
  min-width: 0;
`;

const Name = styled.span<{ $flag?: "bad" | "warn" }>`
  font-size: ${({ theme }) => theme.size.sm};
  color: ${({ theme, $flag }) => ($flag ? theme[$flag] : theme.secondary)};
  font-weight: 500;
`;

const Hint = styled.span<{ $flag?: "bad" | "warn" }>`
  font-size: ${({ theme }) => theme.size.xs};
  color: ${({ theme, $flag }) => ($flag ? theme[$flag] : theme.muted)};
  line-height: 1.35;
  grid-column: 1 / -1;
  user-select: text;
`;

interface FieldProps {
  label: ReactNode;
  hint?: ReactNode;
  /** A problem with this field; shown in place of the hint. */
  error?: string;
  inline?: boolean;
  trailing?: ReactNode;
  children: ReactNode;
}

export function Field({ label, hint, error, inline, trailing, children }: FieldProps) {
  return (
    <Wrap $inline={inline} as="div">
      <Row $justify="space-between">
        <Name $flag={error ? "bad" : undefined}>{label}</Name>
        {trailing}
      </Row>
      {children}
      {(error || hint) && <Hint $flag={error ? "bad" : undefined}>{error ?? hint}</Hint>}
    </Wrap>
  );
}

export const Input = styled.input<{ $mono?: boolean; $invalid?: boolean }>`
  height: ${({ theme }) => theme.control};
  width: 100%;
  min-width: 0;
  padding: 0 ${({ theme }) => theme.space(2.5)};
  background: ${({ theme }) => theme.inset};
  border: 1px solid ${({ theme, $invalid }) => ($invalid ? theme.bad : theme.line)};
  border-radius: ${({ theme }) => theme.radius.sm};
  font-family: ${({ theme, $mono }) => ($mono ? theme.font.mono : "inherit")};
  font-size: ${({ theme, $mono }) => ($mono ? theme.size.sm : theme.size.md)};
  user-select: text;
  transition: border-color 120ms, background 120ms;
  &::placeholder { color: ${({ theme }) => theme.disabled}; }
  &:hover { border-color: ${({ theme }) => theme.strong}; }
  &:focus { outline: none; border-color: ${({ theme }) => theme.accent}; background: ${({ theme }) => theme.canvas}; }
  &:disabled { opacity: 0.5; }
  &::-webkit-outer-spin-button, &::-webkit-inner-spin-button { -webkit-appearance: none; }
`;

export const TextArea = styled(Input).attrs({ as: "textarea" })`
  height: auto;
  min-height: 64px;
  padding: ${({ theme }) => theme.space(2)} ${({ theme }) => theme.space(2.5)};
  resize: vertical;
  line-height: 1.5;
  font-family: ${({ theme }) => theme.font.mono};
  font-size: ${({ theme }) => theme.size.sm};
`;

interface NumberProps {
  value: number | undefined;
  onChange: (value: number | undefined) => void;
  placeholder?: string;
  min?: number;
  max?: number;
  step?: number;
  disabled?: boolean;
}

/** A number that may be left empty, which means "not set". */
export function NumberInput({ value, onChange, ...rest }: NumberProps) {
  return (
    <Input
      $mono
      type="number"
      value={value ?? ""}
      onChange={(event) => onChange(event.target.value === "" ? undefined : Number(event.target.value))}
      {...rest}
    />
  );
}
