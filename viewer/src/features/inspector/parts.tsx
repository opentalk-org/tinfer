import { X } from "lucide-react";
import type { ReactNode } from "react";
import styled from "styled-components";

import { useRequest } from "../../state/request";
import { Mono, Row } from "../../ui/layout";
import { Slider } from "../../ui/Slider";
import { Switch } from "../../ui/Switch";

const Name = styled.span<{ $bad?: boolean }>`
  font-size: ${({ theme }) => theme.size.sm};
  font-weight: 500;
  color: ${({ theme, $bad }) => ($bad ? theme.bad : theme.secondary)};
`;

const Reading = styled(Mono)<{ $set: boolean }>`
  font-size: ${({ theme }) => theme.size.sm};
  font-variant-numeric: tabular-nums;
  color: ${({ theme, $set }) => ($set ? theme.fg : theme.disabled)};
`;

const Clear = styled.button`
  display: grid;
  place-items: center;
  width: 16px;
  height: 16px;
  padding: 0;
  border: 0;
  border-radius: 50%;
  background: ${({ theme }) => theme.hover};
  color: ${({ theme }) => theme.muted};
  &:hover { color: ${({ theme }) => theme.fg}; }
`;

const Problem = styled.div`
  font-size: ${({ theme }) => theme.size.xs};
  color: ${({ theme }) => theme.bad};
  line-height: 1.35;
  user-select: text;
`;

/** The server's complaint about a field, when its last error named one of `fields`. */
export function useFieldError(...fields: string[]): string | undefined {
  const error = useRequest((state) => state.fieldError);
  return error && fields.includes(error.field) ? error.message : undefined;
}

interface TunableProps {
  label: string;
  value: number | undefined;
  min: number;
  max: number;
  step: number;
  /** Where the thumb rests while the value is unset. */
  rest: number;
  onChange: (value: number | undefined) => void;
  error?: string;
}

/** A slider whose value may be unset, which leaves the choice to the server. */
export function Tunable({ label, value, min, max, step, rest, onChange, error }: TunableProps) {
  return (
    <div>
      <Row $justify="space-between">
        <Name $bad={!!error}>{label}</Name>
        <Row $gap={1.5}>
          <Reading $set={value !== undefined}>{value === undefined ? "default" : value.toFixed(2)}</Reading>
          {value !== undefined && (
            <Clear aria-label={`Unset ${label}`} onClick={() => onChange(undefined)}>
              <X size={10} />
            </Clear>
          )}
        </Row>
      </Row>
      <div style={{ display: "flex", opacity: value === undefined ? 0.55 : 1 }}>
        <Slider label={label} value={value ?? rest} min={min} max={max} step={step} origin={rest} onChange={onChange} />
      </div>
      {error && <Problem>{error}</Problem>}
    </div>
  );
}

interface SwitchRowProps {
  label: ReactNode;
  checked: boolean;
  onChange: (checked: boolean) => void;
  error?: string;
}

export function SwitchRow({ label, checked, onChange, error }: SwitchRowProps) {
  return (
    <div>
      <Row $justify="space-between" style={{ minHeight: 22 }}>
        <Name $bad={!!error}>{label}</Name>
        <Switch checked={checked} onChange={onChange} />
      </Row>
      {error && <Problem>{error}</Problem>}
    </div>
  );
}

export const Pair = styled.div`
  display: grid;
  grid-template-columns: minmax(0, 1fr) minmax(0, 1fr);
  gap: ${({ theme }) => theme.space(2.5)};
`;

export const Chips = styled.div`
  display: flex;
  flex-wrap: wrap;
  gap: ${({ theme }) => theme.space(1)} ${({ theme }) => theme.space(4)};
`;

export { Problem };
