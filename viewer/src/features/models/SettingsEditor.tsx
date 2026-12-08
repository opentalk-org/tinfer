import { Braces, List, Plus, Trash2 } from "lucide-react";
import { useState } from "react";
import styled from "styled-components";

import type { Json, JsonObject } from "../../../shared/protocol";
import { Button, IconButton } from "../../ui/Button";
import { Input, TextArea } from "../../ui/Field";
import { Eyebrow, Row } from "../../ui/layout";
import { Switch } from "../../ui/Switch";

const Line = styled.div`
  display: grid;
  grid-template-columns: minmax(0, 1.25fr) minmax(0, 1fr) 24px;
  gap: ${({ theme }) => theme.space(1.5)};
  align-items: center;
`;

const Rows = styled.div`
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(400px, 1fr));
  gap: ${({ theme }) => theme.space(1.5)} ${({ theme }) => theme.space(4)};
`;

/** A typed literal is JSON when it parses as JSON, otherwise a plain string. */
function parse(text: string): Json {
  try {
    return JSON.parse(text) as Json;
  } catch {
    return text;
  }
}

function literal(value: Json): string {
  return typeof value === "string" ? value : JSON.stringify(value);
}

interface Props {
  value: JsonObject;
  onChange: (value: JsonObject) => void;
}

/** A model's free-form settings, as rows or as raw JSON. */
export function SettingsEditor({ value, onChange }: Props) {
  const [raw, setRaw] = useState<string | null>(null);
  const entries = Object.entries(value);
  const rename = (from: string, to: string) => onChange(Object.fromEntries(entries.map(([key, item]) => [key === from ? to : key, item])));
  return (
    <>
      <Row $justify="space-between">
        <Eyebrow>Settings</Eyebrow>
        <IconButton $variant="ghost" $size="sm" aria-label={raw === null ? "Edit as JSON" : "Edit as rows"} onClick={() => setRaw(raw === null ? JSON.stringify(value, null, 2) : null)}>
          {raw === null ? <Braces size={13} /> : <List size={13} />}
        </IconButton>
      </Row>
      {raw !== null && (
        <TextArea
          value={raw}
          rows={Math.max(6, entries.length + 2)}
          spellCheck={false}
          $invalid={typeof parse(raw) !== "object" || parse(raw) === null}
          onChange={(event) => {
            setRaw(event.target.value);
            const parsed = parse(event.target.value);
            if (typeof parsed === "object" && parsed !== null && !Array.isArray(parsed)) onChange(parsed);
          }}
        />
      )}
      {raw === null && (
        <Rows>
        {entries.map(([key, item], index) => (
          <Line key={index}>
            <Input $mono value={key} onChange={(event) => rename(key, event.target.value)} />
            {typeof item === "boolean" ? (
              <Switch checked={item} onChange={(checked) => onChange({ ...value, [key]: checked })} />
            ) : (
              <Input $mono value={literal(item)} onChange={(event) => onChange({ ...value, [key]: parse(event.target.value) })} />
            )}
            <IconButton $variant="ghost" $size="sm" aria-label={`Remove ${key}`} onClick={() => onChange(Object.fromEntries(entries.filter(([candidate]) => candidate !== key)))}>
              <Trash2 size={12} />
            </IconButton>
          </Line>
        ))}
        </Rows>
      )}
      {raw === null && (
        <div>
          <Button $size="sm" onClick={() => onChange({ ...value, [`setting${entries.length + 1}`]: "" })}>
            <Plus size={12} /> Setting
          </Button>
        </div>
      )}
    </>
  );
}
