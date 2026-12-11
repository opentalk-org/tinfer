import { Trash2, Upload } from "lucide-react";
import { useRef, useState } from "react";
import styled from "styled-components";

import { useConnection } from "../../state/connection";
import { Button, IconButton } from "../../ui/Button";
import { Field, Input } from "../../ui/Field";
import { Mono, Row, Scroll } from "../../ui/layout";
import { useAdmin } from "./admin";

const Form = styled.div`
  display: grid;
  grid-template-columns: 180px auto;
  justify-content: start;
  align-items: end;
  gap: ${({ theme }) => theme.space(3)};
  padding: ${({ theme }) => theme.space(3)} ${({ theme }) => theme.space(4)};
  border-bottom: 1px solid ${({ theme }) => theme.line};
`;

const Item = styled(Row)`
  height: 32px;
  padding: 0 ${({ theme }) => theme.space(3)} 0 ${({ theme }) => theme.space(4)};
  &:hover { background: ${({ theme }) => theme.hover}; }
  & > :last-child { margin-left: auto; }
`;

/** The variants of one model, which streams ask for as `model/variant`: add one from its file, or remove one. */
export function Variants({ model }: { model: string }) {
  const prefix = `${model}/`;
  const variants = useConnection((state) => state.catalog.models).filter((served) => served.id.startsWith(prefix)).map((served) => served.id.slice(prefix.length));
  const { addVariant, removeVariant, busy } = useAdmin();
  const [name, setName] = useState("");
  const picker = useRef<HTMLInputElement>(null);

  async function add(file: File | undefined) {
    if (!file) return;
    const added = await addVariant(model, name, new Uint8Array(await file.arrayBuffer()));
    if (added) setName("");
  }

  return (
    <Scroll style={{ height: "100%" }}>
      <Form>
        <Field label="Name"><Input $mono value={name} onChange={(event) => setName(event.target.value)} /></Field>
        <Button disabled={!name || !!busy} onClick={() => picker.current?.click()}>
          <Upload size={12} /> Add from file
        </Button>
        <input ref={picker} type="file" hidden onChange={(event) => { void add(event.target.files?.[0]); event.target.value = ""; }} />
      </Form>
      {variants.map((variant) => (
        <Item key={variant} $gap={2} $align="center">
          <Mono>{variant}</Mono>
          <IconButton $size="sm" aria-label={`Remove ${variant}`} disabled={!!busy} onClick={() => void removeVariant(model, variant)}>
            <Trash2 size={12} />
          </IconButton>
        </Item>
      ))}
    </Scroll>
  );
}
