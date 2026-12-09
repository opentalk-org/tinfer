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
  grid-template-columns: 180px minmax(0, 1fr) auto;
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

/** The voices of one model: add one from a sound file, or remove one. */
export function Voices({ model }: { model: string }) {
  const voices = useConnection((state) => state.catalog.voices).filter((voice) => voice.model === model);
  const { addVoice, removeVoice, busy } = useAdmin();
  const [name, setName] = useState("");
  const [text, setText] = useState("");
  const picker = useRef<HTMLInputElement>(null);

  async function add(file: File | undefined) {
    if (!file) return;
    const added = await addVoice(model, name, text, new Uint8Array(await file.arrayBuffer()));
    if (added) { setName(""); setText(""); }
  }

  return (
    <Scroll style={{ height: "100%" }}>
      <Form>
        <Field label="Name"><Input $mono value={name} onChange={(event) => setName(event.target.value)} /></Field>
        <Field label="Transcript"><Input value={text} onChange={(event) => setText(event.target.value)} /></Field>
        <Button disabled={!name || !!busy} onClick={() => picker.current?.click()}>
          <Upload size={12} /> Add from file
        </Button>
        <input ref={picker} type="file" accept="audio/*" hidden onChange={(event) => { void add(event.target.files?.[0]); event.target.value = ""; }} />
      </Form>
      {voices.map((voice) => (
        <Item key={voice.id} $gap={2} $align="center">
          <Mono>{voice.id}</Mono>
          <IconButton $size="sm" aria-label={`Remove ${voice.id}`} disabled={!!busy} onClick={() => void removeVoice(model, voice.id)}>
            <Trash2 size={12} />
          </IconButton>
        </Item>
      ))}
    </Scroll>
  );
}
