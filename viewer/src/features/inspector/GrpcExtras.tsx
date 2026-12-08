import { Plus, Trash2 } from "lucide-react";
import styled from "styled-components";

import { allFeatures, SUPPORT_TONE, supportOf } from "../../speech/features";
import { useTarget } from "../../state/connection";
import { useRequest } from "../../state/request";
import { Dot } from "../../ui/Badge";
import { Button, IconButton } from "../../ui/Button";
import { Field, Input, TextArea } from "../../ui/Field";
import { Mono } from "../../ui/layout";
import { Select } from "../../ui/Select";
import { ToggleChip } from "../../ui/Switch";
import { Chips, useFieldError } from "./parts";

const Line = styled.div`
  display: grid;
  grid-template-columns: minmax(0, 0.8fr) minmax(0, 1fr) auto;
  gap: ${({ theme }) => theme.space(1.5)};
  align-items: center;
`;

/** Aliases that `voice` and `tts:turn` may name, each bound to a saved voice. */
export function Speakers() {
  const speakers = useRequest((state) => state.grpc.speakers);
  const set = useRequest((state) => state.setGrpc);
  const { voices, voice } = useTarget();
  const error = useFieldError("speakers");
  const patch = (index: number, change: Partial<(typeof speakers)[number]>) =>
    set({ speakers: speakers.map((speaker, position) => (position === index ? { ...speaker, ...change } : speaker)) });
  return (
    <>
      {speakers.map((speaker, index) => (
        <Line key={index}>
          <Input $mono $invalid={!/^[A-Za-z_][A-Za-z0-9_.-]*$/.test(speaker.alias)} value={speaker.alias} placeholder="alias" onChange={(event) => patch(index, { alias: event.target.value })} />
          <Select value={speaker.voice} onChange={(next) => patch(index, { voice: next })} custom options={voices.map((value) => ({ value, label: value }))} />
          <IconButton $variant="ghost" aria-label="Remove speaker" onClick={() => set({ speakers: speakers.filter((_speaker, position) => position !== index) })}>
            <Trash2 size={13} />
          </IconButton>
        </Line>
      ))}
      {error && <Field label="" error={error}><span /></Field>}
      <Button $size="sm" onClick={() => set({ speakers: [...speakers, { alias: `speaker${speakers.length + 1}`, voice }] })}>
        <Plus size={12} /> Speaker
      </Button>
    </>
  );
}

/** Features the request refuses to run without. */
export function RequiredFeatures() {
  const required = useRequest((state) => state.grpc.requiredFeatures);
  const set = useRequest((state) => state.setGrpc);
  const { capabilities } = useTarget();
  const error = useFieldError("required_features");
  const options = allFeatures(capabilities ? [capabilities] : []).filter((feature) => !required.includes(feature.id));
  return (
    <Field label="Required features" error={error}>
      <Chips>
        {required.map((id) => (
          <ToggleChip key={id} $on onClick={() => set({ requiredFeatures: required.filter((candidate) => candidate !== id) })}>
            <Dot $size={6} $tone={SUPPORT_TONE[supportOf(capabilities, id).support]} />
            <Mono>{id}</Mono>
          </ToggleChip>
        ))}
      </Chips>
      <Select
        value=""
        placeholder="Add"
        searchable
        onChange={(id) => set({ requiredFeatures: [...required, id] })}
        options={options.map((feature) => ({ value: feature.id, label: <Mono>{feature.id}</Mono>, detail: <Dot $tone={SUPPORT_TONE[supportOf(capabilities, feature.id).support]} /> }))}
      />
    </Field>
  );
}

export function Context() {
  const previous = useRequest((state) => state.grpc.previousSsml);
  const next = useRequest((state) => state.grpc.nextSsml);
  const set = useRequest((state) => state.setGrpc);
  const error = useFieldError("previous", "next");
  return (
    <>
      <Field label="Previous SSML" error={error}>
        <TextArea value={previous} spellCheck={false} onChange={(event) => set({ previousSsml: event.target.value })} />
      </Field>
      <Field label="Next SSML">
        <TextArea value={next} spellCheck={false} onChange={(event) => set({ nextSsml: event.target.value })} />
      </Field>
    </>
  );
}

/** Request-local PLS documents, referenced from the document as request:lexicon/<key>. */
export function Lexicons() {
  const lexicons = useRequest((state) => state.grpc.lexicons);
  const set = useRequest((state) => state.setGrpc);
  const error = useFieldError("extensions", "lexicons");
  const patch = (index: number, change: Partial<(typeof lexicons)[number]>) =>
    set({ lexicons: lexicons.map((lexicon, position) => (position === index ? { ...lexicon, ...change } : lexicon)) });
  return (
    <>
      {lexicons.map((lexicon, index) => (
        <Field
          key={index}
          label={<Input $mono value={lexicon.key} placeholder="key" style={{ height: 24, width: 140 }} onChange={(event) => patch(index, { key: event.target.value })} />}
          trailing={
            <IconButton $variant="ghost" $size="sm" aria-label="Remove lexicon" onClick={() => set({ lexicons: lexicons.filter((_lexicon, position) => position !== index) })}>
              <Trash2 size={12} />
            </IconButton>
          }
        >
          <TextArea value={lexicon.xml} placeholder="<lexicon …>" spellCheck={false} onChange={(event) => patch(index, { xml: event.target.value })} />
        </Field>
      ))}
      {error && <Field label="" error={error}><span /></Field>}
      <Button $size="sm" onClick={() => set({ lexicons: [...lexicons, { key: `lex${lexicons.length + 1}`, xml: "" }] })}>
        <Plus size={12} /> Lexicon
      </Button>
    </>
  );
}

export function Extensions() {
  const extensions = useRequest((state) => state.grpc.extensions);
  const set = useRequest((state) => state.setGrpc);
  const error = useFieldError("extensions");
  return (
    <Field label="JSON" error={error}>
      <TextArea value={extensions} placeholder="{}" spellCheck={false} onChange={(event) => set({ extensions: event.target.value })} />
    </Field>
  );
}
