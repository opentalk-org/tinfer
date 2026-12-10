import { allFeatures, SUPPORT_TONE, supportOf } from "../../speech/features";
import { useTarget } from "../../state/connection";
import { useRequest } from "../../state/request";
import { Dot } from "../../ui/Badge";
import { Field, TextArea } from "../../ui/Field";
import { Mono } from "../../ui/layout";
import { Select } from "../../ui/Select";
import { ToggleChip } from "../../ui/Switch";
import { Chips, useFieldError } from "./parts";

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
