import { supportOf } from "../../speech/features";
import { useTarget } from "../../state/connection";
import { useRequest } from "../../state/request";
import { Count } from "../../ui/Badge";
import { Field, Input, NumberInput } from "../../ui/Field";
import { Section } from "../../ui/Section";
import { Segmented } from "../../ui/Segmented";
import { Select } from "../../ui/Select";
import { ToggleChip } from "../../ui/Switch";
import { Context, Extensions, Lexicons, RequiredFeatures, Speakers } from "./GrpcExtras";
import { ModelSettings } from "./ModelSettings";
import { Chips, Pair, Problem, SwitchRow, useFieldError } from "./parts";

const KINDS = ["word", "character", "phoneme", "mark", "break", "viseme", "action"];

function toggled(list: string[], item: string): string[] {
  return list.includes(item) ? list.filter((candidate) => candidate !== item) : [...list, item];
}

/** Every field of a speech.v1 Config. */
export function GrpcPanel() {
  const grpc = useRequest((state) => state.grpc);
  const set = useRequest((state) => state.setGrpc);
  const { capabilities } = useTarget();
  const annotationError = useFieldError("annotations");
  const outputError = useFieldError("output");
  const seedError = useFieldError("seed");
  return (
    <>
      <Section title="Annotations" extra={<Count>{grpc.annotations.length}</Count>}>
        <Chips>
          {KINDS.map((kind) => {
            const { support } = supportOf(capabilities, `annotation.${kind}`);
            return (
              <ToggleChip key={kind} $on={grpc.annotations.includes(kind)} $tone={support === "unsupported" ? "bad" : undefined} title={support} onClick={() => set({ annotations: toggled(grpc.annotations, kind) })}>
                {kind}
              </ToggleChip>
            );
          })}
        </Chips>
        {annotationError && <Problem>{annotationError}</Problem>}
        <SwitchRow label="Allow approximation" checked={grpc.allowApproximation} onChange={(allowApproximation) => set({ allowApproximation })} />
        <SwitchRow label="Allow emulation" checked={grpc.allowEmulation} onChange={(allowEmulation) => set({ allowEmulation })} />
      </Section>
      {grpc.method === "incremental" && (
        <Section title="Incremental input">
          <Pair>
            <Field label="Chunk characters">
              <NumberInput value={grpc.chunkChars} min={1} onChange={(value) => set({ chunkChars: Math.max(1, value ?? 1) })} />
            </Field>
            <Field label="Delay ms">
              <NumberInput value={grpc.chunkDelayMs} min={0} onChange={(value) => set({ chunkDelayMs: Math.max(0, value ?? 0) })} />
            </Field>
          </Pair>
          <SwitchRow label="Manual flush" checked={grpc.manualFlush} onChange={(manualFlush) => set({ manualFlush })} />
          <SwitchRow label="Flush after sentences" checked={grpc.flushAfterSentences} onChange={(flushAfterSentences) => set({ flushAfterSentences })} />
        </Section>
      )}
      <Section title="Output" extra={<Count>{grpc.codec}/{grpc.container}</Count>}>
        <Pair>
          <Field label="Codec">
            <Select value={grpc.codec} onChange={(codec) => set({ codec })} custom options={["pcm", "opus", "mp3", "ulaw", "alaw"].map((value) => ({ value, label: value }))} />
          </Field>
          <Field label="Container">
            <Segmented stretch value={grpc.container} onChange={(container) => set({ container })} options={[{ value: "raw", label: "raw" }, { value: "wav", label: "wav" }, { value: "ogg", label: "ogg" }, { value: "mp3", label: "mp3" }]} />
          </Field>
          <Field label="Sample rate Hz">
            <NumberInput value={grpc.sampleRateHz} placeholder="model" onChange={(sampleRateHz) => set({ sampleRateHz })} />
          </Field>
          <Field label="Channels">
            <NumberInput value={grpc.channels} placeholder="1" onChange={(channels) => set({ channels })} />
          </Field>
          <Field label="Sample format">
            <Input $mono value={grpc.sampleFormat} placeholder="s16le" onChange={(event) => set({ sampleFormat: event.target.value })} />
          </Field>
          <Field label="Bit rate bps">
            <NumberInput value={grpc.bitRateBps} placeholder="—" onChange={(bitRateBps) => set({ bitRateBps })} />
          </Field>
        </Pair>
        <Field label="Framing">
          <Segmented stretch value={grpc.framing} onChange={(framing) => set({ framing })} options={[{ value: "", label: "default" }, { value: "byte_stream", label: "byte stream" }, { value: "packet", label: "packet" }]} />
        </Field>
        {outputError && <Problem>{outputError}</Problem>}
      </Section>
      <Section title="Speakers" extra={<Count>{grpc.speakers.length}</Count>} defaultOpen={grpc.speakers.length > 0}>
        <Speakers />
      </Section>
      <Section title="Generation" defaultOpen={grpc.seed !== undefined || grpc.requiredFeatures.length > 0}>
        <Field label="Seed" error={seedError}>
          <NumberInput value={grpc.seed} placeholder="random" min={0} onChange={(seed) => set({ seed })} />
        </Field>
        <RequiredFeatures />
      </Section>
      <Section title="Model settings" extra={<Count>{Object.keys(grpc.modelSettings).length}</Count>} defaultOpen={Object.keys(grpc.modelSettings).length > 0}>
        <ModelSettings />
      </Section>
      <Section title="Context" defaultOpen={false}>
        <Context />
      </Section>
      <Section title="Lexicons" extra={<Count>{grpc.lexicons.length}</Count>} defaultOpen={false}>
        <Lexicons />
      </Section>
      <Section title="Extensions" defaultOpen={false}>
        <Extensions />
      </Section>
    </>
  );
}
