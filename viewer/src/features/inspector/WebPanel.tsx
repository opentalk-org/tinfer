import { WEB_FORMATS } from "../../audio/format";
import { useTarget } from "../../state/connection";
import { useRequest } from "../../state/request";
import { Field, Input, NumberInput, TextArea } from "../../ui/Field";
import { Mono } from "../../ui/layout";
import { Section } from "../../ui/Section";
import { Segmented } from "../../ui/Segmented";
import { Select } from "../../ui/Select";
import { Pair, SwitchRow, Tunable, useFieldError } from "./parts";

/** Formats a WebSocket stream cannot carry. */
const SOCKET_EXCLUDED = /^(wav_|pcm_32000|pcm_48000)/;

const NORMALIZATION = [
  { value: "", label: "default" },
  { value: "auto", label: "auto" },
  { value: "on", label: "on" },
  { value: "off", label: "off" },
];

const BOOST = [
  { value: "", label: "default" },
  { value: "true", label: "on" },
  { value: "false", label: "off" },
];

/** Every field of the HTTP and WebSocket speech endpoints. */
export function WebPanel() {
  const web = useRequest((state) => state.web);
  const socket = useRequest((state) => state.transport === "ws");
  const set = useRequest((state) => state.setWeb);
  const { languages } = useTarget();
  const formatError = useFieldError("output_format");
  const scheduleError = useFieldError("chunk_length_schedule");
  const formats = WEB_FORMATS.filter((format) => !socket || !SOCKET_EXCLUDED.test(format));
  const format = socket ? web.wsFormat : web.httpFormat;
  return (
    <>
      <Section title="Output">
        <Field label="Format" error={formatError}>
          <Select value={format} searchable onChange={(value) => set(socket ? { wsFormat: value } : { httpFormat: value })} options={formats.map((value) => ({ value, label: <Mono>{value}</Mono> }))} />
        </Field>
        {socket && <SwitchRow label="Sync alignment" checked={web.syncAlignment} onChange={(syncAlignment) => set({ syncAlignment })} />}
        {!socket && (
          <Field label="Latency optimization">
            <Segmented stretch value={String(web.latency ?? "")} onChange={(value) => set({ latency: value === "" ? undefined : Number(value) })} options={["", "0", "1", "2", "3", "4"].map((value) => ({ value, label: value || "default" }))} />
          </Field>
        )}
      </Section>
      {socket && (
        <Section title="Streaming input">
          <Pair>
            <Field label="Words per message">
              <NumberInput value={web.pieceWords} min={1} onChange={(value) => set({ pieceWords: Math.max(1, value ?? 1) })} />
            </Field>
            <Field label="Delay ms">
              <NumberInput value={web.pieceDelayMs} min={0} onChange={(value) => set({ pieceDelayMs: Math.max(0, value ?? 0) })} />
            </Field>
          </Pair>
          <SwitchRow label="Auto mode" checked={web.autoMode} onChange={(autoMode) => set({ autoMode })} />
          <SwitchRow label="Try trigger generation" checked={web.triggerGeneration} onChange={(triggerGeneration) => set({ triggerGeneration })} />
          <SwitchRow label="Flush each message" checked={web.flushEach} onChange={(flushEach) => set({ flushEach })} />
          <Field label="Inactivity timeout s">
            <NumberInput value={web.inactivityTimeout} placeholder="server" min={1} max={180} onChange={(inactivityTimeout) => set({ inactivityTimeout })} />
          </Field>
        </Section>
      )}
      <Section title="Voice settings">
        <Tunable label="Speed" value={web.speed} min={0.7} max={1.2} step={0.01} rest={1} error={useFieldError("speed")} onChange={(speed) => set({ speed })} />
        <Tunable label="Stability" value={web.stability} min={0} max={1} step={0.01} rest={0.5} error={useFieldError("stability")} onChange={(stability) => set({ stability })} />
        <Tunable label="Similarity boost" value={web.similarityBoost} min={0} max={1} step={0.01} rest={0.5} error={useFieldError("similarity_boost")} onChange={(similarityBoost) => set({ similarityBoost })} />
        <Tunable label="Style" value={web.style} min={0} max={1} step={0.01} rest={0} error={useFieldError("style")} onChange={(style) => set({ style })} />
        <Tunable label="Alpha" value={web.alpha} min={0} max={1} step={0.01} rest={0.3} error={useFieldError("alpha")} onChange={(alpha) => set({ alpha })} />
        <Tunable label="Beta" value={web.beta} min={0} max={1} step={0.01} rest={0.7} error={useFieldError("beta")} onChange={(beta) => set({ beta })} />
        <Field label="Speaker boost">
          <Segmented stretch value={web.speakerBoost === undefined ? "" : String(web.speakerBoost)} onChange={(value) => set({ speakerBoost: value === "" ? undefined : value === "true" })} options={BOOST} />
        </Field>
      </Section>
      <Section title="Text">
        <Field label="Language">
          <Select value={web.languageCode} custom placeholder="model default" onChange={(languageCode) => set({ languageCode })} options={[{ value: "", label: "model default" }, ...languages.map((value) => ({ value, label: value }))]} />
        </Field>
        <Field label="Normalization">
          <Segmented stretch value={web.normalization} onChange={(normalization) => set({ normalization })} options={NORMALIZATION} />
        </Field>
        <Pair>
          <Field label="Chunk schedule" error={scheduleError}>
            <Input $mono value={web.chunkSchedule} placeholder="120, 160, 250" onChange={(event) => set({ chunkSchedule: event.target.value })} />
          </Field>
          <Field label="Seed" error={useFieldError("seed")}>
            <NumberInput value={web.seed} placeholder="random" min={0} onChange={(seed) => set({ seed })} />
          </Field>
        </Pair>
      </Section>
      {!socket && (
        <Section title="Context" defaultOpen={false}>
          <Field label="Previous text">
            <TextArea value={web.previousText} onChange={(event) => set({ previousText: event.target.value })} />
          </Field>
          <Field label="Next text">
            <TextArea value={web.nextText} onChange={(event) => set({ nextText: event.target.value })} />
          </Field>
        </Section>
      )}
    </>
  );
}
