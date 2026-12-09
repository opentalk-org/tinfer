import { create } from "zustand";

import type { CallPrompt, CallSample } from "../../shared/protocol";
import { bytesPerSample, isLinear } from "../audio/format";
import { builtInPresets } from "../speech/presets";
import { spokenDocument } from "../speech/starter";
import { toast } from "../ui/Toast";
import { bridge } from "./bridge";
import { buildRun, SettingsError } from "./build";
import { useConnection } from "./connection";
import { load, save } from "./persist";
import { usePresets } from "./presets";
import { useRequest } from "./request";

/** A kind of request in a call's script. */
export interface Step {
  label: string;
  /** Sends a preset picked at random each time, in place of `text`. */
  random: boolean;
  text: string;
  /** How many requests in a row are of this kind. */
  times: number;
}

export interface CallSettings {
  script: Step[];
  calls: number;
  seconds: number;
  /** Percent of the time between two requests that is the caller's. */
  callerShare: number;
  /** Percent: how much the caller's time varies, as the sigma of a log-normal factor. */
  callerSpread: number;
  staggerSeconds: number;
}

const DEFAULTS: CallSettings = {
  script: [
    { label: "Greeting", random: false, text: "Dzień dobry, tu wirtualna asystentka biura obsługi. W czym mogę pomóc?", times: 1 },
    { label: "Name", random: false, text: "Czy mogę prosić o pani imię i nazwisko?", times: 1 },
    { label: "Reply", random: true, text: "", times: 2 },
  ],
  calls: 50,
  seconds: 60,
  callerShare: 50,
  callerSpread: 80,
  staggerSeconds: 6,
};

/** Where one simulated call is. */
export interface Line {
  /** The step of the request it has in flight; null while the caller talks. */
  step: number | null;
  /** Its last finished request. */
  last: CallSample | null;
}

interface CallsState {
  settings: CallSettings;
  running: boolean;
  /** The labels of the script the samples belong to, one per request of a call. */
  labels: string[];
  samples: CallSample[];
  lines: Line[];
  startedAt: number;
  endedAt: number | null;
  change: (settings: Partial<CallSettings>) => void;
  start: () => void;
  stop: () => void;
}

/** The request the current settings make for `text`, with the bytes a second of its audio takes. */
function prompt(text: string, language: string): { prompt: CallPrompt; bytesPerSecond: number } {
  const markup = useRequest.getState().transport === "grpc";
  const built = buildRun(markup ? spokenDocument(language, text) : text);
  if (built.format && !isLinear(built.format)) throw new SettingsError("output_format", "Calls need a PCM or WAV format, to tell how long the audio is.");
  const bytesPerSecond = built.format ? bytesPerSample(built.format) * built.format.sampleRate : 0;
  return { prompt: { chars: text.length, spec: built.spec }, bytesPerSecond };
}

/** The texts a step may say. */
export function textsOf(step: Step, language: string): string[] {
  return step.random ? [...usePresets.getState().saved, ...builtInPresets(language)] : [step.text.trim()];
}

/** Characters a second of speech takes, to guess the load before any audio exists. */
const CHARS_PER_SECOND = 14;

/** The requests a second the settings should make once every call is under way. */
export function expectedRate(settings: CallSettings, language: string): number {
  const steps = settings.script.flatMap((step) => Array.from({ length: step.times }, () => step));
  const chars = steps.map((step) => textsOf(step, language)).map((texts) => texts.reduce((sum, text) => sum + text.length, 0) / texts.length);
  const gap = chars.reduce((sum, count) => sum + count, 0) / steps.length / CHARS_PER_SECOND / (1 - settings.callerShare / 100);
  return settings.calls / gap;
}

export const useCalls = create<CallsState>((set, get) => ({
  settings: load("call-plan", DEFAULTS),
  running: false,
  labels: [],
  samples: [],
  lines: [],
  startedAt: 0,
  endedAt: null,

  change: (change) => {
    const settings = { ...get().settings, ...change };
    save("call-plan", settings);
    set({ settings });
  },

  start: () => {
    const { settings } = get();
    const { model, catalog } = useConnection.getState();
    const language = catalog.models.find((candidate) => candidate.id === model)?.defaultLanguage ?? "";
    const steps = settings.script.flatMap((step) => Array.from({ length: step.times }, () => step));
    const blank = steps.find((step) => !step.random && !step.text.trim());
    if (blank) return toast("bad", `${blank.label} has no text.`);
    try {
      const built = steps.map((step) => textsOf(step, language).map((text) => prompt(text, language)));
      if (built.length === 0) return;
      pending.length = 0;
      lines = Array.from({ length: settings.calls }, () => ({ step: null, last: null }));
      set({ running: true, samples: [], lines, labels: steps.map((step) => step.label), startedAt: performance.now(), endedAt: null });
      void bridge.startCalls({
        calls: settings.calls,
        seconds: settings.seconds,
        callerShare: settings.callerShare / 100,
        callerSpread: settings.callerSpread / 100,
        staggerMs: settings.staggerSeconds * 1000,
        bytesPerSecond: built[0][0].bytesPerSecond,
        script: built.map((options) => options.map((option) => option.prompt)),
      });
    } catch (error) {
      if (!(error instanceof SettingsError)) throw error;
      toast("bad", error.message);
    }
  },

  stop: () => void bridge.stopCalls(),
}));

/** Events arrive many a second; they are gathered here and published once per frame. */
const pending: CallSample[] = [];
let lines: Line[] = [];
let scheduled = false;

function publish(): void {
  scheduled = false;
  useCalls.setState((state) => ({ samples: [...state.samples, ...pending.splice(0)], lines: [...lines] }));
}

bridge.onCallEvent((event) => {
  if (event.type === "done") {
    publish();
    useCalls.setState({ running: false, endedAt: performance.now() });
    return;
  }
  if (event.type === "begin") lines[event.call] = { ...lines[event.call], step: event.step };
  else {
    pending.push(event.sample);
    lines[event.sample.call] = { step: null, last: event.sample };
  }
  if (!scheduled) {
    scheduled = true;
    requestAnimationFrame(publish);
  }
});
