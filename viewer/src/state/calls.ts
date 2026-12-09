import { create } from "zustand";

import type { CallPrompt, CallSample } from "../../shared/protocol";
import { bytesPerSample, isLinear } from "../audio/format";
import type { LintContext } from "../speech/lint";
import { presetText, usablePresets } from "../speech/presets";
import { stripTags } from "../speech/scan";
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
  /** Sends a preset picked at random each time, in place of its own text. */
  random: boolean;
  /** Its document, for gRPC. */
  ssml: string;
  /** Its plain text, for the HTTP and WebSocket endpoints. */
  plain: string;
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
  /** Each request is said by a voice of the model picked at random, in place of the selected one. */
  randomVoice: boolean;
  /** Where the server's log is read over HTTP while calls run; empty reads none. */
  serverLog: string;
}

const GREETING = "Dzień dobry, tu wirtualna asystentka biura obsługi. W czym mogę pomóc?";
const NAME = "Czy mogę prosić o pani imię i nazwisko?";

const DEFAULTS: CallSettings = {
  script: [
    { label: "Greeting", random: false, ssml: spokenDocument(GREETING), plain: GREETING, times: 1 },
    { label: "Name", random: false, ssml: spokenDocument(NAME), plain: NAME, times: 1 },
    { label: "Reply", random: true, ssml: "", plain: "", times: 2 },
  ],
  calls: 50,
  seconds: 60,
  callerShare: 50,
  callerSpread: 80,
  staggerSeconds: 6,
  randomVoice: false,
  serverLog: "",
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
  /** The streams of the same time as the server measured them, from its log. */
  serverSamples: CallSample[];
  lines: Line[];
  startedAt: number;
  endedAt: number | null;
  change: (settings: Partial<CallSettings>) => void;
  start: (context: LintContext) => void;
  stop: () => void;
}

/** Whether requests carry markup: only the gRPC endpoint takes it. */
export function sendsMarkup(): boolean {
  return useRequest.getState().transport === "grpc";
}

/** The request the current settings make for `text`, with the bytes a second of its audio takes. */
function prompt(text: string, voice: string): { prompt: CallPrompt; bytesPerSecond: number } {
  const built = buildRun(text, voice);
  if (built.format && !isLinear(built.format)) throw new SettingsError("output_format", "Calls need a PCM or WAV format, to tell how long the audio is.");
  const bytesPerSecond = built.format ? bytesPerSample(built.format) * built.format.sampleRate : 0;
  return { prompt: { chars: spoken(text), spec: built.spec }, bytesPerSecond };
}

/** How many characters of `text` are said. */
function spoken(text: string): number {
  return (sendsMarkup() ? stripTags(text) : text).trim().length;
}

/** The texts a step may send to the current endpoint. */
export function textsOf(step: Step, language: string, context: LintContext): string[] {
  const markup = sendsMarkup();
  if (!step.random) return [markup ? step.ssml : step.plain];
  const saved = usePresets.getState().saved.map((text) => (markup ? spokenDocument(text) : text));
  return [...saved, ...usablePresets(language, markup, context).map((preset) => presetText(preset, markup))];
}

/** Characters a second of speech takes, to guess the load before any audio exists. */
const CHARS_PER_SECOND = 14;

/** The requests a second the settings should make once every call is under way. */
export function expectedRate(settings: CallSettings, language: string, context: LintContext): number {
  const steps = settings.script.flatMap((step) => Array.from({ length: step.times }, () => step));
  const chars = steps.map((step) => textsOf(step, language, context)).map((texts) => texts.reduce((sum, text) => sum + spoken(text), 0) / texts.length);
  const gap = chars.reduce((sum, count) => sum + count, 0) / steps.length / CHARS_PER_SECOND / (1 - settings.callerShare / 100);
  return settings.calls / gap;
}

export const useCalls = create<CallsState>((set, get) => ({
  settings: load("call-script", DEFAULTS),
  running: false,
  labels: [],
  samples: [],
  serverSamples: [],
  lines: [],
  startedAt: 0,
  endedAt: null,

  change: (change) => {
    const settings = { ...get().settings, ...change };
    save("call-script", settings);
    set({ settings });
  },

  start: (context) => {
    const { settings } = get();
    const { model, voice, catalog } = useConnection.getState();
    const all = catalog.voices.filter((candidate) => candidate.model === model).map((candidate) => candidate.id);
    const voices = settings.randomVoice ? all : [voice];
    const language = catalog.models.find((candidate) => candidate.id === model)?.defaultLanguage ?? "";
    const steps = settings.script.flatMap((step) => Array.from({ length: step.times }, () => step));
    const blank = steps.find((step) => !step.random && spoken(textsOf(step, language, context)[0]) === 0);
    if (blank) return toast("bad", `${blank.label} has no text.`);
    try {
      const built = steps.map((step) => textsOf(step, language, context).flatMap((text) => voices.map((each) => prompt(text, each))));
      if (voices.length === 0) return toast("bad", "The model has no voices.");
      pending.length = 0;
      pendingServer.length = 0;
      lines = Array.from({ length: settings.calls }, () => ({ step: null, last: null }));
      set({ running: true, samples: [], serverSamples: [], lines, labels: steps.map((step) => step.label), startedAt: performance.now(), endedAt: null });
      void bridge.startCalls({
        calls: settings.calls,
        seconds: settings.seconds,
        callerShare: settings.callerShare / 100,
        callerSpread: settings.callerSpread / 100,
        staggerMs: settings.staggerSeconds * 1000,
        bytesPerSecond: built[0][0].bytesPerSecond,
        script: built.map((options) => options.map((option) => option.prompt)),
        serverLog: settings.serverLog.trim(),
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
const pendingServer: CallSample[] = [];
let lines: Line[] = [];
let scheduled = false;

function publish(): void {
  scheduled = false;
  useCalls.setState((state) => ({ samples: [...state.samples, ...pending.splice(0)], serverSamples: [...state.serverSamples, ...pendingServer.splice(0)], lines: [...lines] }));
}

bridge.onCallEvent((event) => {
  if (event.type === "done") {
    publish();
    useCalls.setState({ running: false, endedAt: performance.now() });
    return;
  }
  if (event.type === "begin") lines[event.call] = { ...lines[event.call], step: event.step };
  else if (event.type === "server") pendingServer.push(event.sample);
  else {
    pending.push(event.sample);
    lines[event.sample.call] = { step: null, last: event.sample };
  }
  if (!scheduled) {
    scheduled = true;
    requestAnimationFrame(publish);
  }
});
