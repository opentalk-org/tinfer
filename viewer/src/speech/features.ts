import type { Capabilities } from "../../shared/protocol";
import type { Tone } from "../ui/Badge";

export interface FeatureInfo {
  id: string;
  group: string;
  title: string;
}

/** Every feature id the protocol and this server family name, in display order. */
export const FEATURES: FeatureInfo[] = [
  { id: "stream.input", group: "Streaming", title: "Incremental SSML input" },
  { id: "stream.flush", group: "Streaming", title: "Flush a prefix mid-stream" },
  { id: "completion.generated", group: "Streaming", title: "Completion confirmed by the generator" },
  { id: "ssml.speak", group: "Structure", title: "Document root" },
  { id: "ssml.p", group: "Structure", title: "Paragraphs" },
  { id: "ssml.s", group: "Structure", title: "Sentences" },
  { id: "tts.turn", group: "Structure", title: "Dialogue turns" },
  { id: "voice.id", group: "Voice", title: "Saved voices by id" },
  { id: "ssml.voice", group: "Voice", title: "Voice switching" },
  { id: "ssml.voice.stability", group: "Voice", title: "Voice stability" },
  { id: "tts.style", group: "Voice", title: "Speaking styles" },
  { id: "ssml.prosody.rate", group: "Prosody", title: "Speaking rate" },
  { id: "ssml.prosody.pitch", group: "Prosody", title: "Pitch shift" },
  { id: "ssml.prosody.volume", group: "Prosody", title: "Volume" },
  { id: "ssml.prosody.duration", group: "Prosody", title: "Exact duration" },
  { id: "ssml.emphasis", group: "Prosody", title: "Emphasis" },
  { id: "ssml.break", group: "Timing", title: "Timed breaks" },
  { id: "ssml.break.strength", group: "Timing", title: "Break strengths" },
  { id: "tts.pause", group: "Timing", title: "Flexible pauses" },
  { id: "ssml.mark", group: "Timing", title: "Marks" },
  { id: "ssml.lang", group: "Text", title: "Language switching" },
  { id: "ssml.lang.und", group: "Text", title: "Language detection" },
  { id: "ssml.sub", group: "Text", title: "Substitution" },
  { id: "ssml.say-as", group: "Text", title: "Say-as interpretation" },
  { id: "tts.normalize", group: "Text", title: "Normalization control" },
  { id: "ssml.lexicon", group: "Text", title: "Pronunciation lexicons" },
  { id: "ssml.phoneme", group: "Text", title: "Phoneme input" },
  { id: "tts.do", group: "Provider", title: "Vocal actions" },
  { id: "ssml.audio", group: "Provider", title: "Audio clips" },
  { id: "tts.options", group: "Provider", title: "Provider options" },
  { id: "tts.native", group: "Provider", title: "Native markup" },
  { id: "annotation.word", group: "Annotations", title: "Word timings" },
  { id: "annotation.character", group: "Annotations", title: "Character timings" },
  { id: "annotation.phoneme", group: "Annotations", title: "Phoneme timings" },
  { id: "annotation.mark", group: "Annotations", title: "Mark events" },
  { id: "annotation.break", group: "Annotations", title: "Break events" },
  { id: "annotation.viseme", group: "Annotations", title: "Viseme timings" },
  { id: "annotation.action", group: "Annotations", title: "Action events" },
];

export const FEATURE_GROUPS = ["Streaming", "Structure", "Voice", "Prosody", "Timing", "Text", "Provider", "Annotations"];

export type Support = "native" | "emulated" | "approximate" | "unsupported" | "unknown";

export interface Resolved {
  support: Support;
  detail: string;
}

/** How the model handles a feature. Unknown until its capabilities have been fetched. */
export function supportOf(capabilities: Capabilities | null, id: string): Resolved {
  if (!capabilities) return { support: "unknown", detail: "" };
  const feature = capabilities.features.find((candidate) => candidate.id === id);
  if (!feature) return { support: "unsupported", detail: "" };
  return { support: feature.implementation as Support, detail: feature.detail };
}

export const SUPPORT_TONE: Record<Support, Tone> = {
  native: "good",
  emulated: "warn",
  approximate: "warn",
  unsupported: "bad",
  unknown: "idle",
};

/** The known features, plus any the server reports that this list does not name. */
export function allFeatures(reported: Capabilities[]): FeatureInfo[] {
  const known = new Set(FEATURES.map((feature) => feature.id));
  const extra = new Set(reported.flatMap((capabilities) => capabilities.features.map((feature) => feature.id)).filter((id) => !known.has(id)));
  return [...FEATURES, ...[...extra].map((id) => ({ id, group: "Other", title: id }))];
}
