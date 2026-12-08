import { useMemo } from "react";

import type { LintContext } from "../../speech/lint";
import { PROVIDER, useTarget } from "../../state/connection";
import { useRequest } from "../../state/request";

/** What the editor checks a document against: the selected model, its voices and the request's speakers. */
export function useLintContext(): LintContext {
  const { model, capabilities, voices, languages } = useTarget();
  const speakers = useRequest((state) => state.grpc.speakers);
  const voiceKey = voices.join("|");
  const languageKey = languages.join("|");
  const speakerKey = speakers.map((speaker) => speaker.alias).join("|");
  return useMemo(() => {
    const aliases = speakers.map((speaker) => speaker.alias).filter(Boolean);
    return { capabilities, model, voices: [...aliases, ...voices.map((voice) => PROVIDER + voice)], speakers: aliases, languages };
    // The keys stand in for the arrays, which are rebuilt on every render.
  }, [capabilities, model, voiceKey, languageKey, speakerKey]);
}
