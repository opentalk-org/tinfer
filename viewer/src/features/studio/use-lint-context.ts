import { useMemo } from "react";

import type { LintContext } from "../../speech/lint";
import { useTarget } from "../../state/connection";
import { useRequest } from "../../state/request";

/** What the editor checks a document against: the selected model's manifest and the request's speakers. */
export function useLintContext(): LintContext {
  const { model, capabilities } = useTarget();
  const speakers = useRequest((state) => state.grpc.speakers);
  const speakerKey = speakers.map((speaker) => speaker.alias).join("|");
  return useMemo(() => {
    return { capabilities, model, speakers: speakers.map((speaker) => speaker.alias).filter(Boolean) };
    // The key stands in for the array, which is rebuilt on every render.
  }, [capabilities, model, speakerKey]);
}
