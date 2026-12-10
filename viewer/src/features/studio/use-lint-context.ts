import { useMemo } from "react";

import type { LintContext } from "../../speech/lint";
import { useTarget } from "../../state/connection";

/** What the editor checks a document against: the selected model's manifest. */
export function useLintContext(): LintContext {
  const { model, capabilities } = useTarget();
  return useMemo(() => ({ capabilities, model }), [capabilities, model]);
}
