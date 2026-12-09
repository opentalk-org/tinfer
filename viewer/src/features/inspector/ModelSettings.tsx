import { useEffect } from "react";

import { useTarget } from "../../state/connection";
import { useRequest } from "../../state/request";
import { ToggleChip } from "../../ui/Switch";
import { useAdmin } from "../models/admin";
import { SettingsEditor } from "../models/SettingsEditor";
import type { JsonObject } from "../../../shared/protocol";
import { Chips, Problem, useFieldError } from "./parts";

const NONE: JsonObject = {};

/** The model's settings a stream sets over the model's own: each chip is one the model has. */
export function ModelSettings() {
  const settings = useRequest((state) => state.grpc.modelSettings);
  const set = useRequest((state) => state.setGrpc);
  const { model } = useTarget();
  const defaults = useAdmin((state) => state.instances.find((instance) => instance.config.id === model)?.config.settings) ?? NONE;
  const poll = useAdmin((state) => state.poll);
  // The model's settings come from the admin port, which the Models view may not have asked yet.
  useEffect(() => void poll(), [poll, model]);
  const error = useFieldError("extensions", "settings");
  const unset = Object.entries(defaults).filter(([name]) => !(name in settings));
  return (
    <>
      <Chips>
        {unset.map(([name, value]) => (
          <ToggleChip key={name} $on={false} onClick={() => set({ modelSettings: { ...settings, [name]: value } })}>
            {name}
          </ToggleChip>
        ))}
      </Chips>
      <SettingsEditor value={settings} onChange={(modelSettings) => set({ modelSettings })} />
      {error && <Problem>{error}</Problem>}
    </>
  );
}
