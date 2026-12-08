import { create } from "zustand";

import { load, save } from "./persist";

interface PresetsState {
  /** Texts the user kept, newest first. */
  saved: string[];
  keep: (text: string) => void;
  drop: (text: string) => void;
}

export const usePresets = create<PresetsState>((set, get) => ({
  saved: load<string[]>("presets", []),
  keep: (text) => {
    const saved = [text, ...get().saved.filter((candidate) => candidate !== text)];
    save("presets", saved);
    set({ saved });
  },
  drop: (text) => {
    const saved = get().saved.filter((candidate) => candidate !== text);
    save("presets", saved);
    set({ saved });
  },
}));
