import { create } from "zustand";

import { load, save } from "./persist";

export type View = "studio" | "calls" | "models";

interface UiState {
  view: View;
  theme: "dark" | "light";
  connectionOpen: boolean;
  autoplay: boolean;
  setView: (view: View) => void;
  toggleTheme: () => void;
  setConnectionOpen: (open: boolean) => void;
  setAutoplay: (autoplay: boolean) => void;
}

export const useUi = create<UiState>((set, get) => ({
  view: "studio",
  theme: load<"dark" | "light">("theme", "dark"),
  connectionOpen: false,
  autoplay: load("autoplay", true),
  setView: (view) => set({ view }),
  toggleTheme: () => {
    const theme = get().theme === "dark" ? "light" : "dark";
    save("theme", theme);
    set({ theme });
  },
  setConnectionOpen: (connectionOpen) => set({ connectionOpen }),
  setAutoplay: (autoplay) => {
    save("autoplay", autoplay);
    set({ autoplay });
  },
}));
