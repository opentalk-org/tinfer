import { create } from "zustand";

import { load, save } from "./persist";

/** What the editor lets other panels do to the document. */
export interface EditorHandle {
  /** Inserts a snippet; `$1` takes the current selection, later fields are tab stops. */
  insert: (snippet: string) => void;
  /** Highlights a range, e.g. the word being spoken; null clears it. */
  spotlight: (range: { from: number; to: number } | null) => void;
  /** Shows a server-reported problem at a position. */
  report: (problem: { at: number; message: string } | null) => void;
  focus: () => void;
}

interface DocumentState {
  /** The SSML document, for gRPC. */
  ssml: string;
  /** The plain text, for the HTTP and WebSocket endpoints. */
  plain: string;
  editor: EditorHandle | null;
  setSsml: (ssml: string) => void;
  setPlain: (plain: string) => void;
  setEditor: (editor: EditorHandle | null) => void;
}

export const useDocument = create<DocumentState>((set) => ({
  ssml: load("ssml", ""),
  plain: load("plain", ""),
  editor: null,
  setSsml: (ssml) => {
    save("ssml", ssml);
    set({ ssml });
  },
  setPlain: (plain) => {
    save("plain", plain);
    set({ plain });
  },
  setEditor: (editor) => set({ editor }),
}));
