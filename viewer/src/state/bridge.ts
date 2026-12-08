import type { Bridge } from "../../shared/protocol";

declare global {
  interface Window {
    tinfer: Bridge;
  }
}

/** The main-process API. All network traffic goes through it, so no server needs CORS. */
export const bridge: Bridge = window.tinfer;
