import { useEffect, useState, useSyncExternalStore } from "react";

import { player } from "../../audio/player";

const subscribe = (listener: () => void) => player.subscribe(listener);

/** Whether audio is playing, and the volume. */
export function usePlayback() {
  const playing = useSyncExternalStore(subscribe, () => player.playing);
  const volume = useSyncExternalStore(subscribe, () => player.volume);
  return { playing, volume };
}

/** The playback position, refreshed about fifteen times a second for a clock readout. */
export function usePlayhead(): number {
  const [time, setTime] = useState(0);
  useEffect(() => {
    const timer = window.setInterval(() => setTime(player.time), 66);
    return () => window.clearInterval(timer);
  }, []);
  return time;
}
