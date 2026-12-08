import { Download, Maximize2, Pause, Play, Volume2, VolumeX, ZoomIn, ZoomOut } from "lucide-react";
import type { RefObject } from "react";
import styled from "styled-components";

import type { PcmStore } from "../../audio/pcm-store";
import { player } from "../../audio/player";
import { encodeWav } from "../../audio/wav";
import { bridge } from "../../state/bridge";
import type { Run } from "../../state/run-model";
import { useUi } from "../../state/ui";
import { Button, IconButton } from "../../ui/Button";
import { Mono, Muted, Row, Spacer } from "../../ui/layout";
import { Slider } from "../../ui/Slider";
import { Switch } from "../../ui/Switch";
import { toast } from "../../ui/Toast";
import { Tooltip } from "../../ui/Tooltip";
import type { TimelineHandle } from "../timeline/Timeline";
import { usePlayback, usePlayhead } from "./use-player";

const Bar = styled.div`
  display: flex;
  align-items: center;
  gap: ${({ theme }) => theme.space(3)};
  height: 48px;
  padding: 0 ${({ theme }) => theme.space(3)};
  flex: none;
`;

const PlayButton = styled.button`
  display: grid;
  place-items: center;
  flex: none;
  width: 34px;
  height: 34px;
  border: 0;
  border-radius: 50%;
  background: ${({ theme }) => theme.fg};
  color: ${({ theme }) => theme.canvas};
  transition: transform 100ms, opacity 120ms;
  &:hover { transform: scale(1.06); }
  &:active { transform: scale(0.96); }
  &:disabled { opacity: 0.35; cursor: not-allowed; transform: none; }
`;

const Clock = styled(Mono)`
  font-size: ${({ theme }) => theme.size.md};
  font-variant-numeric: tabular-nums;
  min-width: 118px;
`;

function stamp(seconds: number): string {
  const minutes = Math.floor(seconds / 60);
  return `${minutes}:${(seconds % 60).toFixed(2).padStart(5, "0")}`;
}

async function download(run: Run, store: PcmStore): Promise<void> {
  const saved = await bridge.saveFile(`tinfer-take-${run.id}.wav`, encodeWav(store));
  if (saved) toast("good", "Saved");
}

interface Props {
  run: Run;
  store: PcmStore;
  duration: number;
  timeline: RefObject<TimelineHandle | null>;
}

export function TransportBar({ run, store, duration, timeline }: Props) {
  const { playing, volume } = usePlayback();
  const time = usePlayhead();
  const autoplay = useUi((state) => state.autoplay);
  const setAutoplay = useUi((state) => state.setAutoplay);
  return (
    <Bar>
      <PlayButton aria-label={playing ? "Pause" : "Play"} disabled={store.length === 0} onClick={() => player.toggle()}>
        {playing ? <Pause size={15} fill="currentColor" /> : <Play size={15} fill="currentColor" style={{ marginLeft: 2 }} />}
      </PlayButton>
      <Clock>
        {stamp(time)} <Muted>/ {stamp(duration)}</Muted>
      </Clock>
      <Row $gap={1.5} style={{ width: 132 }}>
        <IconButton $variant="ghost" $size="sm" aria-label="Mute" onClick={() => player.setVolume(volume === 0 ? 1 : 0)}>
          {volume === 0 ? <VolumeX size={14} /> : <Volume2 size={14} />}
        </IconButton>
        <Slider label="Volume" value={volume} min={0} max={1} step={0.01} onChange={(value) => player.setVolume(value)} />
      </Row>
      <Row $gap={2}>
        <Switch label="Autoplay" checked={autoplay} onChange={setAutoplay} />
        <Muted>Autoplay</Muted>
      </Row>
      <Spacer />
      <Row $gap={0.5}>
        <Tooltip content="Zoom out">
          <IconButton $variant="ghost" $size="sm" aria-label="Zoom out" onClick={() => timeline.current?.zoom(1 / 1.6)}>
            <ZoomOut size={14} />
          </IconButton>
        </Tooltip>
        <Tooltip content="Zoom in">
          <IconButton $variant="ghost" $size="sm" aria-label="Zoom in" onClick={() => timeline.current?.zoom(1.6)}>
            <ZoomIn size={14} />
          </IconButton>
        </Tooltip>
        <Tooltip content="Fit">
          <IconButton $variant="ghost" $size="sm" aria-label="Fit" onClick={() => timeline.current?.fit()}>
            <Maximize2 size={13} />
          </IconButton>
        </Tooltip>
      </Row>
      <Button $size="sm" disabled={store.length === 0 || run.status === "running"} onClick={() => void download(run, store)}>
        <Download size={13} /> WAV
      </Button>
    </Bar>
  );
}
