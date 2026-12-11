import { useEffect, useImperativeHandle, useMemo, useRef, useState, type PointerEvent, type Ref } from "react";
import styled, { useTheme } from "styled-components";

import type { PcmStore } from "../../audio/pcm-store";
import { player } from "../../audio/player";
import { ByteMap } from "../../speech/bytes";
import { useDocument } from "../../state/document";
import type { Run } from "../../state/run-model";
import { paint } from "./paint";
import { Readout } from "./Readout";
import { durationOf, endOf, fit, hit, lanesOf, toSeconds, type Lane, type Target, type View } from "./scene";

const GUTTER = 84;

const Wrap = styled.div`
  position: relative;
  display: flex;
  flex: none;
  background: ${({ theme }) => theme.inset};
  border-top: 1px solid ${({ theme }) => theme.line};
  border-bottom: 1px solid ${({ theme }) => theme.line};
`;

const Gutter = styled.div`
  flex: none;
  width: ${GUTTER}px;
  border-right: 1px solid ${({ theme }) => theme.line};
  background: ${({ theme }) => theme.surface};
`;

const Label = styled.div<{ $tint?: string }>`
  display: flex;
  align-items: center;
  gap: 6px;
  padding: 0 ${({ theme }) => theme.space(3)};
  font-size: ${({ theme }) => theme.size.xs};
  font-weight: 600;
  color: ${({ theme }) => theme.muted};
  border-top: 1px solid ${({ theme }) => theme.line};
  &:first-child { border-top: 0; }
  &::before {
    content: "";
    display: ${({ $tint }) => ($tint ? "block" : "none")};
    width: 6px;
    height: 6px;
    border-radius: 2px;
    background: ${({ $tint }) => $tint};
  }
`;

const Track = styled.div`
  position: relative;
  flex: 1;
  min-width: 0;
  canvas { display: block; cursor: crosshair; touch-action: none; }
`;

export interface TimelineHandle {
  fit: () => void;
  zoom: (factor: number) => void;
}

interface Props {
  run: Run;
  store: PcmStore;
  ref: Ref<TimelineHandle>;
}

/** The annotation being spoken, from the most readable lane that has one. */
function speaking(lanes: Lane[], time: number) {
  for (const kind of ["word", "character", "phoneme"]) {
    const lane = lanes.find((candidate) => candidate.kind === kind);
    const active = lane?.items.find((item) => time * 1e6 >= (item.startUs ?? 0) && time * 1e6 < endOf(lane, item));
    if (lane) return active ?? null;
  }
  return null;
}

export function Timeline({ run, store, ref }: Props) {
  const theme = useTheme();
  const canvas = useRef<HTMLCanvasElement>(null);
  const track = useRef<HTMLDivElement>(null);
  const view = useRef<View>({ start: 0, scale: 100 });
  const follow = useRef(true);
  const hover = useRef<Target | null>(null);
  const spoken = useRef<unknown>(null);
  const [width, setWidth] = useState(0);
  const [readout, setReadout] = useState<{ target: Target; x: number; y: number } | null>(null);
  const lanes = useMemo(() => lanesOf(run), [run]);
  const height = lanes.reduce((total, lane) => total + lane.height, 0);
  const bytes = useMemo(() => new ByteMap(run.source), [run.source]);
  const live = useRef({ run, lanes, bytes, theme, height, width });
  live.current = { run, lanes, bytes, theme, height, width };

  useEffect(() => {
    const observer = new ResizeObserver(([entry]) => setWidth(Math.floor(entry.contentRect.width)));
    observer.observe(track.current!);
    return () => observer.disconnect();
  }, []);

  useEffect(() => {
    follow.current = true;
  }, [run.id]);

  useImperativeHandle(ref, () => ({
    fit: () => {
      follow.current = true;
    },
    zoom: (factor) => {
      const centre = toSeconds(view.current, live.current.width / 2);
      follow.current = false;
      view.current = { scale: view.current.scale * factor, start: Math.max(0, centre - live.current.width / 2 / (view.current.scale * factor)) };
    },
  }));

  useEffect(() => {
    let frame = 0;
    let last = "";
    const context = canvas.current!.getContext("2d")!;
    const draw = () => {
      frame = requestAnimationFrame(draw);
      const state = live.current;
      if (state.width === 0) return;
      const duration = durationOf(state.run, store);
      const time = player.time;
      if (follow.current) view.current = fit(duration, state.width);
      else if (player.playing && (time - view.current.start) * view.current.scale > state.width - 24) view.current = { ...view.current, start: time - 24 / view.current.scale };
      const running = state.run.status === "running";
      const signature = `${state.run.id}/${state.run.rev}/${store.version}/${time}/${view.current.start}/${view.current.scale}/${state.width}/${state.height}/${state.theme.name}/${running}`;
      if (signature === last && hover.current === null && !running) return;
      last = signature;
      const ratio = window.devicePixelRatio;
      const element = canvas.current!;
      if (element.width !== state.width * ratio || element.height !== state.height * ratio) {
        element.width = state.width * ratio;
        element.height = state.height * ratio;
      }
      context.setTransform(ratio, 0, 0, ratio, 0, 0);
      const elapsed = Date.now() - state.run.startedAt;
      paint({ context, width: state.width, theme: state.theme, view: view.current, run: state.run, store, lanes: state.lanes, time, hover: hover.current, elapsed }, state.height);
      const active = player.playing ? speaking(state.lanes, time) : null;
      if (active !== spoken.current && (player.playing || spoken.current)) {
        spoken.current = active;
        const source = active?.sources[0];
        const editor = useDocument.getState();
        const current = state.run.spec.transport === "grpc" ? editor.ssml : editor.plain;
        editor.editor?.spotlight(source && current === state.run.source ? { from: state.bytes.index(source.start), to: state.bytes.index(source.end) } : null);
      }
    };
    frame = requestAnimationFrame(draw);
    return () => cancelAnimationFrame(frame);
  }, [store]);

  const locate = (event: PointerEvent) => {
    const box = canvas.current!.getBoundingClientRect();
    return { x: event.clientX - box.left, y: event.clientY - box.top };
  };

  const onMove = (event: PointerEvent) => {
    const { x, y } = locate(event);
    if (event.buttons === 1 && event.currentTarget.hasPointerCapture(event.pointerId)) return player.seek(toSeconds(view.current, x));
    const target = hit({ lanes, view: view.current, run, store }, x, y);
    hover.current = target;
    setReadout(target ? { target, x, y } : null);
    if (player.playing) return;
    const source = target && "annotation" in target ? target.annotation.sources[0] : undefined;
    useDocument.getState().editor?.spotlight(source ? { from: bytes.index(source.start), to: bytes.index(source.end) } : null);
  };

  const onDown = (event: PointerEvent) => {
    const { x, y } = locate(event);
    const target = hit({ lanes, view: view.current, run, store }, x, y);
    if (target && "annotation" in target) return player.seek((target.annotation.startUs ?? 0) / 1e6);
    if (target && "chunk" in target) return player.seek(target.chunk.start);
    event.currentTarget.setPointerCapture(event.pointerId);
    player.seek(toSeconds(view.current, x));
  };

  const onLeave = () => {
    hover.current = null;
    setReadout(null);
    if (!player.playing) useDocument.getState().editor?.spotlight(null);
  };

  useEffect(() => {
    const element = canvas.current!;
    const onWheel = (event: WheelEvent) => {
      event.preventDefault();
      const state = live.current;
      const duration = durationOf(state.run, store);
      follow.current = false;
      const x = event.clientX - element.getBoundingClientRect().left;
      const current = view.current;
      if (Math.abs(event.deltaX) > Math.abs(event.deltaY) || event.shiftKey) {
        const shift = (event.deltaX || event.deltaY) / current.scale;
        view.current = { ...current, start: Math.max(0, Math.min(duration, current.start + shift)) };
        return;
      }
      const least = state.width / Math.max(duration * 1.02, 2.5);
      const scale = Math.max(least, Math.min(6000, current.scale * Math.exp(-event.deltaY * 0.0022)));
      const anchor = toSeconds(current, x);
      view.current = { scale, start: Math.max(0, anchor - x / scale) };
      if (scale === least) follow.current = true;
    };
    element.addEventListener("wheel", onWheel, { passive: false });
    return () => element.removeEventListener("wheel", onWheel);
  }, [store]);

  const tints: Record<string, string> = { word: theme.series[0], character: theme.series[2], phoneme: theme.series[1], events: theme.series[4] };
  const span = readout && "chunk" in readout.target ? ([readout.target.chunk.start, readout.target.chunk.end] as [number, number]) : null;
  return (
    <Wrap>
      <Gutter>
        {lanes.map((lane) => (
          <Label key={lane.kind} $tint={tints[lane.kind]} style={{ height: lane.height }}>
            {lane.label}
          </Label>
        ))}
      </Gutter>
      <Track ref={track}>
        <canvas
          ref={canvas}
          style={{ width, height }}
          onPointerMove={onMove}
          onPointerDown={onDown}
          onPointerLeave={onLeave}
          onDoubleClick={() => (follow.current = true)}
        />
        {readout && <Readout target={readout.target} x={readout.x} y={readout.y} span={span} flip={readout.x > width - 260} />}
      </Track>
    </Wrap>
  );
}
