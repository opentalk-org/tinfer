import { useEffect, useRef } from "react";
import styled, { keyframes, useTheme } from "styled-components";

import { Brand } from "./Brand";
import { ConnectionForm } from "./ConnectionForm";

const rise = keyframes`
  from { opacity: 0; transform: translateY(14px); }
  to { opacity: 1; transform: none; }
`;

const Page = styled.div`
  position: relative;
  display: grid;
  place-items: center;
  height: 100%;
  overflow: hidden;
  canvas { position: absolute; inset: 0; width: 100%; height: 100%; }
`;

const Sheet = styled.div`
  position: relative;
  width: 440px;
  padding: ${({ theme }) => theme.space(8)} ${({ theme }) => theme.space(8)} ${({ theme }) => theme.space(7)};
  background: ${({ theme }) => theme.surface}e8;
  backdrop-filter: blur(18px);
  border: 1px solid ${({ theme }) => theme.line};
  border-radius: 20px;
  box-shadow: ${({ theme }) => theme.shadow};
  animation: ${rise} 520ms ${({ theme }) => theme.ease} both;
`;

const Title = styled.h1`
  display: flex;
  align-items: center;
  gap: ${({ theme }) => theme.space(3)};
  margin: 0 0 ${({ theme }) => theme.space(7)};
  font-size: 30px;
  font-weight: 650;
  letter-spacing: -0.03em;
  span { color: ${({ theme }) => theme.muted}; font-weight: 400; }
`;

/** A slow field of waveform bars drifting behind the sheet. */
function useBackdrop(colours: string[], dim: string) {
  const canvas = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const element = canvas.current!;
    const context = element.getContext("2d")!;
    let frame = 0;
    const draw = (now: number) => {
      frame = requestAnimationFrame(draw);
      const ratio = window.devicePixelRatio;
      const width = element.clientWidth;
      const height = element.clientHeight;
      if (element.width !== width * ratio) {
        element.width = width * ratio;
        element.height = height * ratio;
      }
      context.setTransform(ratio, 0, 0, ratio, 0, 0);
      context.clearRect(0, 0, width, height);
      const gradient = context.createLinearGradient(0, 0, width, 0);
      colours.forEach((colour, index) => gradient.addColorStop(index / (colours.length - 1), colour));
      const t = now / 1000;
      for (let x = 0; x < width; x += 7) {
        const u = x / width;
        const envelope = Math.sin(u * Math.PI) ** 1.5;
        const wave = Math.sin(u * 22 + t * 0.9) * Math.sin(u * 7.3 - t * 0.5) * Math.cos(u * 41 + t * 0.35);
        const half = 6 + Math.abs(wave) * envelope * height * 0.27;
        context.globalAlpha = 0.1 + envelope * 0.3;
        context.fillStyle = gradient;
        context.beginPath();
        context.roundRect(x, height / 2 - half, 3, half * 2, 1.5);
        context.fill();
      }
      context.globalAlpha = 1;
      const vignette = context.createRadialGradient(width / 2, height / 2, 120, width / 2, height / 2, width * 0.6);
      vignette.addColorStop(0, `${dim}00`);
      vignette.addColorStop(1, dim);
      context.fillStyle = vignette;
      context.fillRect(0, 0, width, height);
    };
    frame = requestAnimationFrame(draw);
    return () => cancelAnimationFrame(frame);
  }, [colours, dim]);
  return canvas;
}

/** The first screen: where is the server? */
export function Welcome() {
  const theme = useTheme();
  const canvas = useBackdrop(theme.signal, theme.canvas);
  return (
    <Page>
      <canvas ref={canvas} />
      <Sheet>
        <Title>
          <Brand size={34} />
          tinfer <span>viewer</span>
        </Title>
        <ConnectionForm />
      </Sheet>
    </Page>
  );
}
