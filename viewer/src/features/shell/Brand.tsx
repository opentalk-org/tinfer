import { useTheme } from "styled-components";

/** The mark: five bars of a waveform in the signal gradient. */
export function Brand({ size }: { size: number }) {
  const theme = useTheme();
  const bars = [0.42, 0.78, 1, 0.62, 0.34];
  const step = size / bars.length;
  return (
    <svg width={size} height={size} viewBox={`0 0 ${size} ${size}`} aria-hidden>
      <defs>
        <linearGradient id="brand" x1="0" x2="1" y1="0" y2="1">
          {theme.signal.map((colour, index) => (
            <stop key={colour} offset={index / (theme.signal.length - 1)} stopColor={colour} />
          ))}
        </linearGradient>
      </defs>
      {bars.map((height, index) => (
        <rect key={index} x={index * step + step * 0.2} y={(size * (1 - height)) / 2} width={step * 0.6} height={size * height} rx={step * 0.3} fill="url(#brand)" />
      ))}
    </svg>
  );
}
