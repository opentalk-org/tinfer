/**
 * Design tokens. Neutrals are a warm ink ramp (inset < canvas < rail < surface < raised);
 * panels float on a lit backdrop, so depth comes from tone and shadow as well as borders. The accent marks interactive selection only; support states
 * and timeline lanes have their own colours so they never read as selection.
 */
const shared = {
  font: {
    sans: '"Inter Variable", -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif',
    mono: '"JetBrains Mono Variable", ui-monospace, "SF Mono", Menlo, monospace',
  },
  size: { xs: "11px", sm: "12px", md: "13px", lg: "15px", xl: "19px", hero: "44px" },
  space: (steps: number) => `${steps * 4}px`,
  radius: { sm: "5px", md: "8px", lg: "12px", pill: "999px" },
  control: "30px",
  /** The brand gradient: only the mark and the played part of a waveform use it. */
  signal: ["#8fb4ff", "#b79cf5", "#f59aa8", "#ffb977"],
  ease: "cubic-bezier(0.2, 0.7, 0.2, 1)",
};

const dark = {
  ...shared,
  name: "dark" as "dark" | "light",
  canvas: "#100f0e",
  inset: "#0b0a09",
  rail: "#161513",
  surface: "#1e1d1a",
  raised: "#292724",
  hover: "#32302b",
  line: "#2d2b27",
  backdrop: "radial-gradient(1100px 520px at 50% -160px, rgb(143 180 255 / 0.17), transparent 70%), radial-gradient(900px 600px at 100% 100%, rgb(245 154 168 / 0.09), transparent 70%)",
  lift: "inset 0 1px 0 rgb(255 255 255 / 0.05), 0 14px 36px rgb(0 0 0 / 0.38)",
  strong: "#57524a",
  fg: "#ece8e1",
  secondary: "#c5c0b7",
  muted: "#a09b92",
  disabled: "#6c675f",
  accent: "#8fb4ff",
  accentHover: "#aecbff",
  accentFg: "#0c1424",
  accentSoft: "#232c40",
  good: "#7dc497",
  goodSoft: "#1d3026",
  warn: "#e6b85c",
  warnSoft: "#39301a",
  bad: "#ea8279",
  badSoft: "#3d2320",
  idle: "#a09b92",
  idleSoft: "#2f2d29",
  /** Timeline lanes and syntax; neighbours differ in hue and lightness. */
  series: ["#ffb977", "#9d97f0", "#4fd4e8", "#86c46f", "#f7a3d2", "#e0cb62"],
  shadow: "0 8px 28px rgb(0 0 0 / 0.42), 0 0 0 1px rgb(0 0 0 / 0.2)",
  scrim: "rgb(8 7 6 / 0.62)",
};

const light: typeof dark = {
  ...shared,
  name: "light",
  canvas: "#e9e5dd",
  inset: "#ebe7df",
  rail: "#f1eee8",
  surface: "#fbfaf7",
  backdrop: "radial-gradient(1100px 520px at 50% -160px, rgb(47 98 200 / 0.09), transparent 70%), radial-gradient(900px 600px at 100% 100%, rgb(191 106 11 / 0.05), transparent 70%)",
  lift: "inset 0 1px 0 rgb(255 255 255 / 0.9), 0 10px 28px rgb(40 34 20 / 0.09)",
  raised: "#ffffff",
  hover: "#ece8e0",
  line: "#dcd7cd",
  strong: "#a8a297",
  fg: "#1f1e1b",
  secondary: "#45423d",
  muted: "#6a665f",
  disabled: "#a5a097",
  accent: "#2f62c8",
  accentHover: "#2050b0",
  accentFg: "#ffffff",
  accentSoft: "#dde7fb",
  good: "#22774a",
  goodSoft: "#d9efe1",
  warn: "#8d5d0a",
  warnSoft: "#f6e8c6",
  bad: "#b23a33",
  badSoft: "#f9e0dd",
  idle: "#6a665f",
  idleSoft: "#e4e0d8",
  series: ["#bf6a0b", "#5f55c0", "#0b8fa3", "#3a7d22", "#bd5a97", "#8c7c06"],
  shadow: "0 8px 28px rgb(40 34 20 / 0.16), 0 0 0 1px rgb(40 34 20 / 0.06)",
  scrim: "rgb(40 36 28 / 0.36)",
};

export type Theme = typeof dark;
export const themes = { dark, light };
