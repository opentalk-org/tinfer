import { createGlobalStyle } from "styled-components";

export const GlobalStyle = createGlobalStyle`
  *, *::before, *::after { box-sizing: border-box; }
  html, body, #root { height: 100%; }
  body {
    margin: 0;
    overflow: hidden;
    background: ${({ theme }) => theme.backdrop}, ${({ theme }) => theme.canvas};
    color: ${({ theme }) => theme.fg};
    font: 400 ${({ theme }) => theme.size.md}/1.45 ${({ theme }) => theme.font.sans};
    font-feature-settings: "cv11", "ss01", "calt";
    -webkit-font-smoothing: antialiased;
    color-scheme: ${({ theme }) => theme.name};
    user-select: none;
    cursor: default;
  }
  button, input, textarea, select { font: inherit; color: inherit; }
  button { cursor: pointer; }
  ::selection { background: ${({ theme }) => theme.accentSoft}; }
  :focus-visible { outline: 2px solid ${({ theme }) => theme.accent}; outline-offset: 1px; }
  ::-webkit-scrollbar { width: 10px; height: 10px; }
  ::-webkit-scrollbar-thumb {
    background: ${({ theme }) => theme.line};
    border: 3px solid transparent;
    border-radius: 999px;
    background-clip: content-box;
  }
  ::-webkit-scrollbar-thumb:hover { background: ${({ theme }) => theme.strong}; background-clip: content-box; border: 3px solid transparent; }
  ::-webkit-scrollbar-corner { background: transparent; }
  @media (prefers-reduced-motion: reduce) {
    *, *::before, *::after { animation-duration: 0.01ms !important; transition-duration: 0.01ms !important; }
  }
`;
