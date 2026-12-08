import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

export default defineConfig({
  base: "./",
  plugins: [react()],
  build: { outDir: "dist/renderer", emptyOutDir: true, chunkSizeWarningLimit: 1500 },
  server: { port: 5199, strictPort: true },
});
