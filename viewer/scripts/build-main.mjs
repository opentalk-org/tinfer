import { copyFile, mkdir } from "node:fs/promises";

import { build } from "esbuild";

// The main process loads the service definition at start, so it ships next to the bundle.
await mkdir("dist/main", { recursive: true });
await copyFile("../tinfer/proto/speech/v1/speech.proto", "dist/main/speech.proto");
await build({
  entryPoints: { main: "electron/main.ts", preload: "electron/preload.ts" },
  outdir: "dist/main",
  outExtension: { ".js": ".cjs" },
  bundle: true,
  platform: "node",
  format: "cjs",
  target: "node22",
  external: ["electron", "@grpc/grpc-js", "@grpc/proto-loader"],
  sourcemap: true,
});
