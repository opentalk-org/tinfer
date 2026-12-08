import { spawn } from "node:child_process";

import { createServer } from "vite";

// Serves the renderer with hot reload and points Electron at it.
const server = await createServer();
await server.listen();
const url = server.resolvedUrls.local[0];
await import("./build-main.mjs");
const electron = spawn("npx", ["electron", "."], { stdio: "inherit", env: { ...process.env, TINFER_VIEWER_DEV_URL: url } });
electron.on("exit", () => server.close().then(() => process.exit(0)));
