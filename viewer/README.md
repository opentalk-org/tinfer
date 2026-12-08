# tinfer viewer

A desktop studio for a tinfer server: write SSML with highlighting and auto-tips, send it
over gRPC, HTTP or WebSocket, and watch the audio, chunks and alignments arrive.

## Run

```bash
npm install
npm start        # build, then open the app
npm run dev      # the same with hot reload
```

On first launch, enter the server host and its three ports (gRPC 50051, HTTP 8000,
admin 8001). The admin port binds to localhost on the server, so forward it to manage
models on a remote machine: `ssh -L 8001:127.0.0.1:8001 <host>`.

## Build an installer

```bash
npm run package  # macOS .dmg or Linux AppImage, in release/
```

## Layout

| Path | Contents |
|---|---|
| `electron/` | Main process: gRPC, HTTP and WebSocket clients. The renderer never opens a socket. |
| `shared/protocol.ts` | Types both sides share, including the bridge API. |
| `src/speech/` | The speech.v1 SSML profile, feature list and linter. |
| `src/editor/` | The CodeMirror editor: theme, completion, lint, hover tips. |
| `src/audio/` | Stream decoding, the growing sample store and the streaming player. |
| `src/features/` | Screens: studio, timeline, result, inspector, models, shell. |
| `src/state/` | Stores: connection, request settings, document, runs. |
| `src/ui/` | The component kit. |

## Checks

```bash
npm run typecheck
npm test
```
