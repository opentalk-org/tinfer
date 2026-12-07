# Realtime Highlight Electron Example

This app plays Tinfer PCM audio as it arrives and highlights available timing data.

## Run

Start Tinfer's HTTP/WebSocket server on port `8000`, then:

```bash
cd examples/electron
npm install
npm start
```

Sync the catalog first. Model selection rebuilds the language list from the model metadata and selects its baked default.

The modes cover single-context WebSocket, multi-context WebSocket, regular audio/timing POST, and streaming audio/timing POST. Plain audio modes support playback and WAV saving without text highlighting.

## Verify

```bash
npm test
npm run check
```
