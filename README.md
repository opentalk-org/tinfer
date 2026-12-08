# Tinfer

Streaming TTS inference with ElevenLabs-compatible HTTP/WebSocket APIs and an SSML gRPC protocol.
The Rust engine schedules streams, batches model calls, and cuts text into synthesis units.
StyleTTS2 runs on tinfer's own CUDA runtime: Rust host code, hand-written kernels, CUDA graphs.

## Repository layout

| Directory | Purpose |
| --- | --- |
| `tinfer/` | Rust server, engine, CUDA runtime and kernels, and Rust tests |
| `tools/model_conversion/` | Python model/voice conversion package and its tests |
| `examples/` | Python and browser clients |
| `viewer/` | Desktop studio: SSML editor, all three transports, audio and alignment timeline, model management |
| `docs/astro/` | Documentation website |
| `nix/` | Development environment and server/image packaging |
| `artifacts/` | Ignored source models, converted bundles, and generated audio |

## Run

StyleTTS2 needs an NVIDIA GPU (Ampere or newer) and its driver.

```bash
nix develop .#cuda
cargo run --release --manifest-path tinfer/Cargo.toml --features cuda -- tinfer/config.yaml
```

Set the model's `device` to `cuda:N` (or `auto` for the first GPU), `max_batch` to at most 16,
`max_streams` to the streams it serves at once (more are refused as busy: HTTP 503, gRPC
`RESOURCE_EXHAUSTED`), and `path` to its export directory, which must contain `model.toml`, `voices/*.tinf`, and
`native/weights.safetensors`. The configured model settings in `tinfer/config.yaml` are required.

```bash
curl -H 'Content-Type: application/json' \
  -d '{"text":"Dzień dobry.","model_id":"magda"}' \
  'http://localhost:8000/v1/text-to-speech/magda_001?output_format=pcm_24000' \
  -o speech.pcm
```

## Model conversion

Python is used only for model export. The model definitions under `tools/model_conversion/` support
these tools; there is no Python inference engine or server.

```bash
uv sync
uv run tinfer-export-native artifacts/sources/magda/model.pth artifacts/sources/magda/config.yml \
  --plbert-config tools/model_conversion/plbert/config.yml \
  --symbols-file tools/model_conversion/symbols/styletts2_polish_symbols.json \
  --supported-languages pl --default-language pl -o artifacts/models/magda
uv run tinfer-convert-voices artifacts/sources/magda/model.pth artifacts/sources/magda/config.yml \
  --plbert-config tools/model_conversion/plbert/config.yml \
  artifacts/sources/magda/voices/magda_001.wav -o artifacts/models/magda/voices
```

A speaker's vectors that were computed elsewhere, such as a production embeddings file, are
imported as one voice with `uv run tinfer-import-voices embeddings.json --speaker NAME -o
artifacts/models/magda/voices/NAME.tinf`. Such a voice holds every reference of the speaker;
for each chunk of text the server renders from the reference whose own text ended the same
way (question or statement) and was closest in length.

`uv run tinfer-native-reference` dumps PyTorch activations for the runtime's GPU tests.

The codec language model (`model: codeclm`) has its own tools: `tinfer-codeclm-export`,
`tinfer-codeclm-import-voice` and `tinfer-codeclm-reference`. Its settings, control tags and
export steps are in `docs/astro/src/content/docs/api/codeclm-params.mdx`.

## Validation

```bash
nix develop --command cargo test --manifest-path tinfer/Cargo.toml
nix develop .#cuda --command cargo test --release --manifest-path tinfer/Cargo.toml --features cuda
uv run pytest tools/model_conversion/tests
```

The GPU tests compare every stage with the PyTorch model and need a GPU, so they run only when
asked for:

```bash
TINFER_NATIVE_WEIGHTS=artifacts/models/magda/native/weights.safetensors \
TINFER_NATIVE_REFERENCE=artifacts/models/reference.safetensors \
  cargo test --release --manifest-path tinfer/Cargo.toml --features cuda native -- --ignored
```

`nix build .#tinfer` builds the server; `nix build .#tinfer-server` builds its OCI image.
Mount your exported model and supply a matching YAML configuration when running the image.

Python HTTP and WebSocket clients are retained in [examples](examples/README.md).
