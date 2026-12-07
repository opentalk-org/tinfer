# Rust runtime

- `src/engine/`: stream coordination, scheduling, batching, and result delivery.
- `src/models/`: model implementations and native execution backends.
- `src/server/`: SSML gRPC, HTTP/WebSocket interfaces, and the admin endpoints.
- `proto/`: the speech.v1 SSML gRPC contract.
- `tests/`: integration and backend tests.
- `pysbd/`: sentence segmentation crate.
- `espeak_align/`: phonemization and alignment crate.
- `config.yaml`: CPU configuration using `artifacts/models/magda_rust`.

Run from the repository root:

```bash
nix develop --command cargo run --manifest-path tinfer/Cargo.toml --features onnx -- tinfer/config.yaml
nix develop --command cargo test --manifest-path tinfer/Cargo.toml --features onnx
```

Model export tools live in `tools/model_conversion/`; Python clients live in
`examples/python/`.
