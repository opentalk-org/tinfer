# Rust runtime

- `src/engine/`: stream coordination, scheduling, batching, and result delivery.
- `src/models/`: model implementations; StyleTTS2 runs on the CUDA runtime in `src/gpu/`.
- `kernels/cuda/`: the runtime's CUDA kernels, compiled by `build.rs` with `--features cuda`.
- `src/server/`: SSML gRPC, HTTP/WebSocket interfaces, and the admin endpoints.
- `proto/`: the speech.v1 SSML gRPC contract.
- `tests/`: integration tests.
- `pysbd/`: sentence segmentation crate.
- `espeak_align/`: phonemization and alignment crate.
- `config.yaml`: configuration serving `artifacts/models/magda` on the first GPU.

Run from the repository root:

```bash
nix develop .#cuda --command cargo run --release --manifest-path tinfer/Cargo.toml --features cuda -- tinfer/config.yaml
nix develop .#cuda --command cargo test --manifest-path tinfer/Cargo.toml --features cuda
```

Model export tools live in `tools/model_conversion/`; Python clients live in
`examples/python/`.
