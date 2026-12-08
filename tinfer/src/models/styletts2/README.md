# StyleTTS2 export contract

One model export has this layout:

```text
model.toml
voices/<voice>.tinf
native/weights.safetensors
```

`model.toml` defines `architecture_id`, `sample_rate = 24000`, `default_language`,
`supported_languages`, and an ordered one-character `symbols` array with `$` at index zero.
`uv run tinfer-export-native` writes it with the weights; `uv run tinfer-convert-voices`
exports voice embeddings from WAV files and `uv run tinfer-import-voices` imports a speaker's
precomputed ones as one voice. Voice files are loaded on first use.

A voice holds one or more reference styles (`ref_s`, 256 floats each). With several, it also
holds each reference's `words`, `chars` and `endings` (the length and last character of the
text the reference was spoken from), and every unit is rendered from the reference that ends
like the unit's text and is closest to it in length.

The weights are the checkpoint's inference components with weight norm folded in: matrices
as fp16 GEMM operands, per-channel vectors as fp32, convolutions per tap (`[K, Cout, Cin]`),
LSTM recurrent weights transposed (`[H, 4H]`). The runtime in `native/` loads them once and
runs on one CUDA device.

A start runs the token half on each idle stream's next unit: durations, text features and
style. Later steps render fixed 176-frame decoder windows: up to 32 frames of context before
the 128 core frames and the rest after, kept inside the unit wherever it is long enough. The
model renders an utterance's edges from where its features end, so frames beyond them would
sound as noise. Each frame is 25 ms; only the core audio is emitted. Windows hand the source's
pitch phase over at the core's edges, since each predicts its own pitch over the overlap. A
stream carries the source phases and its noise position from one unit to the next. Batches
hold up to 16 streams.

Both halves run as CUDA graphs. The token half is captured per batch size, token count
rounded up to 32, and noise schedule, on first use. Its per-token features go straight into a
device feature store, never to the host. A decoder window uploads only one store row index per
frame and gathers the features on the GPU. A stream holds the rows of its current unit only.

A voice file is little-endian: `TINF`, an i32 tensor count of one, the i32 UTF-8 name length
and name, i32 dtype (`0=f16`, `1=f32`), i32 rank, i64 dimensions, and 256 packed values.
