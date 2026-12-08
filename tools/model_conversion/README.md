# StyleTTS2 conversion

This package exports model bundles and voice vectors for the Rust server.
Run `uv sync` from the repository root, then use `uv run tinfer-export-native`,
`uv run tinfer-convert-voices` or `uv run tinfer-import-voices`. Each provides `--help`.
A checkpoint is read with its own training config: the config's `sigma_data` is the one the
checkpoint was trained with, and every weight must load into the model it describes.

- `src/styletts2_conversion/`: command entry points, the native weight export and the
  PyTorch reference dump for the runtime's tests.
- `src/styletts2_conversion/modules/`: model definitions required to load checkpoints.
- `src/styletts2_conversion/voice/`: reference voice encoding.
- `symbols/`: explicit language vocabularies for model export.
- `plbert/`: the official PLBERT architecture config; training configs name it by a path
  relative to the training repository.
- `tests/`: converter and export contract tests.

See the repository README for a complete export command.
