"""Imports precomputed StyleTTS2 voice vectors, such as a production embeddings file, as TINF voices."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from styletts2_conversion.artifacts import write_tinf
from styletts2_conversion.convert_voices import validate_voice_vector


def import_voice(embeddings: Path, speaker: str, entry: str, output: Path) -> None:
    """Writes the vector of one speaker's entry named by its source file. Several entries may
    share a file; the first is the one production's voice picking resolves the name to."""
    entries = json.loads(embeddings.read_text(encoding="utf-8"))[speaker]
    matches = [item for item in entries if item["file"] == entry]
    if not matches:
        raise ValueError(f"no {speaker} entry for {entry}")
    write_tinf(output, {"ref_s": validate_voice_vector(torch.tensor(matches[0]["tensor"], dtype=torch.float32))})


def main() -> None:
    parser = argparse.ArgumentParser(description="Import a precomputed StyleTTS2 voice vector")
    parser.add_argument("embeddings", type=Path, help='JSON: speaker -> [{"file", "tensor": [[256 floats]]}, ...]')
    parser.add_argument("--speaker", required=True)
    parser.add_argument("--entry", required=True, help="the entry's file field")
    parser.add_argument("-o", "--output", type=Path, required=True, help="the .tinf to write")
    arguments = parser.parse_args()
    import_voice(arguments.embeddings, arguments.speaker, arguments.entry, arguments.output)


if __name__ == "__main__":
    main()
