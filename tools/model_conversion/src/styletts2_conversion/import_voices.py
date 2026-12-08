"""Imports a speaker's precomputed StyleTTS2 voice vectors, such as a production embeddings file, as one TINF voice."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import torch

from styletts2_conversion.artifacts import write_tinf
from styletts2_conversion.convert_voices import validate_voice_vector

DIACRITICS = str.maketrans("ąęśćółńżź", "aescolnzz")


def match_key(text: str) -> str:
    """The text as voice picking compares it: lower case, letters, spaces and .,!? only, no diacritics."""
    return re.sub(r"[^a-z ąęśćółńżź.,!?]", "", text.lower()).strip().translate(DIACRITICS)


def import_voice(embeddings: Path, speaker: str, output: Path) -> None:
    """Writes every reference of one speaker as a single voice. The server picks a reference
    for each text by how the reference's own text ended and how long it was, so those are
    stored next to the vectors."""
    entries = json.loads(embeddings.read_text(encoding="utf-8"))[speaker]
    if not entries:
        raise ValueError(f"no entries for {speaker}")
    keys = [match_key(entry["text"]) for entry in entries]
    if not all(keys):
        raise ValueError(f"an entry of {speaker} has no text to match by")
    write_tinf(
        output,
        {
            "ref_s": np.stack([validate_voice_vector(torch.tensor(entry["tensor"], dtype=torch.float32)) for entry in entries]),
            "words": np.array([entry["len"]["words"] for entry in entries], dtype=np.int32),
            "chars": np.array([entry["len"]["chars"] for entry in entries], dtype=np.int32),
            "endings": np.array([ord(key[-1]) for key in keys], dtype=np.int32),
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Import a speaker's precomputed StyleTTS2 voice vectors as one voice")
    parser.add_argument("embeddings", type=Path, help='JSON: speaker -> [{"text", "len": {"words", "chars"}, "tensor": [[256 floats]]}, ...]')
    parser.add_argument("--speaker", required=True)
    parser.add_argument("-o", "--output", type=Path, required=True, help="the .tinf to write")
    arguments = parser.parse_args()
    import_voice(arguments.embeddings, arguments.speaker, arguments.output)


if __name__ == "__main__":
    main()
