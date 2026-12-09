"""Makes a TINF voice from a recording and its transcript. The server runs it once per
uploaded voice, so the codec's encoder is in memory only while a voice is made."""

from __future__ import annotations

import argparse
from pathlib import Path

import librosa
import numpy as np
import torch
from safetensors import safe_open
from tokenizers import Tokenizer

from codeclm_conversion.encoder import encode
from codeclm_conversion.import_voice import import_voice
from codeclm_conversion.layout import BEGIN_CODE, CODEBOOKS, CODEC, END_CODE, SAMPLE_RATE


def delayed(codes: np.ndarray) -> np.ndarray:
    """`[frames, 8]` to the rows the model reads: codebook `c` starts `c` rows late, with
    begin codes before it and end codes after."""
    frames = codes.shape[0]
    rows = np.full((frames + CODEBOOKS - 1, CODEBOOKS), END_CODE, dtype=np.int32)
    for codebook in range(CODEBOOKS):
        rows[:codebook, codebook] = BEGIN_CODE
        rows[codebook : codebook + frames, codebook] = codes[:, codebook]
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Make a voice from a recording and its transcript")
    parser.add_argument("checkpoint", type=Path, help="the source checkpoint (.safetensors), which holds the codec's encoder")
    parser.add_argument("tokenizer", type=Path, help="the model's tokenizer.json")
    parser.add_argument("--audio", type=Path, required=True)
    parser.add_argument("--text", required=True, help="what the recording says")
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    with safe_open(str(arguments.checkpoint), framework="pt") as source:
        codec = {name.removeprefix(CODEC): source.get_tensor(name).float() for name in source.keys() if name.startswith(CODEC)}
    samples, _ = librosa.load(arguments.audio, sr=SAMPLE_RATE, mono=True)
    codes = encode(codec, torch.from_numpy(samples)).numpy()
    import_voice(Tokenizer.from_file(str(arguments.tokenizer)), delayed(codes), arguments.text, arguments.output)


if __name__ == "__main__":
    main()
