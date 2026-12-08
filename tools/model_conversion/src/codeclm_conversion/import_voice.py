"""Imports a reference recording's codec codes and transcript as a TINF voice."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from codeclm_conversion.layout import CODEBOOK_SIZE, CODEBOOKS
from styletts2_conversion.artifacts import write_tinf


def prompt_tokens(tokenizer: Tokenizer, text: str) -> list[int]:
    """The prompt up to the reference codes: what the reference says, framed for the model."""
    token = tokenizer.token_to_id
    return [token("<|tts|>"), token("<|ref_text|>"), *tokenizer.encode(text, add_special_tokens=False).ids, token("<|ref_audio|>")]


def import_voice(tokenizer: Tokenizer, codes: np.ndarray, text: str, output: Path) -> None:
    """`codes` are the reference's rows under the delay pattern, `[rows, 8]`, begin and end
    codes included, as the model reads them back."""
    if codes.ndim != 2 or codes.shape[1] != CODEBOOKS or codes.min() < 0 or codes.max() >= CODEBOOK_SIZE:
        raise ValueError(f"voice codes must be [rows, {CODEBOOKS}] of codes below {CODEBOOK_SIZE}")
    if not text.strip():
        raise ValueError("a voice needs the transcript of its reference")
    write_tinf(output, {"tokens": np.array(prompt_tokens(tokenizer, text), dtype=np.int32), "codes": codes.astype(np.int32)})


def main() -> None:
    parser = argparse.ArgumentParser(description="Import a reference's codec codes and transcript as a voice")
    parser.add_argument("codes", type=Path, help="the reference's delayed codes, [rows, 8] (.npy)")
    parser.add_argument("--text", required=True, help="what the reference says")
    parser.add_argument("--tokenizer", type=Path, required=True, help="the export's tokenizer.json")
    parser.add_argument("-o", "--output", type=Path, required=True, help="the .tinf to write")
    arguments = parser.parse_args()
    import_voice(Tokenizer.from_file(str(arguments.tokenizer)), np.load(arguments.codes), arguments.text, arguments.output)


if __name__ == "__main__":
    main()
