from pathlib import Path

import numpy as np
import pytest
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace

from codeclm_conversion.import_voice import import_voice, prompt_tokens


def tokenizer() -> Tokenizer:
    words = {"<|tts|>": 0, "<|ref_text|>": 1, "<|ref_audio|>": 2, "dzień": 3, "dobry": 4}
    built = Tokenizer(WordLevel(words, unk_token="dobry"))
    built.pre_tokenizer = Whitespace()
    built.add_special_tokens(["<|tts|>", "<|ref_text|>", "<|ref_audio|>"])
    return built


def test_the_prompt_frames_the_transcript() -> None:
    assert prompt_tokens(tokenizer(), "dzień dobry") == [0, 1, 3, 4, 2]


def test_a_voice_holds_its_prompt_and_codes(tmp_path: Path) -> None:
    codes = np.full((5, 8), 1024, dtype=np.int64)
    import_voice(tokenizer(), codes, "dzień dobry", tmp_path / "voice.tinf")

    written = (tmp_path / "voice.tinf").read_bytes()
    assert written[:4] == b"TINF"
    assert np.array([0, 1, 3, 4, 2], dtype="<i4").tobytes() in written
    assert codes.astype("<i4").tobytes() in written


@pytest.mark.parametrize("codes", [np.zeros((5, 7), dtype=np.int64), np.full((5, 8), 1026, dtype=np.int64), np.zeros(8, dtype=np.int64)])
def test_codes_of_another_shape_or_range_are_rejected(tmp_path: Path, codes: np.ndarray) -> None:
    with pytest.raises(ValueError):
        import_voice(tokenizer(), codes, "dzień dobry", tmp_path / "voice.tinf")


def test_a_voice_needs_its_transcript(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        import_voice(tokenizer(), np.zeros((5, 8), dtype=np.int64), " ", tmp_path / "voice.tinf")
