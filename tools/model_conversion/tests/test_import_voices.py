import json
import struct
from pathlib import Path

import pytest

from styletts2_conversion.import_voices import import_voice, match_key


def entry(text: str, words: int, chars: int, value: float) -> dict:
    return {"file": "a.wav", "text": text, "len": {"words": words, "chars": chars}, "tensor": [[value] * 256]}


def test_match_key_keeps_letters_and_sentence_punctuation() -> None:
    assert match_key("  Zażółć, GĘŚLĄ jaźń 123?  ") == "zazolc, gesla jazn ?"


def test_import_voice_writes_every_reference_with_its_shape(tmp_path: Path) -> None:
    embeddings = tmp_path / "embeddings.json"
    entries = [entry("Dzień dobry.", 2, 11, 0.5), entry("Czy to Pan?", 3, 9, 1.5)]
    embeddings.write_text(json.dumps({"speaker": entries}), encoding="utf-8")

    import_voice(embeddings, "speaker", tmp_path / "voice.tinf")

    written = (tmp_path / "voice.tinf").read_bytes()
    assert struct.unpack("<i", written[4:8]) == (4,)
    assert list(struct.unpack("<2i", written[-8:])) == [ord("."), ord("?")]
    styles = written.index(b"ref_s") + 5 + 8 + 16
    assert list(struct.unpack("<512f", written[styles : styles + 2048])) == [0.5] * 256 + [1.5] * 256


def test_import_voice_rejects_a_reference_without_text(tmp_path: Path) -> None:
    embeddings = tmp_path / "embeddings.json"
    embeddings.write_text(json.dumps({"speaker": [entry("123", 1, 0, 0.5)]}), encoding="utf-8")

    with pytest.raises(ValueError, match="no text to match by"):
        import_voice(embeddings, "speaker", tmp_path / "voice.tinf")
