import json
import struct
from pathlib import Path

import pytest

from styletts2_conversion.import_voices import import_voice


def test_import_voice_writes_the_first_entry_of_the_named_file(tmp_path: Path) -> None:
    embeddings = tmp_path / "embeddings.json"
    entries = [
        {"file": "a.wav", "tensor": [[0.5] * 256]},
        {"file": "b.wav", "tensor": [[1.5] * 256]},
        {"file": "b.wav", "tensor": [[2.5] * 256]},
    ]
    embeddings.write_text(json.dumps({"speaker": entries}), encoding="utf-8")

    import_voice(embeddings, "speaker", "b.wav", tmp_path / "voice.tinf")

    written = (tmp_path / "voice.tinf").read_bytes()
    assert list(struct.unpack("<256f", written[-1024:])) == [1.5] * 256
    with pytest.raises(ValueError, match="no speaker entry"):
        import_voice(embeddings, "speaker", "c.wav", tmp_path / "other.tinf")
