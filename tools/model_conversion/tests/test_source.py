from pathlib import Path

import pytest

from styletts2_conversion.source import load_symbols


def test_load_symbols_validates_runtime_vocabulary(tmp_path: Path) -> None:
    symbols = tmp_path / "symbols.json"
    symbols.write_text('["$", "a", "ą"]', encoding="utf-8")
    assert load_symbols(symbols, 3) == ("$", "a", "ą")

    with pytest.raises(ValueError, match="symbol count"):
        load_symbols(symbols, 4)

    symbols.write_text('["$", "a", "a"]', encoding="utf-8")
    assert load_symbols(symbols, 3) == ("$", "a", "a")

