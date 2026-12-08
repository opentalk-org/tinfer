"""Reading the symbol table an export records."""

from __future__ import annotations

import json
from pathlib import Path


def load_symbols(path: Path, expected_count: int) -> tuple[str, ...]:
    values = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(values, list) or any(not isinstance(value, str) or len(value) != 1 for value in values):
        raise ValueError("symbols file must contain one-character strings")
    symbols = tuple(values)
    if len(symbols) != expected_count:
        raise ValueError(f"symbol count {len(symbols)} does not match model token count {expected_count}")
    if symbols[0] != "$":
        raise ValueError("symbols must start with $")
    return symbols

