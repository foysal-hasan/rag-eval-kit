"""Reads JSONL input: one object with a unique id on each line."""

from __future__ import annotations

from typing import Any

from foundation.domain.errors import InvalidInput
from foundation.domain.files import json_object, text_lines

MAX_ID = 200
MAX_TEXT = 20_000


def read_rows(text: str, what: str, limit: int) -> dict[str, dict[str, Any]]:
    """Rows by id, in the order of the file."""
    rows: dict[str, dict[str, Any]] = {}
    for n, line in text_lines(text):
        try:
            row = json_object(line)
        except ValueError as e:
            raise InvalidInput(f"{what}, line {n}: {e}.") from e
        key = row.get("id")
        if not isinstance(key, str | int) or isinstance(key, bool) or not 0 < len(str(key)) <= MAX_ID:
            raise InvalidInput(f"{what}, line {n}: every row needs an id of up to {MAX_ID} characters.")
        if str(key) in rows:
            raise InvalidInput(f"{what}, line {n}: the id “{key}” is used twice.")
        if len(rows) == limit:
            raise InvalidInput(f"{what}: there are more than {limit} rows. Use a sample.")
        rows[str(key)] = row
    if not rows:
        raise InvalidInput(f"{what}: the file is empty.")
    return rows


def is_text(value: object) -> bool:
    return isinstance(value, str) and len(value) <= MAX_TEXT
