#!/usr/bin/env python3
"""PP-OCRv5 Japanese/multilingual rec charset (head size 18385).

The official ``ppocrv5_dict.txt`` is 18383 lines and **starts with U+3000**
(ideographic space). Paddle ``use_space_char=True`` appends ASCII space,
then CTC adds a blank token at index 0 → **18385** classifier channels.

Never use ``str.strip()`` when loading a dict line. ``'\\u3000'.strip()``
is empty, the row is dropped, and every CTC index after it is wrong.
"""

from __future__ import annotations

from pathlib import Path

DICT_LINES = 18383
HEAD_SIZE = 18385  # CTC blank + dict + ASCII space
IDEOGRAPHIC_SPACE = "\u3000"
ASCII_SPACE = " "

HERE = Path(__file__).resolve().parent
DEFAULT_DICT = HERE / "lexicon" / "ppocrv5_dict.txt"


class CharsetError(ValueError):
    """Raised when the rec charset would not match the PP-OCRv5 mobile head."""


def parse_dict_line(raw: str) -> str:
    """Keep U+3000. Strip only CR/LF (Paddle ``strip('\\n').strip('\\r\\n')``)."""
    if raw.endswith("\n"):
        raw = raw[:-1]
    if raw.endswith("\r"):
        raw = raw[:-1]
    return raw


def load_dict_lines(path: str | Path | None = None) -> list[str]:
    dict_path = Path(path) if path is not None else DEFAULT_DICT
    if not dict_path.is_file():
        raise CharsetError(f"charset dict not found: {dict_path}")
    lines: list[str] = []
    with dict_path.open("r", encoding="utf-8") as handle:
        for raw in handle:
            lines.append(parse_dict_line(raw))
    if any(line == "" for line in lines):
        raise CharsetError("empty dict line (possible U+3000 stripped)")
    if IDEOGRAPHIC_SPACE not in lines:
        raise CharsetError(
            "U+3000 missing from dict — do not strip ideographic space"
        )
    if lines[0] != IDEOGRAPHIC_SPACE:
        raise CharsetError(
            f"ppocrv5_dict.txt must start with U+3000; got {lines[0]!r}"
        )
    if len(lines) != DICT_LINES:
        raise CharsetError(
            f"dict has {len(lines)} lines, expected {DICT_LINES}"
        )
    if ASCII_SPACE in lines:
        raise CharsetError(
            "ASCII space already in dict; use_space_char would change head size"
        )
    return lines


def character_list(
    path: str | Path | None = None, *, use_space_char: bool = True
) -> list[str]:
    """Printable characters in Paddle order (no CTC blank)."""
    chars = list(load_dict_lines(path))
    if use_space_char and ASCII_SPACE not in chars:
        chars.append(ASCII_SPACE)
    return chars


def ctc_character_list(
    path: str | Path | None = None, *, use_space_char: bool = True
) -> list[str]:
    """Index 0 is CTC blank; remaining entries match PP-OCRv5 mobile rec."""
    chars = ["blank"] + character_list(path, use_space_char=use_space_char)
    if len(chars) != HEAD_SIZE:
        raise CharsetError(
            f"CTC charset size {len(chars)} != {HEAD_SIZE} "
            "(18383 dict + ASCII space + blank). Did someone strip U+3000?"
        )
    return chars


def assert_head_size_18385(path: str | Path | None = None) -> list[str]:
    return ctc_character_list(path, use_space_char=True)


def decode_table(path: str | Path | None = None) -> dict[int, str]:
    table = {}
    for idx, ch in enumerate(ctc_character_list(path)):
        if idx == 0:
            continue
        table[idx] = ch
    return table
