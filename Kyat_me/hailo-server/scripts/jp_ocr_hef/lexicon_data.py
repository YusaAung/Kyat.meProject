#!/usr/bin/env python3
"""Load thermal/Chiyoda lexicons and compose PII-free line labels."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from pii import is_pii_free, pii_reason

HERE = Path(__file__).resolve().parent
LEXICON_DIR = HERE / "lexicon"
MAX_TEXT_LENGTH = 25  # PP-OCRv5 rec max_text_length
IDEOGRAPHIC_SPACE = "\u3000"

FULLWIDTH_DIGIT = str.maketrans("0123456789", "０１２３４５６７８９")


def read_list(name: str) -> list[str]:
    path = LEXICON_DIR / name
    items: list[str] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        reason = pii_reason(line)
        if reason is not None:
            raise ValueError(f"PII-like lexicon row in {name}: {line!r} ({reason})")
        items.append(line)
    if not items:
        raise ValueError(f"empty lexicon {name}")
    return items


def fullwidth_room(n: int) -> str:
    return f"{n:03d}".translate(FULLWIDTH_DIGIT)


def _ok(text: str) -> bool:
    return 1 <= len(text) <= MAX_TEXT_LENGTH and is_pii_free(text)


def compose_thermal_label(
    *,
    toponyms: list[str],
    nouns: list[str],
    katakana: list[str],
    nakaguro: list[str],
    rng: Any,
    use_nakaguro: bool = True,
    use_rooms: bool = True,
    use_toponyms: bool = True,
    use_nouns: bool = True,
    use_katakana: bool = True,
) -> str:
    """One thermal-transfer LINE string, length ≤ 25, PII-free."""
    room = fullwidth_room(rng.randint(101, 909))
    weighted: list[str] = []

    def add(text: str, copies: int = 1) -> None:
        if _ok(text):
            weighted.extend([text] * copies)

    if use_nakaguro:
        name = rng.choice(nakaguro)
        add(name, 2)
        if use_rooms:
            add(f"{name}{IDEOGRAPHIC_SPACE}{room}", 3)
            add(f"{name}{IDEOGRAPHIC_SPACE}{room}号室", 2)
    if use_katakana:
        kn = rng.choice(katakana)
        add(kn)
        if use_rooms:
            add(f"{kn}{room}号室", 2)
            add(f"{kn}{IDEOGRAPHIC_SPACE}{room}", 2)
    if use_toponyms:
        tp = rng.choice(toponyms)
        add(tp)
        if use_nouns:
            add(f"{tp}{IDEOGRAPHIC_SPACE}{rng.choice(nouns)}")
    if use_nouns:
        nn = rng.choice(nouns)
        add(nn)
        if use_rooms:
            add(f"{nn}{IDEOGRAPHIC_SPACE}{room}")
            add(f"{room}号室")
    if not weighted:
        add(f"ラ・セゾン{IDEOGRAPHIC_SPACE}{room}")
        add("倉庫")
    return rng.choice(weighted)


def compose_chiyoda_label(chiyoda: list[str], rng: Any) -> str:
    text = rng.choice(chiyoda)
    if not _ok(text):
        return "千代田"
    return text


def load_thermal_packs() -> dict[str, list[str]]:
    return {
        "toponyms": read_list("public_toponyms.txt"),
        "nouns": read_list("common_nouns.txt"),
        "katakana": read_list("katakana_nouns.txt"),
        "nakaguro": read_list("nakaguro_style.txt"),
        "chiyoda": read_list("chiyoda_smoke.txt"),
    }
