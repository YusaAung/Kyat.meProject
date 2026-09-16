#!/usr/bin/env python3
"""PII / waybill filters for thermal line synth.

Public toponyms and common nouns only. No real waybills, personal names,
street-level addresses, phones, or tracking numbers.
"""

from __future__ import annotations

import re

# Labels matching these are dropped (and lexicon files must not contain them).
FORBIDDEN_PATTERNS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(p)
    for p in (
        r"@",
        r"〒",
        r"\b\d{2,4}-\d{2,4}-\d{4}\b",
        r"\d{8,}",
        r"氏名",
        r"住所",
        r"電話",
        r"お届け",
        r"依頼主",
        r"伝票番号",
        r"問合",
        r"様(?:　|$)",
        r"殿(?:　|$)",
        r"\d+丁目",
        r"\d+番地",
        r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+",
    )
)


def pii_reason(text: str) -> str | None:
    for pat in FORBIDDEN_PATTERNS:
        if pat.search(text):
            return pat.pattern
    return None


def is_pii_free(text: str) -> bool:
    return pii_reason(text) is None
