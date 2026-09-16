#!/usr/bin/env python3
"""Line-level rec metrics: exact match and 1-NED (higher is better).

Matches PaddleOCR ``RecMetric`` naming: NED here is
``1 - levenshtein(pred, gt) / max(len(pred), len(gt))``.
Gate language ``NED≥Zoo`` uses this higher-is-better score.

Never score full-frame ``/ocr``. These metrics are for 48×320 line crops.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass


def levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        cur = [i]
        for j, cb in enumerate(b, start=1):
            ins = cur[j - 1] + 1
            delete = prev[j] + 1
            sub = prev[j - 1] + (ca != cb)
            cur.append(min(ins, delete, sub))
        prev = cur
    return prev[-1]


def ned_score(pred: str, gt: str) -> float:
    """Normalized edit *accuracy* in [0, 1]. 1.0 is exact."""
    if pred == gt:
        return 1.0
    denom = max(len(pred), len(gt))
    if denom == 0:
        return 1.0
    return 1.0 - (levenshtein(pred, gt) / denom)


@dataclass(frozen=True)
class RecScores:
    n: int
    exact: float
    ned: float
    exact_count: int

    def as_dict(self) -> dict[str, float | int]:
        return asdict(self)


def score_pairs(pairs: list[tuple[str, str]]) -> RecScores:
    if not pairs:
        return RecScores(n=0, exact=0.0, ned=0.0, exact_count=0)
    exact_count = 0
    ned_sum = 0.0
    for pred, gt in pairs:
        if pred == gt:
            exact_count += 1
        ned_sum += ned_score(pred, gt)
    n = len(pairs)
    return RecScores(
        n=n,
        exact=exact_count / n,
        ned=ned_sum / n,
        exact_count=exact_count,
    )


def beats_baseline(candidate: RecScores, baseline: RecScores) -> dict[str, bool]:
    """Thermal v3 vs Zoo: exact≥Zoo and NED≥Zoo (higher-is-better NED)."""
    return {
        "exact_ge_zoo": candidate.exact >= baseline.exact,
        "ned_ge_zoo": candidate.ned >= baseline.ned,
    }
