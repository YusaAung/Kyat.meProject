"""HEF alias table for the Hailo inference server.

``ocr_rec`` is the production PaddleOCR v5 mobile recognition model from
Hailo Model Zoo. Japanese recognition is a *separate canary alias*
(``ocr_rec_jp``) that points at a different HEF stem. Do not retarget
``ocr_rec`` at the JP binary.

If this tree is merged into an existing hailo-server that already defines
``MODEL_ALIASES``, use :func:`merge_canary_ocr_rec_jp` so production
``ocr_rec`` is preserved and only ``ocr_rec_jp`` is added.
"""

from __future__ import annotations

from typing import Mapping, MutableMapping

# NFS models directory (pironman): /mnt/raid1/shared/hailo_data/models/<stem>.hef
PRODUCTION_OCR_REC_ALIAS = "ocr_rec"
PRODUCTION_OCR_REC_STEM = "paddle_ocr_v5_mobile_recognition"
CANARY_OCR_REC_JP_ALIAS = "ocr_rec_jp"
CANARY_OCR_REC_JP_STEM = "paddle_ocr_v5_mobile_recognition_jp"

# Alias -> HEF stem (no .hef). Keep Zoo recognition on ocr_rec.
MODEL_ALIASES: dict[str, str] = {
    PRODUCTION_OCR_REC_ALIAS: PRODUCTION_OCR_REC_STEM,
    CANARY_OCR_REC_JP_ALIAS: CANARY_OCR_REC_JP_STEM,
}


def hef_stem_for_alias(alias: str, aliases: Mapping[str, str] | None = None) -> str:
    """Resolve a model alias or passthrough stem to a HEF filename stem."""
    table = MODEL_ALIASES if aliases is None else aliases
    key = alias.strip()
    if key.endswith(".hef"):
        key = key[: -len(".hef")]
    return table.get(key, key)


def merge_canary_ocr_rec_jp(
    existing: Mapping[str, str] | MutableMapping[str, str],
) -> dict[str, str]:
    """Add ``ocr_rec_jp`` without changing production ``ocr_rec``.

    If ``ocr_rec`` is missing, it is filled with the Zoo stem. An existing
    ``ocr_rec`` mapping is copied unchanged, even if it differs from the
    Zoo default (do not "fix" production in a canary merge).
    """
    merged = dict(existing)
    merged.setdefault(PRODUCTION_OCR_REC_ALIAS, PRODUCTION_OCR_REC_STEM)
    merged[CANARY_OCR_REC_JP_ALIAS] = CANARY_OCR_REC_JP_STEM
    return merged
