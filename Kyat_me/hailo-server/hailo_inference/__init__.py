"""Hailo inference helpers used by the delivery-nav stack.

Import ``MODEL_ALIASES`` from here (or ``hailo_inference.aliases``).
Production ``ocr_rec`` stays on the Hailo Model Zoo recognition HEF.
"""

from .aliases import (
    CANARY_OCR_REC_JP_ALIAS,
    CANARY_OCR_REC_JP_STEM,
    MODEL_ALIASES,
    PRODUCTION_OCR_REC_ALIAS,
    PRODUCTION_OCR_REC_STEM,
    hef_stem_for_alias,
    merge_canary_ocr_rec_jp,
)

__all__ = [
    "CANARY_OCR_REC_JP_ALIAS",
    "CANARY_OCR_REC_JP_STEM",
    "MODEL_ALIASES",
    "PRODUCTION_OCR_REC_ALIAS",
    "PRODUCTION_OCR_REC_STEM",
    "hef_stem_for_alias",
    "merge_canary_ocr_rec_jp",
]
