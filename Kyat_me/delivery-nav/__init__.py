"""delivery-nav Hailo OCR model selector (opt-in canary)."""

from hailo_ocr import (
    DEFAULT_REC_MODEL,
    ENV_REC_MODEL,
    normalize_rec_model,
    rec_hef_stem,
    rec_model_from_env,
)

__all__ = [
    "DEFAULT_REC_MODEL",
    "ENV_REC_MODEL",
    "normalize_rec_model",
    "rec_hef_stem",
    "rec_model_from_env",
]
