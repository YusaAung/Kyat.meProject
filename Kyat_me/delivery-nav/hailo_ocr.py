"""Opt-in Hailo OCR recognition model for delivery-nav.

Default is Zoo ``ocr_rec``. Japanese canary is ``ocr_rec_jp`` only when
explicitly selected. Never treat the canary as the default.
"""

from __future__ import annotations

import os
from typing import Mapping

# Local hailo-server overlay (same monorepo / Kyat_me tree).
import sys
from pathlib import Path

_HAILO_SERVER = Path(__file__).resolve().parents[1] / "hailo-server"
if str(_HAILO_SERVER) not in sys.path:
    sys.path.insert(0, str(_HAILO_SERVER))

from hailo_inference.aliases import (  # noqa: E402
    CANARY_OCR_REC_JP_ALIAS,
    MODEL_ALIASES,
    PRODUCTION_OCR_REC_ALIAS,
    hef_stem_for_alias,
)

DEFAULT_REC_MODEL = PRODUCTION_OCR_REC_ALIAS
ALLOWED_REC_MODELS = frozenset({PRODUCTION_OCR_REC_ALIAS, CANARY_OCR_REC_JP_ALIAS})
ENV_REC_MODEL = "HAILO_OCR_REC_MODEL"


def normalize_rec_model(value: str | None) -> str:
    """Map user/config input to an inference alias.

    Accepts alias names or HEF stems. Unknown / empty → production Zoo rec.
    """
    if value is None:
        return DEFAULT_REC_MODEL
    raw = value.strip()
    if not raw:
        return DEFAULT_REC_MODEL
    if raw.endswith(".hef"):
        raw = raw[: -len(".hef")]
    if raw in ALLOWED_REC_MODELS:
        return raw
    # Stem form: paddle_ocr_v5_mobile_recognition_jp → ocr_rec_jp
    for alias, stem in MODEL_ALIASES.items():
        if raw == stem and alias in ALLOWED_REC_MODELS:
            return alias
    return DEFAULT_REC_MODEL


def rec_model_from_env(environ: Mapping[str, str] | None = None) -> str:
    env = os.environ if environ is None else environ
    return normalize_rec_model(env.get(ENV_REC_MODEL))


def rec_hef_stem(rec_model: str | None = None) -> str:
    alias = normalize_rec_model(rec_model)
    return hef_stem_for_alias(alias)
