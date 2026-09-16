#!/usr/bin/env python3
"""CTC greedy decode + PP-OCRv5 rec preprocess for 48×320 line crops."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from PIL import Image

from charset import HEAD_SIZE, decode_table

REC_C, REC_H, REC_W = 3, 48, 320


def resize_norm_img_chw(img: Image.Image) -> np.ndarray:
    """Paddle RecResizeImg: CHW float32, (x/255-0.5)/0.5, right-padded to 320."""
    rgb = img.convert("RGB")
    arr = np.asarray(rgb)
    h, w = arr.shape[:2]
    ratio = w / float(h)
    if math.ceil(REC_H * ratio) > REC_W:
        resized_w = REC_W
    else:
        resized_w = max(1, int(math.ceil(REC_H * ratio)))
    resized = np.asarray(
        Image.fromarray(arr).resize((resized_w, REC_H), Image.Resampling.BILINEAR)
    ).astype(np.float32)
    chw = resized.transpose(2, 0, 1) / 255.0
    chw = (chw - 0.5) / 0.5
    padded = np.zeros((REC_C, REC_H, REC_W), dtype=np.float32)
    padded[:, :, :resized_w] = chw
    return padded


def _time_major(logits: np.ndarray) -> np.ndarray:
    arr = np.asarray(logits)
    if arr.ndim == 3:
        arr = arr[0]
    if arr.ndim != 2:
        raise ValueError(f"logits must be 2-D or 3-D, got {arr.shape}")
    if arr.shape[-1] == HEAD_SIZE:
        return arr
    if arr.shape[0] == HEAD_SIZE:
        return arr.T
    # Tiny test tensors: treat the longer axis as time if neither is 18385.
    if arr.shape[1] >= arr.shape[0]:
        return arr
    return arr.T


def ctc_greedy_decode(logits: np.ndarray, table: dict[int, str]) -> str:
    """Index 0 is blank. Collapse repeats."""
    arr = _time_major(logits)
    ids = arr.argmax(axis=-1).tolist()
    out: list[str] = []
    prev = None
    for idx in ids:
        if idx == 0 or idx == prev:
            prev = idx
            continue
        ch = table.get(int(idx))
        if ch:
            out.append(ch)
        prev = idx
    return "".join(out)


def decode_logits(logits: np.ndarray, charset_path: str | Path | None = None) -> str:
    return ctc_greedy_decode(logits, decode_table(charset_path))


def load_line_chw(path: str | Path) -> np.ndarray:
    return resize_norm_img_chw(Image.open(path))
