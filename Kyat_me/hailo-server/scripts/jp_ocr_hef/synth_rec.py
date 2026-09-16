#!/usr/bin/env python3
"""Render a single Japanese rec line crop at 48×320.

Thermal-transfer preset: thin gray ink, low contrast, off-white label,
horizontal ribbon banding. Line crops only — not full frames.
"""

from __future__ import annotations

import argparse
import os
import random
from pathlib import Path

from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont

REC_H = 48
REC_W = 320
REC_C = 3

# Prefer gothic (thermal labels) then Mac Hiragino.
FONT_CANDIDATES = (
    "/usr/share/fonts/opentype/ipafont-gothic/ipag.ttf",
    "/usr/share/fonts/opentype/ipafont-gothic/ipagp.ttf",
    "/usr/share/fonts/truetype/fonts-japanese-gothic.ttf",
    "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/System/Library/Fonts/ヒラギノ角ゴシック W3.ttc",
    "/System/Library/Fonts/Hiragino Sans GB.ttc",
    "/Library/Fonts/Arial Unicode.ttf",
)


class SynthError(RuntimeError):
    pass


def find_font(explicit: str | None = None) -> str:
    env = os.environ.get("JP_OCR_FONT", "").strip()
    for path in ((explicit, env) + FONT_CANDIDATES):
        if path and os.path.isfile(path):
            return path
    raise SynthError(
        "No CJK font found. Install fonts-ipafont-gothic or set JP_OCR_FONT. "
        "On Mac, Hiragino is used if present."
    )


def _load_font(font_path: str, size: int) -> ImageFont.FreeTypeFont:
    try:
        return ImageFont.truetype(font_path, size=size, index=0)
    except OSError as exc:
        raise SynthError(f"Cannot load font {font_path}: {exc}") from exc


def _pad_to_rec(img: Image.Image, rng: random.Random) -> Image.Image:
    img = img.convert("RGB")
    h, w = img.height, img.width
    if h == 0 or w == 0:
        raise SynthError("empty crop")
    scale = REC_H / float(h)
    new_w = max(1, int(round(w * scale)))
    if new_w > REC_W:
        img = img.resize((REC_W, REC_H), Image.Resampling.BILINEAR)
        return img
    img = img.resize((new_w, REC_H), Image.Resampling.BILINEAR)
    canvas = Image.new("RGB", (REC_W, REC_H), img.getpixel((0, 0)))
    x = 2 if rng.random() < 0.7 else max(0, (REC_W - new_w) // 8)
    canvas.paste(img, (min(x, REC_W - new_w), 0))
    return canvas


def render_line(
    text: str,
    *,
    style: str = "thermal",
    seed: int | None = None,
    font_path: str | None = None,
    thin_gray: bool = True,
    low_contrast: bool = True,
) -> Image.Image:
    """Return an RGB image of shape 48×320."""
    rng = random.Random(seed)
    font_file = find_font(font_path)
    if style == "chiyoda":
        bg = (rng.randint(245, 255),) * 3
        ink = (rng.randint(10, 40),) * 3
        contrast = 0.95
        thin_gray = False
        low_contrast = False
    else:
        # Thermal-transfer: off-white/gray label, washed gray ribbon.
        bg_v = rng.randint(214, 242)
        bg = (bg_v, bg_v - rng.randint(0, 4), bg_v - rng.randint(0, 6))
        if thin_gray:
            ink_v = rng.randint(88, 142)
        else:
            ink_v = rng.randint(40, 90)
        ink = (ink_v, ink_v, ink_v + rng.randint(0, 6))
        contrast = rng.uniform(0.42, 0.72) if low_contrast else 0.9

    font_size = rng.randint(22, 30) if style == "thermal" else rng.randint(24, 32)
    font = _load_font(font_file, font_size)
    dummy = Image.new("RGB", (8, 8), bg)
    draw = ImageDraw.Draw(dummy)
    bbox = draw.textbbox((0, 0), text, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    pad_x, pad_y = 10, 6
    canvas_w = max(tw + pad_x * 2, 16)
    canvas_h = max(th + pad_y * 2, 16)
    img = Image.new("RGB", (canvas_w, canvas_h), bg)
    draw = ImageDraw.Draw(img)
    x = pad_x - bbox[0]
    y = pad_y - bbox[1] + rng.randint(-1, 1)
    # Thin ribbon: draw once; optional 1px lighter echo (not a bold stroke).
    draw.text((x, y), text, font=font, fill=ink)
    if style == "thermal" and rng.random() < 0.35:
        pale = tuple(min(255, c + 28) for c in ink)
        draw.text((x, y + 1), text, font=font, fill=pale)

    if style == "thermal":
        # Horizontal banding (print head).
        pixels = img.load()
        for row in range(0, img.height, rng.randint(3, 6)):
            shade = rng.randint(-8, 10)
            for col in range(img.width):
                r, g, b = pixels[col, row]
                pixels[col, row] = (
                    max(0, min(255, r + shade)),
                    max(0, min(255, g + shade)),
                    max(0, min(255, b + shade)),
                )
        if rng.random() < 0.5:
            img = img.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.15, 0.45)))
        img = ImageEnhance.Contrast(img).enhance(contrast)
        img = ImageEnhance.Color(img).enhance(rng.uniform(0.05, 0.25))

    return _pad_to_rec(img, rng)


def save_line(text: str, out_path: str | Path, **kwargs) -> Path:
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    img = render_line(text, **kwargs)
    if img.size != (REC_W, REC_H):
        raise SynthError(f"rendered {img.size}, expected {(REC_W, REC_H)}")
    img.save(path)
    return path


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--text", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--style", choices=("thermal", "chiyoda"), default="thermal")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--font", default=None)
    p.add_argument("--thin-gray", action="store_true", default=True)
    p.add_argument("--no-thin-gray", action="store_false", dest="thin_gray")
    p.add_argument("--low-contrast", action="store_true", default=True)
    p.add_argument("--no-low-contrast", action="store_false", dest="low_contrast")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    save_line(
        args.text,
        args.out,
        style=args.style,
        seed=args.seed,
        font_path=args.font,
        thin_gray=args.thin_gray,
        low_contrast=args.low_contrast,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
