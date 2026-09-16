#!/usr/bin/env python3
"""Diverse rec-line synth with a thermal-transfer LINE preset.

Presets:
  thermal  thin gray, low contrast, ラ・セゾン-style nakaguro, 3-digit rooms,
           general katakana nouns, public toponyms + common nouns (PII-free)
  chiyoda  public Chiyoda toponyms only (v2 smoke; not thermal)

Always writes 48×320 RGB crops and gt.tsv. Never uses real waybills.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from lexicon_data import compose_chiyoda_label, compose_thermal_label, load_thermal_packs
from pii import is_pii_free
from synth_rec import REC_H, REC_W, save_line


def write_tsv(path: Path, rows: list[tuple[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for rel, text in rows:
            if "\t" in text or "\n" in text:
                raise ValueError(f"illegal control in label: {text!r}")
            handle.write(f"{rel}\t{text}\n")


def generate(
    *,
    out_dir: Path,
    n: int,
    preset: str,
    seed: int,
    thin_gray: bool,
    low_contrast: bool,
    nakaguro: bool,
    rooms_3digit: bool,
    katakana_nouns: bool,
    toponyms: bool,
    common_nouns: bool,
    holdout_n: int,
) -> dict:
    rng = random.Random(seed)
    packs = load_thermal_packs()
    img_dir = out_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    rows: list[tuple[str, str]] = []
    seen: set[str] = set()
    attempts = 0
    style = "thermal" if preset == "thermal" else "chiyoda"
    while len(rows) < n:
        attempts += 1
        if attempts > n * 40:
            raise RuntimeError(f"could not compose {n} unique PII-free labels")
        if preset == "chiyoda":
            text = compose_chiyoda_label(packs["chiyoda"], rng)
        else:
            text = compose_thermal_label(
                toponyms=packs["toponyms"],
                nouns=packs["nouns"],
                katakana=packs["katakana"],
                nakaguro=packs["nakaguro"],
                rng=rng,
                use_nakaguro=nakaguro,
                use_rooms=rooms_3digit,
                use_toponyms=toponyms,
                use_nouns=common_nouns,
                use_katakana=katakana_nouns,
            )
        if not is_pii_free(text):
            continue
        key = f"{text}#{len(rows)}"
        if key in seen:
            continue
        seen.add(key)
        name = f"{preset}_{len(rows):05d}.png"
        rel = f"images/{name}"
        save_line(
            text,
            img_dir / name,
            style=style,
            seed=rng.randint(0, 2**30),
            thin_gray=thin_gray if preset == "thermal" else False,
            low_contrast=low_contrast if preset == "thermal" else False,
        )
        rows.append((rel, text))

    write_tsv(out_dir / "gt.tsv", rows)
    holdout_n = min(max(holdout_n, 0), len(rows))
    train_rows = rows[:-holdout_n] if holdout_n else rows
    write_tsv(out_dir / "train.tsv", train_rows)
    if holdout_n:
        import shutil

        hold_img = out_dir / "holdout" / "images"
        hold_img.mkdir(parents=True, exist_ok=True)
        hold_rows: list[tuple[str, str]] = []
        for rel, text in rows[-holdout_n:]:
            shutil.copy2(out_dir / rel, hold_img / Path(rel).name)
            hold_rows.append((f"images/{Path(rel).name}", text))
        write_tsv(out_dir / "holdout" / "gt.tsv", hold_rows)

    meta = {
        "preset": preset,
        "n": len(rows),
        "holdout_n": holdout_n,
        "height": REC_H,
        "width": REC_W,
        "seed": seed,
        "thin_gray": thin_gray,
        "low_contrast": low_contrast,
        "nakaguro": nakaguro,
        "rooms_3digit": rooms_3digit,
        "katakana_nouns": katakana_nouns,
        "toponyms": toponyms,
        "common_nouns": common_nouns,
        "pii_free": True,
        "full_frame_ocr": False,
    }
    (out_dir / "meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return meta


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--preset", choices=("thermal", "chiyoda"), default="thermal")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--n", type=int, default=128)
    p.add_argument("--holdout-n", type=int, default=64, help="held-out thermal gt.tsv (gate n≥60)")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--thin-gray", action="store_true", default=True)
    p.add_argument("--no-thin-gray", action="store_false", dest="thin_gray")
    p.add_argument("--low-contrast", action="store_true", default=True)
    p.add_argument("--no-low-contrast", action="store_false", dest="low_contrast")
    p.add_argument("--nakaguro", action="store_true", default=True)
    p.add_argument("--no-nakaguro", action="store_false", dest="nakaguro")
    p.add_argument("--rooms-3digit", action="store_true", default=True)
    p.add_argument("--no-rooms-3digit", action="store_false", dest="rooms_3digit")
    p.add_argument("--katakana-nouns", action="store_true", default=True)
    p.add_argument("--no-katakana-nouns", action="store_false", dest="katakana_nouns")
    p.add_argument("--toponyms", action="store_true", default=True)
    p.add_argument("--no-toponyms", action="store_false", dest="toponyms")
    p.add_argument("--common-nouns", action="store_true", default=True)
    p.add_argument("--no-common-nouns", action="store_false", dest="common_nouns")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.preset == "thermal":
        # Thermal preset forces the LINE-crop style flags unless explicitly off.
        pass
    meta = generate(
        out_dir=Path(args.out_dir),
        n=args.n,
        preset=args.preset,
        seed=args.seed,
        thin_gray=args.thin_gray,
        low_contrast=args.low_contrast,
        nakaguro=args.nakaguro,
        rooms_3digit=args.rooms_3digit,
        katakana_nouns=args.katakana_nouns,
        toponyms=args.toponyms,
        common_nouns=args.common_nouns,
        holdout_n=args.holdout_n if args.preset == "thermal" else 0,
    )
    print(json.dumps(meta, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
