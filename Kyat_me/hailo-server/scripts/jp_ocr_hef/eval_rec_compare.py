#!/usr/bin/env python3
"""Compare Zoo ONNX vs thermal v3 ONNX on held-out thermal LINE gt.tsv.

Metrics: exact match and 1-NED (higher is better). Requires n≥60.
Never uses full-frame /ocr. Line crops only (48×320 rec).

ONNX is optional: you can pass --zoo-pred / --v3-pred TSV files produced
on Mac. Direct ONNX needs onnxruntime and the two rec models.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from rec_metrics import beats_baseline, score_pairs

MIN_N = 60
FORBIDDEN_FULL_FRAME = "/ocr"


class EvalError(RuntimeError):
    pass


def load_gt_tsv(path: Path) -> list[tuple[str, str]]:
    rows: list[tuple[str, str]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rel, text = line.split("\t", 1)
        rows.append((rel, text))
    return rows


def load_pred_tsv(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    for rel, text in load_gt_tsv(path):
        out[rel] = text
    return out


def pairs_from_preds(gt: list[tuple[str, str]], pred: dict[str, str]) -> list[tuple[str, str]]:
    missing = [rel for rel, _ in gt if rel not in pred]
    if missing:
        raise EvalError(f"missing predictions for {len(missing)} lines e.g. {missing[0]}")
    return [(pred[rel], text) for rel, text in gt]


def run_onnx_dir(
    gt: list[tuple[str, str]],
    image_root: Path,
    onnx_path: Path,
    charset_path: Path,
) -> dict[str, str]:
    try:
        import numpy as np
        import onnxruntime as ort
    except ImportError as exc:
        raise EvalError(
            "onnxruntime is required for --zoo-onnx / --v3-onnx. "
            "On this host pass --zoo-pred/--v3-pred instead."
        ) from exc

    from rec_infer import decode_logits, load_line_chw

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    inp = sess.get_inputs()[0].name
    preds: dict[str, str] = {}
    for rel, _gt in gt:
        chw = load_line_chw(image_root / rel)
        logits = sess.run(None, {inp: chw[None, ...]})[0]
        preds[rel] = decode_logits(np.asarray(logits), charset_path)
    return preds


def compare(
    *,
    gt_path: Path,
    zoo_pred: dict[str, str],
    v3_pred: dict[str, str],
    min_n: int = MIN_N,
) -> dict:
    gt = load_gt_tsv(gt_path)
    n = len(gt)
    zoo = score_pairs(pairs_from_preds(gt, zoo_pred))
    v3 = score_pairs(pairs_from_preds(gt, v3_pred))
    beat = beats_baseline(v3, zoo)
    gates = {
        "min_n": n >= min_n,
        **beat,
        "all": n >= min_n and beat["exact_ge_zoo"] and beat["ned_ge_zoo"],
    }
    return {
        "n": n,
        "min_n": min_n,
        "gt": str(gt_path),
        "full_frame_ocr": False,
        "zoo": zoo.as_dict(),
        "v3": v3.as_dict(),
        "gates": gates,
        "note": "NED is 1 - LCS-levenshtein/max(len); higher is better (NED≥Zoo).",
    }


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gt", required=True, help="held-out thermal line gt.tsv")
    p.add_argument("--image-root", default="", help="default: parent of gt.tsv")
    p.add_argument("--zoo-onnx", default="")
    p.add_argument("--v3-onnx", default="")
    p.add_argument("--zoo-pred", default="", help="TSV rel\\tpred if ONNX not available")
    p.add_argument("--v3-pred", default="")
    p.add_argument("--charset", default=str(HERE / "lexicon" / "ppocrv5_dict.txt"))
    p.add_argument("--min-n", type=int, default=MIN_N)
    p.add_argument("--out", default="")
    p.add_argument(
        "--allow-full-frame-ocr",
        action="store_true",
        help="Forbidden for HEF gates. Do not set.",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if FORBIDDEN_FULL_FRAME in (args.zoo_onnx + args.v3_onnx) and not args.allow_full_frame_ocr:
            raise EvalError("Refuse full-frame /ocr as an HEF metric")
        if args.allow_full_frame_ocr:
            raise EvalError("full-frame /ocr is forbidden for rec HEF gates")
        gt_path = Path(args.gt)
        image_root = Path(args.image_root) if args.image_root else gt_path.parent
        gt = load_gt_tsv(gt_path)
        if args.zoo_pred and args.v3_pred:
            zoo_pred = load_pred_tsv(Path(args.zoo_pred))
            v3_pred = load_pred_tsv(Path(args.v3_pred))
        elif args.zoo_onnx and args.v3_onnx:
            zoo_pred = run_onnx_dir(gt, image_root, Path(args.zoo_onnx), Path(args.charset))
            v3_pred = run_onnx_dir(gt, image_root, Path(args.v3_onnx), Path(args.charset))
        else:
            raise EvalError("pass --zoo-pred/--v3-pred or --zoo-onnx/--v3-onnx")
        result = compare(
            gt_path=gt_path,
            zoo_pred=zoo_pred,
            v3_pred=v3_pred,
            min_n=args.min_n,
        )
        text = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
        if args.out:
            out = Path(args.out)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(text, encoding="utf-8")
        sys.stdout.write(text)
        return 0 if result["gates"]["all"] else 3
    except EvalError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
