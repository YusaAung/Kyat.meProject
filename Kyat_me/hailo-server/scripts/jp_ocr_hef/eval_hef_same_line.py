#!/usr/bin/env python3
"""Optional same-line HEF compare (no detector, no full-frame /ocr).

Compares Zoo ``ocr_rec`` vs canary/v3 ``ocr_rec_jp`` on already-cropped
48×320 lines. Predictions can come from:

* TSV files produced on Hailo hardware (``--zoo-pred`` / ``--jp-pred``)
* HTTP rec-only endpoint (``--hailo-url`` + ``--rec-path``, default ``/rec``)

Refuses ``/ocr`` as the rec path. Gate 3 is ``jp NED≥Zoo and exact≥Zoo``.
Does not overwrite NFS canary HEF.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from eval_rec_compare import (
    MIN_N,
    EvalError,
    compare,
    load_gt_tsv,
    load_pred_tsv,
)

DEFAULT_REC_PATH = "/rec"
FORBIDDEN_PATHS = ("/ocr", "/ocr/", "/v1/ocr")


def assert_not_full_frame(path: str) -> str:
    cleaned = path.strip() or DEFAULT_REC_PATH
    for bad in FORBIDDEN_PATHS:
        if cleaned == bad or cleaned.endswith("/ocr"):
            raise EvalError(
                f"Refuse full-frame {cleaned!r}. Same-line HEF compare is rec-only "
                f"(use {DEFAULT_REC_PATH} on 48×320 crops, no det)."
            )
    return cleaned


def hailo_rec_predict(
    *,
    url: str,
    rec_path: str,
    alias: str,
    gt: list[tuple[str, str]],
    image_root: Path,
) -> dict[str, str]:
    """POST one line crop. Hardware-only; not used in cloud CI."""
    import base64
    import urllib.error
    import urllib.request

    rec_path = assert_not_full_frame(rec_path)
    endpoint = url.rstrip("/") + rec_path
    preds: dict[str, str] = {}
    for rel, _gt in gt:
        payload = json.dumps(
            {
                "model": alias,
                "det": False,
                "image_b64": base64.b64encode((image_root / rel).read_bytes()).decode(
                    "ascii"
                ),
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            endpoint,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                body = json.loads(resp.read().decode("utf-8"))
        except urllib.error.URLError as exc:
            raise EvalError(f"hailo rec failed for {alias}: {exc}") from exc
        text = body.get("text") or body.get("rec") or ""
        preds[rel] = text
    return preds


def check_health(url: str) -> dict:
    import urllib.request

    endpoint = url.rstrip("/") + "/health"
    with urllib.request.urlopen(endpoint, timeout=10) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    ready = bool(body.get("ocr_ready") is True or body.get("ocr_ready") == "true")
    return {"raw": body, "ocr_ready": ready}


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gt", required=True)
    p.add_argument("--image-root", default="")
    p.add_argument("--zoo-pred", default="")
    p.add_argument("--jp-pred", default="")
    p.add_argument("--hailo-url", default="")
    p.add_argument("--rec-path", default=DEFAULT_REC_PATH)
    p.add_argument("--zoo-alias", default="ocr_rec")
    p.add_argument("--jp-alias", default="ocr_rec_jp")
    p.add_argument("--health", action="store_true")
    p.add_argument("--min-n", type=int, default=MIN_N)
    p.add_argument("--out", default="")
    p.add_argument("--no-det", action="store_true", default=True)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        rec_path = assert_not_full_frame(args.rec_path)
        gt_path = Path(args.gt)
        image_root = Path(args.image_root) if args.image_root else gt_path.parent
        health = None
        if args.health:
            if not args.hailo_url:
                raise EvalError("--health requires --hailo-url")
            health = check_health(args.hailo_url)
        if args.zoo_pred and args.jp_pred:
            zoo_pred = load_pred_tsv(Path(args.zoo_pred))
            jp_pred = load_pred_tsv(Path(args.jp_pred))
        elif args.hailo_url:
            gt = load_gt_tsv(gt_path)
            zoo_pred = hailo_rec_predict(
                url=args.hailo_url,
                rec_path=rec_path,
                alias=args.zoo_alias,
                gt=gt,
                image_root=image_root,
            )
            jp_pred = hailo_rec_predict(
                url=args.hailo_url,
                rec_path=rec_path,
                alias=args.jp_alias,
                gt=gt,
                image_root=image_root,
            )
        else:
            raise EvalError("pass --zoo-pred/--jp-pred or --hailo-url")
        result = compare(
            gt_path=gt_path,
            zoo_pred=zoo_pred,
            v3_pred=jp_pred,
            min_n=args.min_n,
        )
        result["backend"] = "hef_same_line"
        result["no_det"] = True
        result["rec_path"] = rec_path
        result["jp"] = result.pop("v3")
        if health is not None:
            result["health"] = {"ocr_ready": health["ocr_ready"]}
            result["gates"]["ocr_ready"] = health["ocr_ready"]
            result["gates"]["all"] = result["gates"]["all"] and health["ocr_ready"]
        text = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
        if args.out:
            Path(args.out).write_text(text, encoding="utf-8")
        sys.stdout.write(text)
        return 0 if result["gates"]["all"] else 3
    except EvalError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
