#!/usr/bin/env python3
"""Compile a Japanese PaddleOCR v5 mobile recognition HEF (Hailo-8 only).

Hard constraints (do not relax):
- ``hw_arch`` is hailo8 only (not hailo8l, not hailo10 / hailo15).
- Hailo Dataflow Compiler 5.x is forbidden (that line is Hailo-10).
- ``ClientRunner.optimize`` calibration tensors must be NHWC
  ``(N, H, W, C)`` with C=3. NCHW calib is the failure mode that produced
  a bad JP rec compile before the NHWC fix.

This script does not write production ``ocr_rec`` /
``paddle_ocr_v5_mobile_recognition.hef``. v2 default stem is
``paddle_ocr_v5_mobile_recognition_jp``. Thermal **v3** stages
``paddle_ocr_v5_mobile_recognition_jp_v3.hef`` and must not overwrite the
live canary until gates pass with numbers.

v3 compile on aung: Hailo-8 **DFC 3.33.1**, NHWC calib from line crops,
**no pickle**, **no DFC5**. Only after ``eval_rec_compare`` (C) wins.
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import Iterable, Sequence

ALLOWED_HW_ARCH = "hailo8"
FORBIDDEN_HW_ARCH = frozenset({"hailo8l", "hailo10", "hailo10h", "hailo15"})
FORBIDDEN_DFC_MAJOR = 5
PINNED_DFC = "3.33.1"  # aung Hailo-8 compile after ONNX eval (C) wins
REC_INPUT_HWC = (48, 320, 3)  # PP-OCRv5 mobile recognition (H, W, C)
CANARY_OUT_STEM = "paddle_ocr_v5_mobile_recognition_jp"  # live v2; do not overwrite for v3
V3_OUT_STEM = "paddle_ocr_v5_mobile_recognition_jp_v3"
PRODUCTION_STEM = "paddle_ocr_v5_mobile_recognition"
PICKLE_SUFFIXES = frozenset({".pkl", ".pickle"})


class CompileConstraintError(ValueError):
    """Raised when hw_arch, DFC version, or calib layout is unsafe."""


def parse_dfc_major(version: str) -> int:
    """Return the leading major version from a DFC version string."""
    head = version.strip().split(".")[0]
    if not head.isdigit():
        raise CompileConstraintError(f"Unparseable DFC version: {version!r}")
    return int(head)


def assert_hw_arch(hw_arch: str) -> str:
    arch = hw_arch.strip().lower()
    if arch in FORBIDDEN_HW_ARCH or arch != ALLOWED_HW_ARCH:
        raise CompileConstraintError(
            f"hw_arch={hw_arch!r} is not allowed. Japanese rec canary is "
            f"hailo8-only (forbid hailo10 / hailo8l / DFC 5.x)."
        )
    return arch


def assert_dfc_not_v5(version: str) -> None:
    major = parse_dfc_major(version)
    if major >= FORBIDDEN_DFC_MAJOR:
        raise CompileConstraintError(
            f"DFC {version} (major {major}) is forbidden for this HEF. "
            f"Use Hailo-8 DFC {PINNED_DFC} on aung, not DFC 5.x."
        )


def assert_dfc_pinned_3_33_1(version: str) -> None:
    """v3 compile on aung after eval C. Tests may skip this and only ban DFC5."""
    assert_dfc_not_v5(version)
    if version.strip() != PINNED_DFC:
        raise CompileConstraintError(
            f"DFC {version} is not pinned {PINNED_DFC}. "
            "Thermal v3 HEF is compiled on aung with Hailo-8 DFC 3.33.1 "
            "after Zoo-vs-v3 ONNX gates pass. No DFC5."
        )


def assert_calib_source_not_pickle(path: str) -> str:
    """Calib is an image directory (NHWC). Pickle datasets are forbidden."""
    suffix = os.path.splitext(path)[1].lower()
    if suffix in PICKLE_SUFFIXES:
        raise CompileConstraintError(
            f"pickle calib {path} is forbidden; pass a directory of RGB line crops"
        )
    if os.path.isfile(path) and suffix in PICKLE_SUFFIXES:
        raise CompileConstraintError("pickle calib is forbidden")
    return path


def assert_v3_out_not_live_canary(out_hef: str, variant: str) -> None:
    """Do not replace the live v2 canary HEF until gates pass with numbers."""
    base = os.path.basename(out_hef)
    if variant == "v3" and base in {
        CANARY_OUT_STEM + ".hef",
        "ppocrv5_mobile_rec_jp_v2.hef",
        PRODUCTION_STEM + ".hef",
        "ocr_rec.hef",
    }:
        raise CompileConstraintError(
            f"Refusing to write live canary/Zoo HEF {base} for variant=v3. "
            f"Stage as {V3_OUT_STEM}.hef until thermal gates pass."
        )


def assert_calib_nhwc(calib, expected_hwc: tuple[int, int, int] = REC_INPUT_HWC):
    """Require a 4-D NHWC array (N, H, W, C). Reject NCHW."""
    shape = tuple(getattr(calib, "shape", ()))
    if len(shape) != 4:
        raise CompileConstraintError(
            f"Calibration must be NHWC (N,H,W,C); got shape {shape}"
        )
    _n, h, w, c = shape
    eh, ew, ec = expected_hwc
    if (h, w, c) != (eh, ew, ec):
        # Common mistake: NCHW (N, 3, 48, 320)
        if shape[1] == ec and shape[2] == eh and shape[3] == ew:
            raise CompileConstraintError(
                f"Calibration looks NCHW {shape}; DFC optimize needs NHWC "
                f"(N, {eh}, {ew}, {ec})."
            )
        raise CompileConstraintError(
            f"Calibration spatial/channel shape {shape[1:]} != NHWC "
            f"{expected_hwc}."
        )
    return calib


def _iter_image_paths(calib_dir: str) -> Iterable[str]:
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    for name in sorted(os.listdir(calib_dir)):
        if os.path.splitext(name)[1].lower() in exts:
            yield os.path.join(calib_dir, name)


def load_calib_nhwc(calib_dir: str, max_images: int = 64):
    """Load RGB crops as float32 NHWC in 0–255 (no NCHW transpose, no pickle)."""
    assert_calib_source_not_pickle(calib_dir)
    try:
        import numpy as np
        from PIL import Image
    except ImportError as exc:  # pragma: no cover - optional at check-only
        raise CompileConstraintError(
            "numpy and Pillow are required to load calibration images"
        ) from exc

    h, w, c = REC_INPUT_HWC
    paths = list(_iter_image_paths(calib_dir))[:max_images]
    if not paths:
        raise CompileConstraintError(f"No images found in {calib_dir}")

    batch = []
    for path in paths:
        img = Image.open(path).convert("RGB").resize((w, h))
        arr = np.asarray(img, dtype=np.float32)
        if arr.shape != (h, w, c):
            raise CompileConstraintError(
                f"{path} produced {arr.shape}, expected {(h, w, c)} NHWC"
            )
        batch.append(arr)
    calib = np.stack(batch, axis=0)
    return assert_calib_nhwc(calib)


def resolve_dfc_version() -> str:
    try:
        import hailo_sdk_client

        version = getattr(hailo_sdk_client, "__version__", None)
        if version:
            return str(version)
    except ImportError:
        pass
    env = os.environ.get("HAILO_DFC_VERSION", "").strip()
    if env:
        return env
    raise CompileConstraintError(
        "Cannot determine DFC version (install hailo_sdk_client or set "
        "HAILO_DFC_VERSION)."
    )


def compile_hef(
    onnx_path: str,
    calib_dir: str,
    out_hef: str,
    hw_arch: str = ALLOWED_HW_ARCH,
    net_name: str = CANARY_OUT_STEM,
    variant: str = "v2",
    require_dfc_3_33_1: bool = False,
) -> str:
    assert_hw_arch(hw_arch)
    dfc = resolve_dfc_version()
    if require_dfc_3_33_1 or variant == "v3":
        assert_dfc_pinned_3_33_1(dfc)
    else:
        assert_dfc_not_v5(dfc)
    out_base = os.path.basename(out_hef)
    if PRODUCTION_STEM + ".hef" == out_base or out_base == "ocr_rec.hef":
        raise CompileConstraintError(
            f"Refusing to write production recognition HEF {out_base}"
        )
    assert_v3_out_not_live_canary(out_hef, variant)
    assert_calib_source_not_pickle(calib_dir)
    if variant == "v3" and net_name == CANARY_OUT_STEM:
        net_name = V3_OUT_STEM

    from hailo_sdk_client import ClientRunner

    calib = load_calib_nhwc(calib_dir)
    runner = ClientRunner(hw_arch=hw_arch)
    runner.translate_onnx_model(onnx_path, net_name)
    runner.optimize(calib)
    compiled = runner.compile()
    os.makedirs(os.path.dirname(os.path.abspath(out_hef)) or ".", exist_ok=True)
    with open(out_hef, "wb") as handle:
        handle.write(compiled)
    return out_hef


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--onnx", help="PP-OCRv5 mobile JP recognition ONNX")
    parser.add_argument("--calib-dir", help="Directory of NHWC RGB line crops")
    parser.add_argument(
        "--out",
        default="",
        help="Output HEF path (must not be the Zoo ocr_rec filename)",
    )
    parser.add_argument(
        "--variant",
        choices=("v2", "v3"),
        default="v2",
        help="v3 stages paddle_ocr_v5_mobile_recognition_jp_v3.hef; "
        "does not overwrite live canary until gates pass",
    )
    parser.add_argument("--hw-arch", default=ALLOWED_HW_ARCH)
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Validate constraints without calling DFC",
    )
    parser.add_argument("--dfc-version", help="Override DFC version (tests)")
    parser.add_argument(
        "--require-dfc-3.33.1",
        dest="require_dfc_331",
        action="store_true",
        help="Pin Hailo-8 DFC 3.33.1 (aung v3 compile after eval C)",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        assert_hw_arch(args.hw_arch)
        out = args.out or (
            f"{V3_OUT_STEM}.hef" if args.variant == "v3" else f"{CANARY_OUT_STEM}.hef"
        )
        assert_v3_out_not_live_canary(out, args.variant)
        if args.calib_dir:
            assert_calib_source_not_pickle(args.calib_dir)
        version = args.dfc_version or os.environ.get("HAILO_DFC_VERSION")
        pin = args.require_dfc_331 or args.variant == "v3"
        if version:
            if pin:
                assert_dfc_pinned_3_33_1(version)
            else:
                assert_dfc_not_v5(version)
        elif not args.check_only:
            dfc = resolve_dfc_version()
            if pin:
                assert_dfc_pinned_3_33_1(dfc)
            else:
                assert_dfc_not_v5(dfc)
        if args.check_only:
            return 0
        if not args.onnx or not args.calib_dir:
            raise CompileConstraintError("--onnx and --calib-dir are required")
        compile_hef(
            args.onnx,
            args.calib_dir,
            out,
            hw_arch=args.hw_arch,
            variant=args.variant,
            require_dfc_3_33_1=pin,
        )
    except CompileConstraintError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
