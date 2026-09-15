#!/usr/bin/env python3
"""Compile a Japanese PaddleOCR v5 mobile recognition HEF (Hailo-8 only).

Hard constraints (do not relax):
- ``hw_arch`` is hailo8 only (not hailo8l, not hailo10 / hailo15).
- Hailo Dataflow Compiler 5.x is forbidden (that line is Hailo-10).
- ``ClientRunner.optimize`` calibration tensors must be NHWC
  ``(N, H, W, C)`` with C=3. NCHW calib is the failure mode that produced
  a bad JP rec compile before the NHWC fix.

This script does not write production ``ocr_rec`` /
``paddle_ocr_v5_mobile_recognition.hef``. Output default stem is
``paddle_ocr_v5_mobile_recognition_jp``.
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import Iterable, Sequence

ALLOWED_HW_ARCH = "hailo8"
FORBIDDEN_HW_ARCH = frozenset({"hailo8l", "hailo10", "hailo10h", "hailo15"})
FORBIDDEN_DFC_MAJOR = 5
REC_INPUT_HWC = (48, 320, 3)  # PP-OCRv5 mobile recognition (H, W, C)
CANARY_OUT_STEM = "paddle_ocr_v5_mobile_recognition_jp"
PRODUCTION_STEM = "paddle_ocr_v5_mobile_recognition"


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
            "Use Hailo-8 DFC 3.x/4.x, not DFC 5.x."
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
    """Load RGB crops as float32 NHWC in 0–255 (no NCHW transpose)."""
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
) -> str:
    assert_hw_arch(hw_arch)
    assert_dfc_not_v5(resolve_dfc_version())
    out_base = os.path.basename(out_hef)
    if PRODUCTION_STEM + ".hef" == out_base or out_base == "ocr_rec.hef":
        raise CompileConstraintError(
            f"Refusing to write production recognition HEF {out_base}"
        )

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
        default=f"{CANARY_OUT_STEM}.hef",
        help="Output HEF path (must not be the Zoo ocr_rec filename)",
    )
    parser.add_argument("--hw-arch", default=ALLOWED_HW_ARCH)
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Validate constraints without calling DFC",
    )
    parser.add_argument("--dfc-version", help="Override DFC version (tests)")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        assert_hw_arch(args.hw_arch)
        version = args.dfc_version or os.environ.get("HAILO_DFC_VERSION")
        if version:
            assert_dfc_not_v5(version)
        elif not args.check_only:
            assert_dfc_not_v5(resolve_dfc_version())
        if args.check_only:
            return 0
        if not args.onnx or not args.calib_dir:
            raise CompileConstraintError("--onnx and --calib-dir are required")
        compile_hef(args.onnx, args.calib_dir, args.out, hw_arch=args.hw_arch)
    except CompileConstraintError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
