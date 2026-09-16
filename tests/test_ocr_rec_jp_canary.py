#!/usr/bin/env python3
"""Tests for ocr_rec_jp canary alias, NHWC compile guards, delivery-nav opt-in."""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import unittest
import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HAILO_SERVER = ROOT / "Kyat_me" / "hailo-server"
DELIVERY_NAV = ROOT / "Kyat_me" / "delivery-nav"
COMPILE_SCRIPT = HAILO_SERVER / "scripts" / "jp_ocr_hef" / "compile_jp_ocr_rec.py"
DEPLOY_SCRIPT = HAILO_SERVER / "scripts" / "deploy_to_nfs.sh"

sys.path.insert(0, str(HAILO_SERVER))
sys.path.insert(0, str(DELIVERY_NAV))

from hailo_inference.aliases import (  # noqa: E402
    CANARY_OCR_REC_JP_ALIAS,
    CANARY_OCR_REC_JP_STEM,
    MODEL_ALIASES,
    PRODUCTION_OCR_REC_ALIAS,
    PRODUCTION_OCR_REC_STEM,
    hef_stem_for_alias,
    merge_canary_ocr_rec_jp,
)

spec = importlib.util.spec_from_file_location("compile_jp_ocr_rec", COMPILE_SCRIPT)
compile_jp_ocr_rec = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(compile_jp_ocr_rec)

import hailo_ocr  # noqa: E402


class ModelAliasTests(unittest.TestCase):
    def test_ocr_rec_is_zoo_and_unchanged(self):
        self.assertEqual(MODEL_ALIASES[PRODUCTION_OCR_REC_ALIAS], PRODUCTION_OCR_REC_STEM)
        self.assertEqual(PRODUCTION_OCR_REC_STEM, "paddle_ocr_v5_mobile_recognition")
        self.assertNotIn("_jp", MODEL_ALIASES[PRODUCTION_OCR_REC_ALIAS])

    def test_ocr_rec_jp_canary_stem(self):
        self.assertEqual(MODEL_ALIASES[CANARY_OCR_REC_JP_ALIAS], CANARY_OCR_REC_JP_STEM)
        self.assertEqual(
            MODEL_ALIASES["ocr_rec_jp"], "paddle_ocr_v5_mobile_recognition_jp"
        )

    def test_aliases_are_distinct(self):
        self.assertNotEqual(
            MODEL_ALIASES[PRODUCTION_OCR_REC_ALIAS],
            MODEL_ALIASES[CANARY_OCR_REC_JP_ALIAS],
        )

    def test_merge_does_not_overwrite_existing_ocr_rec(self):
        existing = {
            "ocr_rec": "paddle_ocr_v5_mobile_recognition",
            "ocr_det": "paddle_ocr_v5_mobile_detection",
        }
        merged = merge_canary_ocr_rec_jp(existing)
        self.assertEqual(merged["ocr_rec"], "paddle_ocr_v5_mobile_recognition")
        self.assertEqual(merged["ocr_rec_jp"], CANARY_OCR_REC_JP_STEM)
        self.assertEqual(merged["ocr_det"], "paddle_ocr_v5_mobile_detection")
        self.assertEqual(existing.get("ocr_rec_jp"), None)

    def test_hef_stem_passthrough(self):
        self.assertEqual(hef_stem_for_alias("ocr_rec_jp"), CANARY_OCR_REC_JP_STEM)
        self.assertEqual(hef_stem_for_alias("ocr_rec"), PRODUCTION_OCR_REC_STEM)


class CompileConstraintTests(unittest.TestCase):
    def test_hw_arch_hailo8_only(self):
        self.assertEqual(compile_jp_ocr_rec.assert_hw_arch("hailo8"), "hailo8")
        for bad in ("hailo10", "hailo10h", "hailo8l", "hailo15"):
            with self.assertRaises(compile_jp_ocr_rec.CompileConstraintError):
                compile_jp_ocr_rec.assert_hw_arch(bad)

    def test_dfc_5_forbidden(self):
        compile_jp_ocr_rec.assert_dfc_not_v5("3.31.0")
        compile_jp_ocr_rec.assert_dfc_not_v5("4.23.0")
        compile_jp_ocr_rec.assert_dfc_pinned_3_33_1("3.33.1")
        with self.assertRaises(compile_jp_ocr_rec.CompileConstraintError):
            compile_jp_ocr_rec.assert_dfc_not_v5("5.1.1")
        with self.assertRaises(compile_jp_ocr_rec.CompileConstraintError):
            compile_jp_ocr_rec.assert_dfc_pinned_3_33_1("3.31.0")
        with self.assertRaises(compile_jp_ocr_rec.CompileConstraintError):
            compile_jp_ocr_rec.assert_dfc_pinned_3_33_1("5.0.0")

    def test_pickle_calib_forbidden(self):
        with self.assertRaises(compile_jp_ocr_rec.CompileConstraintError):
            compile_jp_ocr_rec.assert_calib_source_not_pickle("calib.pkl")
        src = Path(COMPILE_SCRIPT).read_text(encoding="utf-8")
        self.assertNotIn("import pickle", src)

    def test_v3_refuses_live_canary_out(self):
        with self.assertRaises(compile_jp_ocr_rec.CompileConstraintError):
            compile_jp_ocr_rec.assert_v3_out_not_live_canary(
                "paddle_ocr_v5_mobile_recognition_jp.hef", "v3"
            )
        with self.assertRaises(compile_jp_ocr_rec.CompileConstraintError):
            compile_jp_ocr_rec.assert_v3_out_not_live_canary("ocr_rec.hef", "v3")
        compile_jp_ocr_rec.assert_v3_out_not_live_canary(
            "paddle_ocr_v5_mobile_recognition_jp_v3.hef", "v3"
        )

    def test_v3_check_only_pins_dfc_3_33_1(self):
        bad = subprocess.run(
            [
                sys.executable,
                str(COMPILE_SCRIPT),
                "--check-only",
                "--variant",
                "v3",
                "--dfc-version",
                "3.31.0",
            ],
            check=False,
            capture_output=True,
            text=True,
        )
        self.assertNotEqual(bad.returncode, 0)
        good = subprocess.run(
            [
                sys.executable,
                str(COMPILE_SCRIPT),
                "--check-only",
                "--variant",
                "v3",
                "--dfc-version",
                "3.33.1",
                "--out",
                "paddle_ocr_v5_mobile_recognition_jp_v3.hef",
            ],
            check=False,
            capture_output=True,
            text=True,
        )
        self.assertEqual(good.returncode, 0, good.stderr)

    def test_calib_rejects_nchw(self):
        class Fake:
            def __init__(self, shape):
                self.shape = shape

        compile_jp_ocr_rec.assert_calib_nhwc(Fake((8, 48, 320, 3)))
        with self.assertRaises(compile_jp_ocr_rec.CompileConstraintError):
            compile_jp_ocr_rec.assert_calib_nhwc(Fake((8, 3, 48, 320)))

    def test_check_only_cli(self):
        result = subprocess.run(
            [sys.executable, str(COMPILE_SCRIPT), "--check-only", "--dfc-version", "3.31.0"],
            check=False,
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_check_only_rejects_hailo10(self):
        result = subprocess.run(
            [
                sys.executable,
                str(COMPILE_SCRIPT),
                "--check-only",
                "--hw-arch",
                "hailo10",
                "--dfc-version",
                "3.31.0",
            ],
            check=False,
            capture_output=True,
            text=True,
        )
        self.assertNotEqual(result.returncode, 0)


class DeployScriptTests(unittest.TestCase):
    def test_dry_run_without_nfs(self):
        result = subprocess.run(
            ["bash", str(DEPLOY_SCRIPT), "--dry-run"],
            check=False,
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("paddle_ocr_v5_mobile_recognition_jp.hef", result.stdout)
        self.assertIn("will not be touched", result.stdout)

    def test_dry_run_verifies_src(self):
        with tempfile.TemporaryDirectory() as tmp:
            fake = Path(tmp) / "ppocrv5_mobile_rec_jp_v2.hef"
            fake.write_bytes(b"not-a-real-hef")
            result = subprocess.run(
                ["bash", str(DEPLOY_SCRIPT), "--dry-run", str(fake)],
                check=False,
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(result.returncode, 0)


class DeliveryNavRecModelTests(unittest.TestCase):
    def test_default_is_zoo_ocr_rec(self):
        self.assertEqual(hailo_ocr.DEFAULT_REC_MODEL, "ocr_rec")
        self.assertEqual(hailo_ocr.normalize_rec_model(None), "ocr_rec")
        self.assertEqual(hailo_ocr.normalize_rec_model(""), "ocr_rec")
        self.assertEqual(hailo_ocr.rec_model_from_env({}), "ocr_rec")

    def test_opt_in_ocr_rec_jp(self):
        self.assertEqual(hailo_ocr.normalize_rec_model("ocr_rec_jp"), "ocr_rec_jp")
        self.assertEqual(
            hailo_ocr.normalize_rec_model("paddle_ocr_v5_mobile_recognition_jp"),
            "ocr_rec_jp",
        )
        self.assertEqual(
            hailo_ocr.rec_model_from_env({"HAILO_OCR_REC_MODEL": "ocr_rec_jp"}),
            "ocr_rec_jp",
        )

    def test_unknown_falls_back_to_zoo(self):
        self.assertEqual(hailo_ocr.normalize_rec_model("something_else"), "ocr_rec")

    def test_hef_stem_default_not_jp(self):
        self.assertEqual(hailo_ocr.rec_hef_stem(), PRODUCTION_OCR_REC_STEM)
        self.assertEqual(hailo_ocr.rec_hef_stem("ocr_rec_jp"), CANARY_OCR_REC_JP_STEM)


if __name__ == "__main__":
    unittest.main()
