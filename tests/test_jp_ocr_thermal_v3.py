#!/usr/bin/env python3
"""Thermal v3 JP OCR line-CTC pipeline: synth, charset, train guard, eval gates."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
JP = ROOT / "Kyat_me" / "hailo-server" / "scripts" / "jp_ocr_hef"
sys.path.insert(0, str(JP))

import charset  # noqa: E402
import eval_hef_same_line  # noqa: E402
import lexicon_data  # noqa: E402
import mlx_guard  # noqa: E402
import pii  # noqa: E402
import rec_infer  # noqa: E402
import rec_metrics  # noqa: E402
import synth_rec  # noqa: E402

MAKE = JP / "make_diverse_synth.py"
TRAIN = JP / "train_rec.py"
EVAL = JP / "eval_rec_compare.py"
HEF_EVAL = JP / "eval_hef_same_line.py"
SYNTH = JP / "synth_rec.py"


class CharsetTests(unittest.TestCase):
    def test_head_size_18385_keeps_u3000(self):
        lines = charset.load_dict_lines()
        self.assertEqual(len(lines), 18383)
        self.assertEqual(lines[0], "\u3000")
        self.assertEqual("\u3000".strip(), "")
        self.assertEqual(charset.parse_dict_line("\u3000\n"), "\u3000")
        ctc = charset.assert_head_size_18385()
        self.assertEqual(len(ctc), 18385)
        self.assertEqual(ctc[0], "blank")
        self.assertEqual(ctc[1], "\u3000")
        self.assertEqual(ctc[-1], " ")

    def test_strip_would_break_head(self):
        raw = (JP / "lexicon" / "ppocrv5_dict.txt").read_text(encoding="utf-8")
        broken = [ln.strip() for ln in raw.splitlines() if ln.strip()]
        self.assertNotIn("\u3000", broken)
        self.assertLess(len(broken), 18383)


class LexiconPiiTests(unittest.TestCase):
    def test_lexicon_is_pii_free_and_has_style_tokens(self):
        packs = lexicon_data.load_thermal_packs()
        self.assertIn("ラ・セゾン", packs["nakaguro"])
        self.assertIn("千代田", packs["chiyoda"])
        self.assertTrue(any("・" in n for n in packs["nakaguro"]))
        blob = "\n".join(
            sum((packs[k] for k in ("toponyms", "nouns", "katakana", "nakaguro", "chiyoda")), [])
        )
        self.assertTrue(pii.is_pii_free(blob))
        self.assertFalse(pii.is_pii_free("山田太郎様"))
        self.assertFalse(pii.is_pii_free("03-1234-5678"))
        self.assertFalse(pii.is_pii_free("お届け先 東京都"))
        self.assertFalse(pii.is_pii_free("1丁目2番"))


class MetricsTests(unittest.TestCase):
    def test_exact_and_ned_higher_is_better(self):
        self.assertEqual(rec_metrics.ned_score("千代田", "千代田"), 1.0)
        self.assertLess(rec_metrics.ned_score("千代田区", "千代田"), 1.0)
        zoo = rec_metrics.score_pairs([("千代田x", "千代田")] * 60)
        v3 = rec_metrics.score_pairs([("千代田", "千代田")] * 60)
        beat = rec_metrics.beats_baseline(v3, zoo)
        self.assertTrue(beat["exact_ge_zoo"] and beat["ned_ge_zoo"])
        self.assertGreaterEqual(v3.ned, zoo.ned)


class CtcDecodeTests(unittest.TestCase):
    def test_greedy_collapse(self):
        import numpy as np

        table = {1: "ラ", 2: "・", 3: "セ"}
        logits = np.zeros((6, 8), dtype=np.float32)
        logits[0, 1] = 5
        logits[1, 1] = 5
        logits[2, 2] = 5
        logits[3, 3] = 5
        logits[4, 0] = 5
        logits[5, 0] = 5
        self.assertEqual(rec_infer.ctc_greedy_decode(logits, table), "ラ・セ")


class MlxGuardTests(unittest.TestCase):
    def test_flag_required_and_never_kills(self):
        src = TRAIN.read_text(encoding="utf-8")
        self.assertNotIn("import signal", src)
        self.assertNotIn("os.kill", src)
        self.assertNotRegex(src, r"subprocess\.[a-z]+\([^)]*pkill")
        with self.assertRaises(mlx_guard.MlxGuardError):
            mlx_guard.assert_safe_to_train(i_know_2b_is_idle=False)
        with patch.object(mlx_guard, "port_open", return_value=True):
            with self.assertRaises(mlx_guard.MlxGuardError):
                mlx_guard.assert_safe_to_train(i_know_2b_is_idle=True)
        with patch.object(mlx_guard, "port_open", return_value=False):
            mlx_guard.assert_safe_to_train(i_know_2b_is_idle=True)

    def test_train_rec_cli_requires_idle_flag_for_train(self):
        with tempfile.TemporaryDirectory() as tmp:
            plan = Path(tmp) / "plan.json"
            dummy = Path(tmp) / "gt.tsv"
            dummy.write_text("images/a.png\t倉庫\n", encoding="utf-8")
            dry = subprocess.run(
                [
                    sys.executable,
                    str(TRAIN),
                    "--train-list",
                    str(dummy),
                    "--eval-list",
                    str(dummy),
                    "--out-plan",
                    str(plan),
                    "--save-dir",
                    tmp,
                ],
                check=False,
                capture_output=True,
                text=True,
            )
            self.assertEqual(dry.returncode, 0, dry.stderr)
            train = subprocess.run(
                [
                    sys.executable,
                    str(TRAIN),
                    "--train",
                    "--train-list",
                    str(dummy),
                    "--eval-list",
                    str(dummy),
                    "--out-plan",
                    str(plan),
                    "--save-dir",
                    tmp,
                ],
                check=False,
                capture_output=True,
                text=True,
            )
            self.assertEqual(train.returncode, 2)
            self.assertIn("i-know-2b-is-idle", train.stderr)


class SynthAndEvalTests(unittest.TestCase):
    def test_thermal_holdout_and_onnx_tsv_gates(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "thermal"
            gen = subprocess.run(
                [
                    sys.executable,
                    str(MAKE),
                    "--preset",
                    "thermal",
                    "--n",
                    "72",
                    "--holdout-n",
                    "64",
                    "--out-dir",
                    str(out),
                    "--seed",
                    "7",
                ],
                check=False,
                capture_output=True,
                text=True,
            )
            self.assertEqual(gen.returncode, 0, gen.stderr + gen.stdout)
            hold = out / "holdout" / "gt.tsv"
            rows = hold.read_text(encoding="utf-8").splitlines()
            self.assertGreaterEqual(len(rows), 60)
            texts = [ln.split("\t", 1)[1] for ln in rows]
            self.assertTrue(all(pii.is_pii_free(t) for t in texts))
            self.assertTrue(any("・" in t for t in texts))
            self.assertTrue(any(ch.isdigit() or "０" <= ch <= "９" for t in texts for ch in t))
            sample = out / "images" / "thermal_00000.png"
            from PIL import Image

            img = Image.open(sample)
            self.assertEqual(img.size, (320, 48))
            img.close()

            zoo_pred = Path(tmp) / "zoo.tsv"
            v3_pred = Path(tmp) / "v3.tsv"
            zoo_lines = []
            v3_lines = []
            for ln in rows:
                rel, gt = ln.split("\t", 1)
                v3_lines.append(f"{rel}\t{gt}")
                zoo_lines.append(f"{rel}\t{gt[:-1] if len(gt) > 1 else 'x'}")
            zoo_pred.write_text("\n".join(zoo_lines) + "\n", encoding="utf-8")
            v3_pred.write_text("\n".join(v3_lines) + "\n", encoding="utf-8")
            report = Path(tmp) / "eval.json"
            ev = subprocess.run(
                [
                    sys.executable,
                    str(EVAL),
                    "--gt",
                    str(hold),
                    "--zoo-pred",
                    str(zoo_pred),
                    "--v3-pred",
                    str(v3_pred),
                    "--min-n",
                    "60",
                    "--out",
                    str(report),
                ],
                check=False,
                capture_output=True,
                text=True,
            )
            self.assertEqual(ev.returncode, 0, ev.stderr + ev.stdout)
            data = json.loads(report.read_text(encoding="utf-8"))
            self.assertGreaterEqual(data["n"], 60)
            self.assertTrue(data["gates"]["all"])
            self.assertFalse(data["full_frame_ocr"])
            self.assertGreaterEqual(data["v3"]["exact"], data["zoo"]["exact"])
            self.assertGreaterEqual(data["v3"]["ned"], data["zoo"]["ned"])

            lose = subprocess.run(
                [
                    sys.executable,
                    str(EVAL),
                    "--gt",
                    str(hold),
                    "--zoo-pred",
                    str(v3_pred),
                    "--v3-pred",
                    str(zoo_pred),
                    "--min-n",
                    "60",
                ],
                check=False,
                capture_output=True,
                text=True,
            )
            self.assertEqual(lose.returncode, 3)

    def test_chiyoda_preset_48x320(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "chiyoda"
            gen = subprocess.run(
                [
                    sys.executable,
                    str(MAKE),
                    "--preset",
                    "chiyoda",
                    "--n",
                    "12",
                    "--holdout-n",
                    "0",
                    "--out-dir",
                    str(out),
                    "--seed",
                    "3",
                ],
                check=False,
                capture_output=True,
                text=True,
            )
            self.assertEqual(gen.returncode, 0, gen.stderr)
            gt = (out / "gt.tsv").read_text(encoding="utf-8")
            self.assertIn("千代田", gt)

    def test_synth_rec_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            png = Path(tmp) / "line.png"
            r = subprocess.run(
                [
                    sys.executable,
                    str(SYNTH),
                    "--text",
                    "ラ・セゾン　３０５",
                    "--out",
                    str(png),
                    "--style",
                    "thermal",
                    "--seed",
                    "1",
                ],
                check=False,
                capture_output=True,
                text=True,
            )
            self.assertEqual(r.returncode, 0, r.stderr)
            from PIL import Image

            im = Image.open(png)
            im.load()
            self.assertEqual(im.size, (320, 48))
            im.close()

    def test_hef_eval_refuses_full_frame_ocr(self):
        with self.assertRaises(eval_hef_same_line.EvalError):
            eval_hef_same_line.assert_not_full_frame("/ocr")
        self.assertEqual(eval_hef_same_line.assert_not_full_frame("/rec"), "/rec")
        r = subprocess.run(
            [
                sys.executable,
                str(HEF_EVAL),
                "--gt",
                "/dev/null",
                "--rec-path",
                "/ocr",
                "--zoo-pred",
                "/dev/null",
                "--jp-pred",
                "/dev/null",
            ],
            check=False,
            capture_output=True,
            text=True,
        )
        self.assertEqual(r.returncode, 2)
        self.assertIn("/ocr", r.stderr)

    def test_same_line_tsv_compare(self):
        with tempfile.TemporaryDirectory() as tmp:
            gt = Path(tmp) / "gt.tsv"
            rows = [f"images/{i:03d}.png\t倉庫　{i:03d}" for i in range(60)]
            gt.write_text("\n".join(rows) + "\n", encoding="utf-8")
            jp = Path(tmp) / "jp.tsv"
            zoo = Path(tmp) / "zoo.tsv"
            jp.write_text("\n".join(rows) + "\n", encoding="utf-8")
            zoo.write_text(
                "\n".join(
                    f"images/{i:03d}.png\t倉庫" for i in range(60)
                )
                + "\n",
                encoding="utf-8",
            )
            r = subprocess.run(
                [
                    sys.executable,
                    str(HEF_EVAL),
                    "--gt",
                    str(gt),
                    "--zoo-pred",
                    str(zoo),
                    "--jp-pred",
                    str(jp),
                    "--min-n",
                    "60",
                ],
                check=False,
                capture_output=True,
                text=True,
            )
            self.assertEqual(r.returncode, 0, r.stderr)
            data = json.loads(r.stdout)
            self.assertTrue(data["no_det"])
            self.assertTrue(data["gates"]["all"])


class AliasUntouchedTests(unittest.TestCase):
    def test_zoo_ocr_rec_not_retargeted(self):
        sys.path.insert(0, str(ROOT / "Kyat_me" / "hailo-server"))
        from hailo_inference.aliases import MODEL_ALIASES

        self.assertEqual(MODEL_ALIASES["ocr_rec"], "paddle_ocr_v5_mobile_recognition")
        self.assertEqual(
            MODEL_ALIASES["ocr_rec_jp"], "paddle_ocr_v5_mobile_recognition_jp"
        )


if __name__ == "__main__":
    unittest.main()
