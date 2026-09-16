#!/usr/bin/env python3
"""Fine-tune PP-OCRv5 mobile rec for thermal v3 (charset 18385).

Does not touch Zoo ``ocr_rec``. Does not kill MLX :9801. Requires
``--i-know-2b-is-idle`` before any real train process is started.

This script writes a v3 overlay YAML and optionally execs PaddleOCR
``tools/train.py`` when that tree is present (Mac). Cloud CI only uses
``--dry-run``.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from charset import HEAD_SIZE, assert_head_size_18385
from mlx_guard import IDLE_FLAG, MLX_PORT, MlxGuardError, assert_safe_to_train

V3_NAME = "ppocrv5_mobile_rec_jp_v3"


class TrainRecError(RuntimeError):
    pass


def paddle_train_cmd(
    *,
    paddle_root: Path,
    config_out: Path,
    pretrained: str | None,
    dict_path: Path,
    train_list: Path,
    eval_list: Path,
    save_dir: Path,
    epoch_num: int,
) -> list[str]:
    train_py = paddle_root / "tools" / "train.py"
    base_yaml = (
        paddle_root
        / "configs"
        / "rec"
        / "PP-OCRv5"
        / "PP-OCRv5_mobile_rec.yml"
    )
    overrides = [
        f"Global.save_model_dir={save_dir}",
        f"Global.character_dict_path={dict_path}",
        "Global.use_space_char=True",
        f"Global.epoch_num={epoch_num}",
        f"Train.dataset.label_file_list=[{train_list}]",
        f"Train.dataset.data_dir={train_list.parent}",
        f"Eval.dataset.label_file_list=[{eval_list}]",
        f"Eval.dataset.data_dir={eval_list.parent}",
        "Global.cal_metric_during_train=True",
    ]
    if pretrained:
        overrides.append(f"Global.pretrained_model={pretrained}")
    cmd = [sys.executable, str(train_py), "-c", str(base_yaml), "-o", *overrides]
    config_out.write_text(
        json.dumps(
            {
                "variant": "v3",
                "charset_head": HEAD_SIZE,
                "do_not_strip_u3000": True,
                "never_kill_mlx_port": MLX_PORT,
                "idle_flag": IDLE_FLAG,
                "cmd": cmd,
                "base_yaml": str(base_yaml),
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return cmd


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        IDLE_FLAG,
        dest="i_know_2b_is_idle",
        action="store_true",
        help="Required for --train. Does not kill MLX :9801.",
    )
    p.add_argument(
        "--train",
        action="store_true",
        help="Actually launch PaddleOCR train (Mac). Default is dry-run.",
    )
    p.add_argument("--dry-run", action="store_true", default=True)
    p.add_argument("--paddle-root", default=os.environ.get("PADDLEOCR_ROOT", ""))
    p.add_argument("--pretrained", default=None, help="v2 rec checkpoint (optional)")
    p.add_argument("--train-list", required=True, help="Paddle rec label list (path\\ttext)")
    p.add_argument("--eval-list", required=True)
    p.add_argument("--charset", default=str(HERE / "lexicon" / "ppocrv5_dict.txt"))
    p.add_argument("--save-dir", default=str(Path.home() / "jp_ocr_hef" / "train" / V3_NAME))
    p.add_argument("--epoch-num", type=int, default=20)
    p.add_argument("--out-plan", default="")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        charset = assert_head_size_18385(args.charset)
        if charset[1] != "\u3000":
            raise TrainRecError("CTC index 1 must be U+3000 (dict first line)")
        paddle_root = Path(args.paddle_root) if args.paddle_root else None
        plan_path = Path(args.out_plan) if args.out_plan else Path(args.save_dir) / "v3_train_plan.json"
        plan_path.parent.mkdir(parents=True, exist_ok=True)
        dummy_root = paddle_root if paddle_root is not None else Path("/opt/PaddleOCR")
        cmd = paddle_train_cmd(
            paddle_root=dummy_root,
            config_out=plan_path,
            pretrained=args.pretrained,
            dict_path=Path(args.charset),
            train_list=Path(args.train_list),
            eval_list=Path(args.eval_list),
            save_dir=Path(args.save_dir),
            epoch_num=args.epoch_num,
        )
        print(json.dumps({"dry_run": not args.train, "cmd": cmd, "head": HEAD_SIZE}, ensure_ascii=False))
        if not args.train:
            return 0
        assert_safe_to_train(i_know_2b_is_idle=args.i_know_2b_is_idle)
        if paddle_root is None or not (paddle_root / "tools" / "train.py").is_file():
            raise TrainRecError(
                "PaddleOCR tools/train.py not found. Run train_rec on the Mac "
                "with --paddle-root pointing at the PaddleOCR checkout."
            )
        # Never pass a kill helper. Direct train only.
        env = os.environ.copy()
        env.pop("JP_OCR_KILL_MLX", None)
        proc = subprocess.run(cmd, check=False, env=env)
        return proc.returncode
    except (TrainRecError, MlxGuardError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
