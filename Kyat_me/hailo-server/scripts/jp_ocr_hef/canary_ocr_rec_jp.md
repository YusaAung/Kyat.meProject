# Canary: Japanese OCR recognition HEF (`ocr_rec_jp`)

Canary only. Production alias **`ocr_rec`** stays on Hailo Model Zoo recognition.
Do **not** overwrite `ocr_rec`, `paddle_ocr_v5_mobile_recognition.hef`, DFC 5.x, or hailo10.

**Status:** v2 = synth OOD + Chiyoda only; thermal lines next. Chiyoda smoke OK. Real thermal LINE crops are not beaten yet. Do not replace the live canary HEF until the gates below pass **with numbers**. Never judge by full-frame `/ocr`.

## Compile result (OVH host `aung`) — live v2

NHWC calibration fix applied. Optimize calib is **NHWC** `(N, 48, 320, 3)`. NCHW calib is forbidden.

| Field | Value |
| --- | --- |
| Host | `aung` (OVH) |
| Source path | `~/jp_ocr_hef/hef/ppocrv5_mobile_rec_jp_v2.hef` |
| Size | `8451707` bytes |
| sha256 | `83e63cd33c529966bc29fb2269b7a6ddd87ca33a1f235b94c0735400932666ad` |
| Target NFS filename | `paddle_ocr_v5_mobile_recognition_jp.hef` |
| hw_arch | **hailo8 only** |
| DFC | Hailo-8 DFC **3.x** — **DFC 5.x forbidden** (hailo10) |

Recompile v2 (if needed) with `scripts/jp_ocr_hef/compile_jp_ocr_rec.py`: hailo8-only, DFC not 5.x, NHWC calib. Output stem must not be the Zoo file.

## Inference alias (do not retarget Zoo)

In hailo inference `MODEL_ALIASES`:

```python
"ocr_rec": "paddle_ocr_v5_mobile_recognition",      # Zoo — unchanged
"ocr_rec_jp": "paddle_ocr_v5_mobile_recognition_jp",  # this canary (v2)
```

If `MODEL_ALIASES` already exists, add **only** `ocr_rec_jp`. Use `merge_canary_ocr_rec_jp(existing)` so `ocr_rec` is copied as-is.

## Thermal v3 (line CTC 48×320) — scripts, not a canary replace

Thermal-transfer LINE crops only (thin gray, low contrast, ラ・セゾン-style nakaguro, 3-digit rooms, katakana nouns, public toponyms + common nouns). PII-free. Charset **18385** (ppocrv5_dict 18383 including **U+3000** + ASCII space + CTC blank). Do not `str.strip()` dict lines.

### A. Synth (Mac)

```bash
cd Kyat_me/hailo-server/scripts/jp_ocr_hef
python3 make_diverse_synth.py --preset thermal --n 4000 --holdout-n 80 \
  --out-dir ~/jp_ocr_hef/data/thermal_v3 --seed 7
# flags (thermal defaults): --thin-gray --low-contrast --nakaguro --rooms-3digit \
#   --katakana-nouns --toponyms --common-nouns
python3 make_diverse_synth.py --preset chiyoda --n 32 --holdout-n 0 \
  --out-dir ~/jp_ocr_hef/data/chiyoda_smoke --seed 3
```

`synth_rec.py` renders one 48×320 crop. Lexicon is under `lexicon/` (no waybills, names, or street addresses).

### B. Train (Mac, charset 18385)

Never kill MLX `:9801`. Prototype 2-B must be idle.

```bash
python3 train_rec.py --i-know-2b-is-idle --dry-run \
  --charset lexicon/ppocrv5_dict.txt \
  --train-list ~/jp_ocr_hef/data/thermal_v3/train.tsv \
  --eval-list ~/jp_ocr_hef/data/thermal_v3/holdout/gt.tsv \
  --paddle-root /path/to/PaddleOCR \
  --pretrained /path/to/v2.pdparams \
  --save-dir ~/jp_ocr_hef/train/ppocrv5_mobile_rec_jp_v3

# real train (Mac GPU) — still will not pkill :9801
python3 train_rec.py --i-know-2b-is-idle --train \
  --charset lexicon/ppocrv5_dict.txt \
  --train-list ~/jp_ocr_hef/data/thermal_v3/train.tsv \
  --eval-list ~/jp_ocr_hef/data/thermal_v3/holdout/gt.tsv \
  --paddle-root /path/to/PaddleOCR \
  --pretrained /path/to/v2.pdparams
```

Export v3 ONNX with Paddle `tools/export_model.py` (rec 3×48×320). Do not strip U+3000.

### C. Eval ONNX (Mac) — required before DFC

Held-out **thermal** `gt.tsv` with **n≥60**. Zoo ONNX vs v3 ONNX. Exact + 1-NED (higher-is-better). **Not** full-frame `/ocr`.

```bash
python3 eval_rec_compare.py \
  --gt ~/jp_ocr_hef/data/thermal_v3/holdout/gt.tsv \
  --zoo-onnx /path/to/zoo_rec.onnx \
  --v3-onnx ~/jp_ocr_hef/onnx/ppocrv5_mobile_rec_jp_v3.onnx \
  --min-n 60 \
  --out ~/jp_ocr_hef/eval/thermal_v3_onnx.json
```

If onnxruntime is missing, pass `--zoo-pred` / `--v3-pred` TSV instead. Exit 0 only when gates `all` are true.

Chiyoda smoke (must stay unbroken vs v2/Zoo, not a thermal substitute):

```bash
python3 eval_rec_compare.py \
  --gt ~/jp_ocr_hef/data/chiyoda_smoke/gt.tsv \
  --zoo-onnx /path/to/zoo_rec.onnx \
  --v3-onnx ~/jp_ocr_hef/onnx/ppocrv5_mobile_rec_jp_v3.onnx \
  --min-n 8 \
  --out ~/jp_ocr_hef/eval/chiyoda_smoke.json
```

### D. DFC 3.33.1 on aung — only after C wins

No pickle. No DFC5. hailo8 NHWC calib from **line** crops (thermal holdout images are fine). Stage v3; do not write the live canary name.

```bash
# on aung, after thermal ONNX eval JSON shows gates.all == true
python3 compile_jp_ocr_rec.py --variant v3 --require-dfc-3.33.1 \
  --onnx ~/jp_ocr_hef/onnx/ppocrv5_mobile_rec_jp_v3.onnx \
  --calib-dir ~/jp_ocr_hef/data/thermal_v3/holdout/images \
  --out ~/jp_ocr_hef/hef/ppocrv5_mobile_rec_jp_v3.hef \
  --hw-arch hailo8
```

`--check-only --variant v3 --dfc-version 3.33.1` validates constraints without DFC.

### E. Optional same-line HEF compare (no det)

```bash
python3 eval_hef_same_line.py \
  --gt ~/jp_ocr_hef/data/thermal_v3/holdout/gt.tsv \
  --zoo-pred /tmp/zoo_line.tsv --jp-pred /tmp/jp_line.tsv \
  --out ~/jp_ocr_hef/eval/thermal_v3_hef.json

# or rec-only HTTP (refuses /ocr):
python3 eval_hef_same_line.py --gt ... --hailo-url http://127.0.0.1:PORT \
  --rec-path /rec --no-det --health
```

### F. Gates before canary replace

All four must pass **with numbers** recorded in `eval/*.json`. Until then, NFS canary stays v2 (`83e63cd3…666ad`). `deploy_to_nfs.sh` still verifies that v2 sha256/size and will **reject** a v3 binary.

| # | Gate | How |
| --- | --- | --- |
| 1 | Thermal held-out **n≥60**, v3 **exact≥Zoo** and **NED≥Zoo** | `eval_rec_compare.py` on thermal `holdout/gt.tsv` |
| 2 | Chiyoda smoke unbroken | `eval_rec_compare.py` on `chiyoda_smoke` (v3 must not lose to Zoo on those public toponyms) |
| 3 | Hailo same-line **jp≥Zoo** | `eval_hef_same_line.py` (no det, no `/ocr`) |
| 4 | Health **ocr_ready** | `GET /health` → `ocr_ready: true` (`eval_hef_same_line.py --health`) |

NED is **1 − levenshtein / max(len)** (higher is better), matching “NED≥Zoo”.

**After all four pass:** a human copies `ppocrv5_mobile_rec_jp_v3.hef` over the canary NFS name. This overlay will not do that. Do not overwrite Zoo `paddle_ocr_v5_mobile_recognition.hef`.

## Copy HEF to pironman NFS (v2 canary only)

LAN from a Mac may be down; copy from a host that can reach pironman (aung, or later LAN).

```bash
# On aung (or any box that has the 8_451_707-byte HEF):
scp ~/jp_ocr_hef/hef/ppocrv5_mobile_rec_jp_v2.hef \
  pironman:/mnt/raid1/shared/hailo_data/models/paddle_ocr_v5_mobile_recognition_jp.hef
```

On pironman:

```bash
cd /path/to/Kyat_me/hailo-server
# verify then install (script refuses Zoo filename)
HAILO_MODELS_DIR=/mnt/raid1/shared/hailo_data/models \
  scripts/deploy_to_nfs.sh ~/jp_ocr_hef/hef/ppocrv5_mobile_rec_jp_v2.hef

sha256sum /mnt/raid1/shared/hailo_data/models/paddle_ocr_v5_mobile_recognition_jp.hef
# 83e63cd33c529966bc29fb2269b7a6ddd87ca33a1f235b94c0735400932666ad

ls -l /mnt/raid1/shared/hailo_data/models/paddle_ocr_v5_mobile_recognition.hef
# must still be the Zoo HEF — do not replace
```

Dry-run without NFS:

```bash
scripts/deploy_to_nfs.sh --dry-run
```

## Canary runtime steps

1. Restart hailo inference so it loads `paddle_ocr_v5_mobile_recognition_jp.hef` for alias `ocr_rec_jp` only.
2. Keep default clients on **`ocr_rec`** (Zoo).
3. Opt in delivery-nav (or curl) with `HAILO_OCR_REC_MODEL=ocr_rec_jp` or `rec_model=ocr_rec_jp`.
4. Compare **line crops** (thermal + Chiyoda), not full-frame `/ocr`.
5. If canary is worse or the HEF fails to load, unset the opt-in. Do **not** remap `ocr_rec`.

## Forbidden

- Remapping `"ocr_rec"` to the JP stem
- Copying the JP HEF over `paddle_ocr_v5_mobile_recognition.hef`
- Replacing the live canary HEF before gates 1–4 have numbers
- Compiling this net with DFC 5.x or `hw_arch=hailo10` / `hailo10h` / `hailo8l`
- Passing NCHW tensors into `optimize()`
- Pickle calib
- Killing MLX `:9801`
- Real waybills / personal names / street addresses in synth
- Using full-frame `/ocr` as an HEF failure
