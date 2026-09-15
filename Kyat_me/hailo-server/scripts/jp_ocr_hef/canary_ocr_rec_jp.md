# Canary: Japanese OCR recognition HEF (`ocr_rec_jp`)

Canary only. Production alias **`ocr_rec`** stays on Hailo Model Zoo recognition.
Do **not** overwrite `ocr_rec`, `paddle_ocr_v5_mobile_recognition.hef`, DFC 5.x, or hailo10.

## Compile result (OVH host `aung`)

NHWC calibration fix applied. Optimize calib is **NHWC** `(N, 48, 320, 3)`. NCHW calib is forbidden.

| Field | Value |
| --- | --- |
| Host | `aung` (OVH) |
| Source path | `~/jp_ocr_hef/hef/ppocrv5_mobile_rec_jp_v2.hef` |
| Size | `8451707` bytes |
| sha256 | `83e63cd33c529966bc29fb2269b7a6ddd87ca33a1f235b94c0735400932666ad` |
| Target NFS filename | `paddle_ocr_v5_mobile_recognition_jp.hef` |
| hw_arch | **hailo8 only** |
| DFC | Hailo-8 DFC **3.x/4.x** — **DFC 5.x forbidden** (hailo10) |

Recompile (if needed) with `scripts/jp_ocr_hef/compile_jp_ocr_rec.py`: hailo8-only, DFC not 5.x, NHWC calib. Output stem must not be the Zoo file.

## Inference alias (do not retarget Zoo)

In hailo inference `MODEL_ALIASES`:

```python
"ocr_rec": "paddle_ocr_v5_mobile_recognition",      # Zoo — unchanged
"ocr_rec_jp": "paddle_ocr_v5_mobile_recognition_jp",  # this canary
```

If `MODEL_ALIASES` already exists, add **only** `ocr_rec_jp`. Use `merge_canary_ocr_rec_jp(existing)` so `ocr_rec` is copied as-is.

## Copy HEF to pironman NFS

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
4. Compare JP signage / address crops: canary vs Zoo `ocr_rec`.
5. If canary is worse or the HEF fails to load, unset the opt-in. Do **not** remap `ocr_rec`.

## Forbidden

- Remapping `"ocr_rec"` to the JP stem
- Copying the JP HEF over `paddle_ocr_v5_mobile_recognition.hef`
- Compiling this net with DFC 5.x or `hw_arch=hailo10` / `hailo10h` / `hailo8l`
- Passing NCHW tensors into `optimize()`
