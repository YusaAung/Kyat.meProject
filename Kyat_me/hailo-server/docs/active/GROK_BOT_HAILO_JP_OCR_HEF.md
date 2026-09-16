# Hailo JP OCR HEF — active brief

Canary Japanese recognition. **Do not touch production `ocr_rec`.** Never judge HEF quality by full-frame `/ocr`.

## Status

- **v2 = synth OOD + Chiyoda only; thermal lines next.**
- FT v2 canary HEF is live as `ocr_rec_jp` (sha256 `83e63cd33c529966bc29fb2269b7a6ddd87ca33a1f235b94c0735400932666ad`). Chiyoda smoke OK. Real thermal-transfer LINE crops are **not** beaten yet.
- Do **not** replace the NFS canary HEF until thermal v3 gates pass with numbers (see `scripts/jp_ocr_hef/canary_ocr_rec_jp.md`).
- File: `~/jp_ocr_hef/hef/ppocrv5_mobile_rec_jp_v2.hef` (**8451707** bytes)
- NFS name: `paddle_ocr_v5_mobile_recognition_jp.hef`
- Code alias: `"ocr_rec_jp": "paddle_ocr_v5_mobile_recognition_jp"`
- Zoo `"ocr_rec"` → `paddle_ocr_v5_mobile_recognition` **unchanged**
- Thermal v3 train/eval/compile is staged as `paddle_ocr_v5_mobile_recognition_jp_v3` (not canary, not Zoo)

## Constraints

| Forbidden | Why |
| --- | --- |
| Overwrite `ocr_rec` | Production Zoo rec |
| Overwrite canary HEF before gates | v2 still the live canary |
| DFC 5.x | Hailo-10 toolchain |
| hailo10 / hailo10h / hailo8l | hailo8-only canary |
| NCHW calib | Breaks optimize; use NHWC |
| pickle calib | Use RGB line-crop dir, NHWC |
| Full-frame `/ocr` as HEF fail | Line CTC 48×320 only |
| Real waybills / names / addresses | PII; public toponyms + common nouns only |
| Kill MLX `:9801` | Prototype 2-B |

## NFS (parent copies binary; this tree is code+docs)

```text
pironman:/mnt/raid1/shared/hailo_data/models/paddle_ocr_v5_mobile_recognition_jp.hef
```

Do not copy a v3 HEF onto that name until gates pass.

## Opt-in

- Inference: request model `ocr_rec_jp`
- delivery-nav: `HAILO_OCR_REC_MODEL=ocr_rec_jp` (default remains `ocr_rec`)

## Detail

`Kyat_me/hailo-server/scripts/jp_ocr_hef/canary_ocr_rec_jp.md`
