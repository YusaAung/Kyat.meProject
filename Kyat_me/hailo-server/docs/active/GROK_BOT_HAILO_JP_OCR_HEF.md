# Hailo JP OCR HEF — active brief

Canary Japanese recognition. **Do not touch production `ocr_rec`.**

## Status

- HEF compiled on OVH **aung** with **NHWC** calib `(N, 48, 320, 3)`.
- File: `~/jp_ocr_hef/hef/ppocrv5_mobile_rec_jp_v2.hef`
- **8451707** bytes
- sha256 `83e63cd33c529966bc29fb2269b7a6ddd87ca33a1f235b94c0735400932666ad`
- NFS name: `paddle_ocr_v5_mobile_recognition_jp.hef`
- Code alias: `"ocr_rec_jp": "paddle_ocr_v5_mobile_recognition_jp"`
- Zoo `"ocr_rec"` → `paddle_ocr_v5_mobile_recognition` **unchanged**

## Constraints

| Forbidden | Why |
| --- | --- |
| Overwrite `ocr_rec` | Production Zoo rec |
| DFC 5.x | Hailo-10 toolchain |
| hailo10 / hailo10h / hailo8l | hailo8-only canary |
| NCHW calib | Breaks optimize; use NHWC |

## NFS (parent copies binary; this tree is code+docs)

```text
pironman:/mnt/raid1/shared/hailo_data/models/paddle_ocr_v5_mobile_recognition_jp.hef
```

```bash
scp ~/jp_ocr_hef/hef/ppocrv5_mobile_rec_jp_v2.hef \
  pironman:/mnt/raid1/shared/hailo_data/models/paddle_ocr_v5_mobile_recognition_jp.hef

# on pironman
Kyat_me/hailo-server/scripts/deploy_to_nfs.sh --dry-run
# then real copy when NFS is mounted and SRC is local
```

## Opt-in

- Inference: request model `ocr_rec_jp`
- delivery-nav: `HAILO_OCR_REC_MODEL=ocr_rec_jp` (default remains `ocr_rec`)

## Detail

`Kyat_me/hailo-server/scripts/jp_ocr_hef/canary_ocr_rec_jp.md`
