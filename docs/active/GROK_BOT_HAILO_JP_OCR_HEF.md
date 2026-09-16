# Hailo JP OCR HEF — active brief

Canonical copy lives next to hailo-server:

[`Kyat_me/hailo-server/docs/active/GROK_BOT_HAILO_JP_OCR_HEF.md`](../../Kyat_me/hailo-server/docs/active/GROK_BOT_HAILO_JP_OCR_HEF.md)

**Status:** v2 = synth OOD + Chiyoda only; thermal lines next.

Canary alias `ocr_rec_jp` → `paddle_ocr_v5_mobile_recognition_jp` (FT v2 HEF sha256 `83e63cd33c529966bc29fb2269b7a6ddd87ca33a1f235b94c0735400932666ad`). Chiyoda smoke OK. Real thermal-transfer LINE crops are not beaten yet. Do not replace the canary HEF until thermal v3 gates pass with numbers. Production `ocr_rec` (Zoo) is unchanged. Never judge by full-frame `/ocr`.
