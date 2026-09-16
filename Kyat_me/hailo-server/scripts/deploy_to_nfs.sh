#!/usr/bin/env bash
# Copy the Japanese OCR recognition canary HEF onto pironman NFS.
# Never overwrite production Zoo recognition
#   paddle_ocr_v5_mobile_recognition.hef  (alias ocr_rec).
# This installer is pinned to the live *v2* canary sha256/size.
# Do not point SRC at a thermal v3 HEF until gates 1–4 pass with numbers;
# a v3 file will fail the sha256 check on purpose.
set -euo pipefail

EXPECTED_SHA256="${EXPECTED_SHA256:-83e63cd33c529966bc29fb2269b7a6ddd87ca33a1f235b94c0735400932666ad}"
EXPECTED_SIZE="${EXPECTED_SIZE:-8451707}"
DEST_NAME="paddle_ocr_v5_mobile_recognition_jp.hef"
PRODUCTION_NAME="paddle_ocr_v5_mobile_recognition.hef"
NFS_DIR="${HAILO_MODELS_DIR:-/mnt/raid1/shared/hailo_data/models}"
DRY_RUN=0

usage() {
  cat <<'EOF'
Usage: deploy_to_nfs.sh [--dry-run] [SRC_HEF]

Copy the canary JP recognition HEF to:
  pironman:/mnt/raid1/shared/hailo_data/models/paddle_ocr_v5_mobile_recognition_jp.hef

Default SRC (on OVH host aung):
  ~/jp_ocr_hef/hef/ppocrv5_mobile_rec_jp_v2.hef

This script refuses to write paddle_ocr_v5_mobile_recognition.hef (ocr_rec).
EOF
}

SRC=""
for arg in "$@"; do
  case "$arg" in
    --dry-run) DRY_RUN=1 ;;
    -h|--help) usage; exit 0 ;;
    -*) echo "unknown flag: $arg" >&2; usage >&2; exit 1 ;;
    *) SRC="$arg" ;;
  esac
done

if [[ -z "$SRC" ]]; then
  if [[ -f "${HOME}/jp_ocr_hef/hef/ppocrv5_mobile_rec_jp_v2.hef" ]]; then
    SRC="${HOME}/jp_ocr_hef/hef/ppocrv5_mobile_rec_jp_v2.hef"
  elif [[ -f "ppocrv5_mobile_rec_jp_v2.hef" ]]; then
    SRC="ppocrv5_mobile_rec_jp_v2.hef"
  fi
fi

DEST="${NFS_DIR%/}/${DEST_NAME}"

if [[ "$(basename -- "$DEST")" == "$PRODUCTION_NAME" ]]; then
  echo "error: refusing to overwrite production ${PRODUCTION_NAME}" >&2
  exit 1
fi

verify_src() {
  local path="$1"
  local size sha
  size="$(wc -c < "$path" | tr -d ' ')"
  if [[ "$size" != "$EXPECTED_SIZE" ]]; then
    echo "error: size $size != expected $EXPECTED_SIZE" >&2
    exit 1
  fi
  if command -v sha256sum >/dev/null 2>&1; then
    sha="$(sha256sum "$path" | awk '{print $1}')"
  else
    sha="$(shasum -a 256 "$path" | awk '{print $1}')"
  fi
  if [[ "$sha" != "$EXPECTED_SHA256" ]]; then
    echo "error: sha256 $sha != expected $EXPECTED_SHA256" >&2
    exit 1
  fi
  echo "verified $path ($size bytes, sha256 $sha)"
}

echo "canary dest: $DEST"
echo "production ${PRODUCTION_NAME} will not be touched"

if [[ "$DRY_RUN" -eq 1 ]]; then
  echo "dry-run: would copy SRC -> $DEST after sha256/size check"
  if [[ -n "$SRC" && -f "$SRC" ]]; then
    verify_src "$SRC"
  else
    echo "dry-run: SRC not present here (expected on aung or a local copy)"
  fi
  exit 0
fi

if [[ -z "$SRC" || ! -f "$SRC" ]]; then
  cat >&2 <<EOF
error: SRC HEF not found.
Place the compiled file then retry, for example from aung:

  scp ~/jp_ocr_hef/hef/ppocrv5_mobile_rec_jp_v2.hef \\
    pironman:${NFS_DIR}/${DEST_NAME}

Then on pironman:

  sha256sum ${NFS_DIR}/${DEST_NAME}
  # expect ${EXPECTED_SHA256}
  # size ${EXPECTED_SIZE}

Do not copy over ${PRODUCTION_NAME}.
EOF
  exit 2
fi

verify_src "$SRC"

if [[ ! -d "$NFS_DIR" ]]; then
  echo "error: NFS models dir not mounted: $NFS_DIR" >&2
  echo "Copy from a host that can reach pironman; this environment does not require NFS." >&2
  exit 2
fi

tmp="${DEST}.tmp.$$"
cp -f "$SRC" "$tmp"
mv -f "$tmp" "$DEST"
chmod 644 "$DEST"
verify_src "$DEST"
echo "installed $DEST"
echo "alias: ocr_rec_jp -> ${DEST_NAME%.hef}"
echo "ocr_rec / ${PRODUCTION_NAME} unchanged"
