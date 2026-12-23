#!/usr/bin/env bash
# Downloads the pretrained models Deskscope uses into this folder and checks
# each file's SHA-256. Models are not committed to the repository; see
# README.md here for where each one comes from and its licence.
#
# Usage: models/download_models.sh
set -euo pipefail
cd "$(dirname "$0")"

sha256() {
  if command -v sha256sum >/dev/null; then sha256sum "$1" | cut -d' ' -f1
  else shasum -a 256 "$1" | cut -d' ' -f1; fi
}

# fetch <file name> <url> <expected sha-256>
fetch() {
  local name=$1 url=$2 expected=$3
  if [[ -f $name && $(sha256 "$name") == "$expected" ]]; then
    echo "$name: already here"
    return
  fi
  echo "$name: downloading"
  curl -fL --retry 3 --progress-bar -o "$name.part" "$url"
  local actual
  actual=$(sha256 "$name.part")
  if [[ $actual != "$expected" ]]; then
    rm -f "$name.part"
    echo "$name: checksum mismatch (expected $expected, got $actual)" >&2
    exit 1
  fi
  mv "$name.part" "$name"
  echo "$name: ok"
}

# Depth Anything V2 Small, half precision, pinned to one revision of the
# onnx-community export (Apache-2.0).
fetch depth_anything_v2_small_fp16.onnx \
  "https://huggingface.co/onnx-community/depth-anything-v2-small/resolve/4472b7362082ad9968fee890ca0f1e5aca36b93d/onnx/model_fp16.onnx" \
  2df6223f206b5164e21f664ace61dabeb9bb6a49b8b5a3e00510b4807d0f5b04
