#!/usr/bin/env bash
# Download the submitted model weight file to model/.
#
# Contract with the ADTC evaluator:
#   - idempotent: safe to run repeatedly, re-downloads nothing already valid
#   - no credentials: fetches from a public URL
#   - output path matches `_runtime.model_path` in metadata.json exactly
#
# Verifies SHA-256 before accepting the file, so a truncated or mirror-swapped
# download fails here rather than surfacing as a mysterious profiler error.

set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODEL_DIR="$HERE/model"
MODEL_NAME="Qwen2.5-1.5B-Instruct-Q4_K_S.gguf"
MODEL_FILE="$MODEL_DIR/$MODEL_NAME"
MODEL_SHA256="cd382e90a417faa648ea012ebae8b97f94b3836be02947b0522886339ad1e1d7"

# Every URL here must serve the exact file the checksum above describes. Two
# different publishers' "Q4_K_M" builds of the same model are NOT byte-identical
# — they differ in importance matrix and GGUF metadata — so a mirror is only
# valid if it is a re-upload of this same file, not another repo's quantization.
MODEL_URLS=(
  "https://huggingface.co/bartowski/Qwen2.5-1.5B-Instruct-GGUF/resolve/main/Qwen2.5-1.5B-Instruct-Q4_K_S.gguf"
)

sha256_of() {
  if command -v sha256sum > /dev/null 2>&1; then
    sha256sum "$1" | cut -d' ' -f1
  elif command -v shasum > /dev/null 2>&1; then
    shasum -a 256 "$1" | cut -d' ' -f1
  else
    echo "error: no sha256sum or shasum available" >&2
    return 1
  fi
}

mkdir -p "$MODEL_DIR"

if [[ -f "$MODEL_FILE" ]]; then
  echo "model already present at $MODEL_FILE — verifying…"
  if [[ "$(sha256_of "$MODEL_FILE")" == "$MODEL_SHA256" ]]; then
    echo "checksum ok, nothing to do"
    exit 0
  fi
  echo "checksum mismatch — refetching" >&2
  rm -f "$MODEL_FILE"
fi

if command -v curl > /dev/null 2>&1; then
  fetch() { curl -L --fail --retry 3 --retry-delay 2 -C - --progress-bar -o "$2" "$1"; }
elif command -v wget > /dev/null 2>&1; then
  fetch() { wget --tries=3 --continue --show-progress -O "$2" "$1"; }
else
  echo "error: neither curl nor wget found" >&2
  exit 1
fi

for url in "${MODEL_URLS[@]}"; do
  echo "downloading $url"
  echo "  → $MODEL_FILE (~897 MB)"
  # Partial file kept between attempts so -C -/--continue can resume it.
  if ! fetch "$url" "$MODEL_FILE.partial"; then
    echo "  download failed, trying next source" >&2
    continue
  fi
  got="$(sha256_of "$MODEL_FILE.partial")"
  if [[ "$got" != "$MODEL_SHA256" ]]; then
    echo "  checksum mismatch (got $got), trying next source" >&2
    rm -f "$MODEL_FILE.partial"
    continue
  fi
  mv "$MODEL_FILE.partial" "$MODEL_FILE"
  echo "done: $MODEL_FILE"
  exit 0
done

echo "error: could not download a valid model from any source" >&2
exit 1
