#!/usr/bin/env bash
# Download the retrieval encoder used by the Doculo application.
#
# Kept separate from download_model.sh on purpose: that script must fetch
# exactly the one weight file the ADTC profiler scores, and nothing else. This
# 36 MB encoder is an application dependency, not part of the submitted model.

set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODEL_DIR="$HERE/model"
MODEL_NAME="bge-small-en-v1.5-q8_0.gguf"
MODEL_FILE="$MODEL_DIR/$MODEL_NAME"
MODEL_SHA256="ec38e8da142596baa913124ae50550de284b6916bf59577ef2f0cb9660c2f514"
MODEL_URL="https://huggingface.co/CompendiumLabs/bge-small-en-v1.5-gguf/resolve/main/bge-small-en-v1.5-q8_0.gguf"

sha256_of() {
  if command -v sha256sum > /dev/null 2>&1; then
    sha256sum "$1" | cut -d' ' -f1
  else
    shasum -a 256 "$1" | cut -d' ' -f1
  fi
}

mkdir -p "$MODEL_DIR"

if [[ -f "$MODEL_FILE" ]] && [[ "$(sha256_of "$MODEL_FILE")" == "$MODEL_SHA256" ]]; then
  echo "embedding model already present and verified — nothing to do"
  exit 0
fi

echo "downloading $MODEL_URL → $MODEL_FILE (~36 MB)…"
curl -L --fail --retry 3 --retry-delay 2 --progress-bar -o "$MODEL_FILE.partial" "$MODEL_URL"

got="$(sha256_of "$MODEL_FILE.partial")"
if [[ "$got" != "$MODEL_SHA256" ]]; then
  echo "error: checksum mismatch (got $got, expected $MODEL_SHA256)" >&2
  rm -f "$MODEL_FILE.partial"
  exit 1
fi

mv "$MODEL_FILE.partial" "$MODEL_FILE"
echo "done: $MODEL_FILE"
