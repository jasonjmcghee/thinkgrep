#!/usr/bin/env bash
set -euo pipefail

MODEL_ID="sentence-transformers/all-MiniLM-L6-v2"
MODEL_URL_BASE="https://huggingface.co/${MODEL_ID}/resolve/main"
MODEL_DIR="${THINKGREP_MODEL_DIR:-$HOME/.thinkgrep/models/all-MiniLM-L6-v2}"

download_if_missing() {
  local rel_path="$1"
  local dest_path="$MODEL_DIR/$rel_path"
  local url="$MODEL_URL_BASE/$rel_path"

  mkdir -p "$(dirname "$dest_path")"
  if [[ -s "$dest_path" ]]; then
    echo "ok: $dest_path"
    return 0
  fi

  local tmp_path
  tmp_path="$(mktemp "${dest_path}.tmp.XXXXXX")"
  echo "download: $url"
  curl -fL --retry 4 --retry-delay 2 --connect-timeout 15 "$url" -o "$tmp_path"
  mv "$tmp_path" "$dest_path"
  echo "saved: $dest_path"
}

echo "model dir: $MODEL_DIR"
download_if_missing "onnx/model.onnx"
download_if_missing "tokenizer.json"

cat <<EOF
setup complete.

tg will use this directory automatically:
  $MODEL_DIR

optional override:
  export TG_MODEL_DIR=/path/to/model-dir
EOF
