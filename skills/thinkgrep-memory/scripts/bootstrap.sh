#!/usr/bin/env bash
set -euo pipefail

MODEL_ID="sentence-transformers/all-MiniLM-L6-v2"
MODEL_URL_BASE="https://huggingface.co/${MODEL_ID}/resolve/main"
MODEL_DIR="${THINKGREP_MODEL_DIR:-$HOME/.thinkgrep/models/all-MiniLM-L6-v2}"
INSTALL_ROOT="${INSTALL_ROOT:-$HOME/.local}"
INSTALL_DIR="${INSTALL_DIR:-$INSTALL_ROOT/bin}"
TG_BIN="$INSTALL_DIR/tg"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Optional source install fallback (defaults to upstream repo)
THINKGREP_GIT_URL="${THINKGREP_GIT_URL:-https://github.com/jasonjmcghee/thinkgrep.git}"
THINKGREP_REF="${THINKGREP_REF:-main}"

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

install_tg() {
  mkdir -p "$INSTALL_DIR"

  if command -v tg >/dev/null 2>&1; then
    echo "ok: $(command -v tg)"
    return 0
  fi

  if [[ -x "$TG_BIN" ]]; then
    echo "ok: $TG_BIN"
    return 0
  fi

  if ! command -v cargo >/dev/null 2>&1; then
    echo "error: cargo is required to install tg from git" >&2
    exit 1
  fi
  echo "installing tg via cargo from $THINKGREP_GIT_URL#$THINKGREP_REF"
  cargo install \
    --git "$THINKGREP_GIT_URL" \
    --branch "$THINKGREP_REF" \
    --root "$INSTALL_ROOT" \
    --force
  echo "installed: $TG_BIN"
  return 0
}

install_helpers() {
  local helper
  for helper in mem mem-init; do
    local src="$SCRIPT_DIR/$helper"
    local dst="$INSTALL_DIR/$helper"
    if [[ ! -f "$src" ]]; then
      echo "warning: helper script missing: $src" >&2
      continue
    fi
    install -m 0755 "$src" "$dst"
    echo "installed: $dst"
  done
}

install_tg
install_helpers
download_if_missing "onnx/model.onnx"
download_if_missing "tokenizer.json"

echo
cat <<MSG
bootstrap complete.

Installed tg: $TG_BIN
Installed helpers: $INSTALL_DIR/mem, $INSTALL_DIR/mem-init
Model dir:    $MODEL_DIR

If needed, add to PATH:
  export PATH="$INSTALL_DIR:\$PATH"
MSG
