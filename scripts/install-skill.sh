#!/usr/bin/env bash
set -euo pipefail

REPO="${THINKGREP_REPO:-jasonjmcghee/thinkgrep}"
REF="${THINKGREP_REF:-main}"
SKILL_SUBPATH="${THINKGREP_SKILL_SUBPATH:-skills/thinkgrep-memory}"
DEST="${THINKGREP_SKILL_DEST:-.agents/thinkgrep-memory}"
RUN_BOOTSTRAP="${THINKGREP_RUN_BOOTSTRAP:-1}"
TG_INSTALL_ROOT="${THINKGREP_INSTALL_ROOT:-$HOME/.local}"
TG_BIN_PATH="${TG_INSTALL_ROOT}/bin/tg"
TG_GIT_URL="${THINKGREP_GIT_URL:-https://github.com/${REPO}.git}"

need_cmd() {
  command -v "$1" >/dev/null 2>&1 || {
    echo "error: required command not found: $1" >&2
    exit 1
  }
}

need_cmd curl
need_cmd tar
need_cmd rsync

ensure_cargo() {
  if command -v cargo >/dev/null 2>&1; then
    return 0
  fi

  if [[ -f "$HOME/.cargo/env" ]]; then
    # shellcheck disable=SC1090
    source "$HOME/.cargo/env"
  fi
  if command -v cargo >/dev/null 2>&1; then
    return 0
  fi

  echo "installing rust toolchain (cargo) via rustup"
  curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal
  # shellcheck disable=SC1090
  source "$HOME/.cargo/env"
}

ensure_tg() {
  export PATH="${TG_INSTALL_ROOT}/bin:$HOME/.cargo/bin:$PATH"
  if command -v tg >/dev/null 2>&1; then
    echo "ok: $(command -v tg)"
    return 0
  fi

  ensure_cargo
  mkdir -p "${TG_INSTALL_ROOT}/bin"
  echo "installing tg from ${TG_GIT_URL}#${REF}"
  cargo install \
    --git "${TG_GIT_URL}" \
    --branch "${REF}" \
    --root "${TG_INSTALL_ROOT}" \
    --force

  export PATH="${TG_INSTALL_ROOT}/bin:$HOME/.cargo/bin:$PATH"
  hash -r
  if command -v tg >/dev/null 2>&1; then
    echo "installed tg: $(command -v tg)"
    return 0
  fi
  if [[ -x "${TG_BIN_PATH}" ]]; then
    echo "installed tg: ${TG_BIN_PATH}"
    return 0
  fi

  echo "error: tg installation did not produce an executable" >&2
  exit 1
}

tmp_dir="$(mktemp -d /tmp/thinkgrep-skill.XXXXXX)"
trap 'rm -rf "$tmp_dir"' EXIT

archive="$tmp_dir/repo.tgz"
url="https://codeload.github.com/${REPO}/tar.gz/refs/heads/${REF}"

echo "downloading ${REPO}@${REF}"
curl -fsSL "$url" -o "$archive"
tar -xzf "$archive" -C "$tmp_dir"

src_dir="$(find "$tmp_dir" -type d -path "*/${SKILL_SUBPATH}" | head -n 1 || true)"
if [[ -z "$src_dir" || ! -d "$src_dir" ]]; then
  echo "error: skill path not found in archive: ${SKILL_SUBPATH}" >&2
  exit 1
fi

mkdir -p "$DEST"
rsync -a --delete "$src_dir"/ "$DEST"/
echo "installed skill to ${DEST}"

ensure_tg

if [[ "$RUN_BOOTSTRAP" == "1" ]]; then
  if [[ -x "$DEST/scripts/bootstrap.sh" ]]; then
    "$DEST/scripts/bootstrap.sh"
  else
    echo "warning: bootstrap script missing at $DEST/scripts/bootstrap.sh" >&2
  fi
fi

echo "done. restart Codex for this project if needed."
