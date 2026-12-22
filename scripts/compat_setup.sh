#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2026 muskec06
# Test bed for the pack compatibility scan: ComfyUI at the commit of
# scripts/comfy_setup.sh and the 30 packs of bench/compat_packs.txt in .compat/, with their own
# venv (CPU torch). Each pack's requirements are installed on their own; a pack whose
# requirements fail is still cloned and noted in .compat/install.txt (the scan reports it).
# Packs' install.py scripts are not run (ComfyUI-Manager would run them).
# Usage: bash scripts/compat_setup.sh          (idempotent)
#        bash scripts/compat_setup.sh others   also the pyisolate and V4 checkouts:
#          .compat/pyiso/ComfyUI (scripts/pyiso_setup.sh's commit) and .compat/v4/ComfyUI
#          (scripts/compare_setup.sh's V4_SHA), each with its own venv and the same packs' requirements.
#          The folders must be named ComfyUI: pyisolate finds the ComfyUI root by that name.
set -euo pipefail
cd "$(dirname "$0")/.."
dest=.compat
index="${COMFY_TORCH_INDEX:-https://download.pytorch.org/whl/cpu}"
comfy_sha=$(sed -n 's/^  "ComfyUI \([0-9a-f]*\) .*/\1/p' scripts/comfy_setup.sh)

fetch() {  # dir sha url
  if [ "$(git -C "$1" rev-parse HEAD 2>/dev/null || true)" != "$2" ]; then
    rm -rf "$1" && mkdir -p "$1"
    git -C "$1" init -q
    git -C "$1" fetch -q --depth 1 "$3" "$2"
    git -C "$1" checkout -q FETCH_HEAD
    # packs that use git submodules (none of the 30 at the time of pinning needs them to import)
    git -C "$1" submodule -q update --init --depth 1 2>/dev/null || true
  fi
}

mkdir -p "$dest"
fetch "$dest/ComfyUI" "$comfy_sha" https://github.com/comfyanonymous/ComfyUI.git
echo "compat_setup: ComfyUI @ ${comfy_sha:0:10}"
mkdir -p "$dest/packs"
grep -v '^#' bench/compat_packs.txt | while read -r rank id _ url sha; do
  fetch "$dest/packs/$id" "$sha" "$url"
  echo "compat_setup: $rank $id @ ${sha:0:10}"
done

setup_env() {  # comfy_dir venv_dir report [extra packages]
  local comfy=$1 venv=$2 report=$3; shift 3
  [ -x "$venv/bin/python" ] || uv venv -q --python 3.13 "$venv"
  local py="$venv/bin/python"
  install() { uv pip install -q --python "$py" "$@"; }
  install torch torchvision torchaudio --index-url "$index"
  install -r "$comfy/requirements.txt" "$@"
  : > "$report"
  for pack in "$dest"/packs/*/; do
    id=$(basename "$pack")
    if [ -f "$pack/requirements.txt" ]; then
      # torch stays the CPU build: requirements that pin another torch are installed without it
      if out=$(install -r "$pack/requirements.txt" --index-strategy unsafe-best-match \
          --extra-index-url "$index" 2>&1); then
        echo "$id ok" >> "$report"
      else
        echo "$id failed: $(echo "$out" | grep -v '^\s*$' | tail -n 3 | tr '\n' ' ' | cut -c1-400)" >> "$report"
      fi
    else
      echo "$id ok (no requirements.txt)" >> "$report"
    fi
  done
  echo "compat_setup: OK $comfy ($(grep -c ' ok' "$report") packs installed, $(grep -c ' failed' "$report") failed; $report)"
}

setup_env "$dest/ComfyUI" "$dest/venv" "$dest/install.txt" -e . -e adapters/comfyui
if [ "${1:-}" = others ]; then
  pyiso_sha=$(sed -n 's/^  "ComfyUI \([0-9a-f]*\) .*/\1/p' scripts/pyiso_setup.sh)
  v4_sha=$(sed -n 's/^V4_SHA=\([0-9a-f]*\).*/\1/p' scripts/compare_setup.sh)
  fetch "$dest/pyiso/ComfyUI" "$pyiso_sha" https://github.com/Comfy-Org/ComfyUI.git
  bash scripts/pyiso_cpu_patch.sh "$dest/pyiso/ComfyUI"  # as in scripts/pyiso_setup.sh
  echo "compat_setup: ComfyUI (pyisolate-support) @ ${pyiso_sha:0:10}"
  fetch "$dest/v4/ComfyUI" "$v4_sha" https://github.com/Comfy-Org/ComfyUI.git
  echo "compat_setup: ComfyUI (V4 PR #17647) @ ${v4_sha:0:10}"
  command -v bwrap >/dev/null || { apt-get install -y -q bubblewrap >/dev/null 2>&1 || sudo apt-get install -y -q bubblewrap; }
  setup_env "$dest/pyiso/ComfyUI" "$dest/pyiso/venv" "$dest/install-pyiso.txt"
  setup_env "$dest/v4/ComfyUI" "$dest/v4/venv" "$dest/install-v4.txt"
fi
