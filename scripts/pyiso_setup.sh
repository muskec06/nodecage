#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2026 muskec06
# Test bed for the pyisolate comparison: ComfyUI's pyisolate-support branch at a
# pinned commit (it pins pyisolate itself), the same three packs at the same commits as
# scripts/comfy_setup.sh, and bubblewrap. Everything lives in .pyiso/; nodecage's own
# dependencies are untouched. All three modes (in-process, nodecage, pyisolate) run on this
# ComfyUI so the comparison shares one ComfyUI version.
# Usage: bash scripts/pyiso_setup.sh                 (own venv, CPU torch)
#        COMFY_PY=python bash scripts/pyiso_setup.sh  (e.g. Colab: that interpreter and its torch)
set -euo pipefail
cd "$(dirname "$0")/.."
dest=.pyiso
index="${COMFY_TORCH_INDEX:-https://download.pytorch.org/whl/cpu}"
pins=(
  "ComfyUI 61dbc1aeb7b69a0ee41521d56f36cedd573291f4 https://github.com/Comfy-Org/ComfyUI.git"
  "custom_nodes/ComfyUI-KJNodes a0fc6e47bdb6dd7419fcee52f711b378f67142d4 https://github.com/kijai/ComfyUI-KJNodes.git"
  "custom_nodes/ComfyUI-VideoHelperSuite 775ae691ecbab6a6d09a2c186f95d130cf8a10d3 https://github.com/Kosinkadink/ComfyUI-VideoHelperSuite.git"
  "custom_nodes/comfyui_controlnet_aux c2655d2970d810d8a3d71deed204cdf416b66132 https://github.com/Fannovel16/comfyui_controlnet_aux.git"
)
mkdir -p "$dest"
for pin in "${pins[@]}"; do
  read -r name sha url <<<"$pin"
  dir="$dest/ComfyUI/${name#ComfyUI}"
  [ "$name" = ComfyUI ] && dir="$dest/ComfyUI"
  if [ "$(git -C "$dir" rev-parse HEAD 2>/dev/null || true)" != "$sha" ]; then
    mkdir -p "$dir"
    git -C "$dir" init -q
    git -C "$dir" fetch -q --depth 1 "$url" "$sha"
    git -C "$dir" checkout -q FETCH_HEAD
  fi
  echo "pyiso_setup: $name @ ${sha:0:10}"
done
# CPU-only test patches (no-ops on GPU): scripts/pyiso_cpu_patch.sh
bash scripts/pyiso_cpu_patch.sh "$dest/ComfyUI"
# The probe pack (bench/probe_pack) sits next to the three packs.
mkdir -p "$dest/ComfyUI/custom_nodes/nodecage_probe"
cp bench/probe_pack/__init__.py bench/probe_pack/pyproject.toml "$dest/ComfyUI/custom_nodes/nodecage_probe/"
# Opt the packs in to pyisolate: it isolates only packs whose pyproject.toml has a
# [tool.comfy.isolation] table (none of the three ships one). pyisolate also expects packs
# inside the ComfyUI checkout's custom_nodes (it derives the ComfyUI root from the path).
for pack in "$dest"/ComfyUI/custom_nodes/*/; do
  [ "$(basename "$pack")" = __pycache__ ] && continue
  grep -q '^\[tool.comfy.isolation\]' "$pack/pyproject.toml" ||
    printf '\n[tool.comfy.isolation]\ncan_isolate = true\nshare_torch = true\n' >>"$pack/pyproject.toml"
done
if ! command -v bwrap >/dev/null; then
  if [ "$(id -u)" = 0 ]; then apt-get install -y -q bubblewrap >/dev/null || { apt-get update -q >/dev/null; apt-get install -y -q bubblewrap >/dev/null; }
  else sudo apt-get install -y -q bubblewrap >/dev/null; fi
fi
command -v uv >/dev/null || pip install -q uv
if [ -n "${COMFY_PY:-}" ]; then
  py="$COMFY_PY"
  install() { "$py" -m pip install -q "$@"; }
else
  [ -x "$dest/venv/bin/python" ] || uv venv -q --python 3.13 "$dest/venv"
  py="$dest/venv/bin/python"
  install() { uv pip install -q --python "$py" "$@"; }
  install torch torchvision torchaudio --index-url "$index"
fi
install -r "$dest/ComfyUI/requirements.txt"
for pack in "$dest"/ComfyUI/custom_nodes/*/; do
  if [ -f "$pack/requirements.txt" ]; then install -r "$pack/requirements.txt"; fi
done
install -e . -e adapters/comfyui pytest
echo "pyiso_setup: OK ($("$py" -c 'import torch, pyisolate; print("torch", torch.__version__, "pyisolate", pyisolate.__version__)'), $(bwrap --version))"
