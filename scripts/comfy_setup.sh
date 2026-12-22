#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2026 muskec06
# Test bed for the ComfyUI adapter: a pinned ComfyUI and the three target custom node packs
# in .comfy/, with their own venv (CPU torch). Not a dependency of nodecage itself.
# Usage: bash scripts/comfy_setup.sh            (idempotent; COMFY_TORCH_INDEX=... to override)
#        COMFY_PY=python bash scripts/comfy_setup.sh   use that interpreter and its own torch
#                                                      (e.g. Colab's CUDA torch), no venv
set -euo pipefail
cd "$(dirname "$0")/.."
dest=.comfy
index="${COMFY_TORCH_INDEX:-https://download.pytorch.org/whl/cpu}"
# name  commit  repository   (pinned: re-pin deliberately, outputs are compared against golden files)
pins=(
  "ComfyUI 237920dcce5b5c100e91789f9058c486ceeb60cc https://github.com/comfyanonymous/ComfyUI.git"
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
  echo "comfy_setup: $name @ ${sha:0:10}"
done
if [ -n "${COMFY_PY:-}" ]; then
  py="$COMFY_PY"
  install() { "$py" -m pip install -q "$@"; }
else
  [ -x "$dest/venv/bin/python" ] || uv venv -q --python 3.13 "$dest/venv"
  py="$dest/venv/bin/python"
  install() { uv pip install -q --python "$py" "$@"; }
  install torch torchvision --index-url "$index"
fi
install -r "$dest/ComfyUI/requirements.txt"
for pack in "$dest"/ComfyUI/custom_nodes/*/; do
  if [ -f "$pack/requirements.txt" ]; then install -r "$pack/requirements.txt"; fi
done
install -e . -e adapters/comfyui pytest
echo "comfy_setup: OK ($("$py" -c 'import torch; print("torch", torch.__version__)'))"
