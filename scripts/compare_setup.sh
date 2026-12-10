#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2026 muskec06
# Test bed for the neutral comparison (docs/compare/README.md):
#   .pyiso/  ComfyUI's pyisolate-support branch + pyisolate (scripts/pyiso_setup.sh): modes
#            inprocess, nodecage, pyisolate, pyisolate-nosandbox
#   .v4/     ComfyUI pull request #17647 (V4 node API with pack isolation) at a pinned commit,
#            the same pack checkouts (linked), in its own venv: modes v4-inprocess, v4
# Usage: bash scripts/compare_setup.sh                 (CPU, own venvs)
#        COMFY_PY=python bash scripts/compare_setup.sh  (e.g. Colab: that interpreter's torch)
set -euo pipefail
cd "$(dirname "$0")/.."
V4_SHA=b904e2e5fda1674b9544cfe04df3eb955b46b66b  # refs/pull/17647/head, 2026-11-12
bash scripts/pyiso_setup.sh
dest=.v4
if [ "$(git -C "$dest/ComfyUI" rev-parse HEAD 2>/dev/null || true)" != "$V4_SHA" ]; then
  rm -rf "$dest/ComfyUI"
  mkdir -p "$dest/ComfyUI"
  git -C "$dest/ComfyUI" init -q
  git -C "$dest/ComfyUI" fetch -q --depth 1 https://github.com/Comfy-Org/ComfyUI.git "$V4_SHA" \
    || git -C "$dest/ComfyUI" fetch -q --depth 1 https://github.com/Comfy-Org/ComfyUI.git refs/pull/17647/head
  git -C "$dest/ComfyUI" checkout -q FETCH_HEAD
fi
echo "compare_setup: v4 ComfyUI @ $(git -C "$dest/ComfyUI" rev-parse --short=10 HEAD)"
for pack in .pyiso/ComfyUI/custom_nodes/*/; do
  name="$(basename "$pack")"
  [ "$name" = __pycache__ ] && continue
  [ -e "$dest/ComfyUI/custom_nodes/$name" ] || ln -s "$PWD/${pack%/}" "$dest/ComfyUI/custom_nodes/$name"
done
# own venv: the PR's requirements must not change the pyisolate-support environment. uv venv
# --seed, not python -m venv: Colab's Python has no ensurepip.
command -v uv >/dev/null || pip install -q uv
if [ -n "${COMFY_PY:-}" ]; then
  # sees the interpreter's own packages (its CUDA torch); pip, unlike uv pip, counts them as
  # installed, so torch is not downloaded again
  "$dest/venv/bin/python" -m pip --version >/dev/null 2>&1 || {
    rm -rf "$dest/venv"
    uv venv -q --seed --system-site-packages --python "$(command -v "$COMFY_PY")" "$dest/venv"
  }
  install() { "$dest/venv/bin/python" -m pip install -q -r "$1"; }
else
  [ -x "$dest/venv/bin/python" ] || uv venv -q --python 3.13 "$dest/venv"
  uv pip install -q --python "$dest/venv/bin/python" torch torchvision torchaudio \
    --index-url "${COMFY_TORCH_INDEX:-https://download.pytorch.org/whl/cpu}"
  install() { uv pip install -q --python "$dest/venv/bin/python" -r "$1"; }
fi
install "$dest/ComfyUI/requirements.txt"
for pack in "$dest"/ComfyUI/custom_nodes/*/; do
  if [ -f "$pack/requirements.txt" ]; then install "$pack/requirements.txt"; fi
done
"$dest/venv/bin/python" -c 'import torch; print("compare_setup: OK (v4 venv torch", torch.__version__ + ")")'
