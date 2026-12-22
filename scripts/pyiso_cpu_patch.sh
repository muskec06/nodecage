#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2026 muskec06
# CPU-only test patches for a checkout of ComfyUI's pyisolate-support branch (no-ops on GPU).
# Used by scripts/pyiso_setup.sh and scripts/compat_setup.sh. Usage: pyiso_cpu_patch.sh <ComfyUI dir>
set -euo pipefail
comfy="${1:?usage: pyiso_cpu_patch.sh <ComfyUI dir>}"
# 1. the branch asks for CUDA IPC whenever share_torch is on (Linux), which fails without a GPU.
#    Ask for it only when CUDA is available.
loader="$comfy/comfy/isolation/extension_loader.py"
grep -q "share_torch and is_linux and _cuda_ok()" "$loader" || {
  sed -i 's/share_cuda_ipc = share_torch and is_linux$/share_cuda_ipc = share_torch and is_linux and _cuda_ok()/' "$loader"
  printf '\n\ndef _cuda_ok() -> bool:  # nodecage comparison test patch\n    import torch\n\n    return torch.cuda.is_available()\n' >>"$loader"
}
grep -q "share_torch and is_linux and _cuda_ok()" "$loader"
# The child resolves the venv root against the ComfyUI checkout, not --base-directory, and
# mkdirs it inside its read-only sandbox view: create it up front.
mkdir -p "$comfy/.pyisolate_venvs"
# 2. isolated children import ComfyUI without its command line, so they never see --cpu and
#    look for CUDA. Let them read extra args from PYISO_CHILD_ARGS (set only by CPU runs).
cli="$comfy/comfy/cli_args.py"
grep -q PYISO_CHILD_ARGS "$cli" || sed -i 's/^    args = parser.parse_args(\[\])$/    args = parser.parse_args(os.environ.get("PYISO_CHILD_ARGS", "").split())/' "$cli"
grep -q PYISO_CHILD_ARGS "$cli"
