#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2026 muskec06
# Run the bus benchmark on CUDA and store the result in results/.
# Usage: bash scripts/gpu_run.sh <name>   (Linux or WSL2 with an NVIDIA GPU)
set -euo pipefail
cd "$(dirname "$0")/.."
name="${1:?usage: bash scripts/gpu_run.sh <name>}"
shift
out="results/$(date +%F)-${name}.json"
uv sync --extra gpu --group dev
uv run --extra gpu python -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 'CUDA not available')"
uv run --extra gpu python bench/gpu_bus_bench.py --device cuda --out "$out" "$@"
uv run --extra gpu python scripts/gate_faz0.py --device cuda --shape 3,1024,1024 --bench "$out" \
  --out "${out%.json}-gate.json" || echo "gate: FAIL"
echo "gpu_run: wrote $out and ${out%.json}-gate.json (commit and push them)"
