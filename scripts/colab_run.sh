#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2026 muskec06
# Run GPU measurements on Google Colab (Linux + NVIDIA GPU) with Colab's preinstalled
# CUDA PyTorch (and torchvision) instead of downloading another one.
# Usage (Colab GPU runtime, repo root): bash scripts/colab_run.sh <name> [suite ...]
#   suites: bus (bus bench, 2 shapes), gate (phase 0 gate), gate1 (phase 1 gate: chain, vram, sandbox),
#           chain (model chain bench), vram (two models over a 6 GB broker budget), sandbox (permission tests incl. a CUDA plugin),
#           pytest (CUDA tests), gate2 (phase 2 gate: ComfyUI test bed with Colab's torch, isolated
#           packs, workflow over HTTP, crash, sandbox, per-node overhead on cuda),
#           pyiso (in-process vs nodecage vs pyisolate on ComfyUI's pyisolate-support branch),
#           llm (embed + rerank + Qwen2.5-1.5B pipeline and per-token guard; in-process vs nodecage vs HTTP),
#           startup (ComfyUI startup in-process / isolated cold / isolated with description cache),
#           overhead (per-node cost of isolation in ComfyUI on cuda, bench/comfy_bench.py),
#           rpc (service call cost breakdown with a 600 KB CUDA tensor; again under MPS if available),
#           demo (a malicious demo node in ComfyUI as usual vs under nodecage, examples/demo),
#           diag (which sandbox rule stops CUDA, scripts/diag_cuda_sandbox.py),
#           compare (nodecage vs pyisolate vs ComfyUI V4 pack isolation, docs/compare/).
#           attacks (the demo's ten attacks in every setup above, docs/compare/).
#           Default: bus gate pytest.
set -uo pipefail
cd "$(dirname "$0")/.."
name="${1:?usage: bash scripts/colab_run.sh <name> [bus|gate|gate1|gate2|pyiso|compare|attacks|llm|demo|diag|rpc|startup|overhead|chain|vram|sandbox|pytest ...]}"
shift
suites="${*:-bus gate pytest}"
day="$(date +%F)"
base="results/${day}-${name}"

mkdir -p results
git log --oneline -1 | tee "${base}-commit.txt"  # which code ran (a failed pull must show)
nvidia-smi -L || { echo "no GPU: Runtime > Change runtime type > GPU"; exit 1; }
python -c "import torch, sys; print('torch', torch.__version__, 'cuda', torch.version.cuda); \
sys.exit(0 if torch.cuda.is_available() else 'CUDA not available')" || exit 1
pip install -q -e . --no-deps || exit 1
pip install -q pytest || exit 1

for suite in $suites; do
  echo "===== $suite"
  case "$suite" in
    bus)
      python bench/gpu_bus_bench.py --device cuda --out "${base}.json"
      python bench/gpu_bus_bench.py --device cuda --shape 1,3,1024,1024 --dtype float32 --iters 500 \
        --out "${base}-f32.json" ;;
    gate)
      python scripts/gate_faz0.py --device cuda --shape 3,1024,1024 --out "${base}-gate.json" \
        $( [ -f "${base}.json" ] && echo --bench "${base}.json" ) ;;
    gate1)
      python scripts/gate_faz1.py --device cuda --out "${base}-gate1.json" --raw-prefix "${base}" 2>&1 | tee "${base}-gate1.txt" ;;
    gate2)
      COMFY_PY=python bash scripts/comfy_setup.sh > "${base}-comfy-setup.txt" 2>&1 \
        || { echo "comfy_setup failed:"; tail -n 20 "${base}-comfy-setup.txt"; continue; }
      tail -n 1 "${base}-comfy-setup.txt"
      COMFYUI_DIR="$PWD/.comfy/ComfyUI" python scripts/gate_faz2.py --device cuda --out "${base}-gate2.json" \
        --raw-prefix "${base}" 2>&1 | tee "${base}-gate2.txt" ;;
    pyiso)
      COMFY_PY=python bash scripts/pyiso_setup.sh > "${base}-pyiso-setup.txt" 2>&1 \
        || { echo "pyiso_setup failed:"; tail -n 20 "${base}-pyiso-setup.txt"; continue; }
      tail -n 1 "${base}-pyiso-setup.txt"
      python bench/pyiso_compare.py --device cuda --iters 20 --out "${base}-pyiso.json" 2>&1 \
        | tee "${base}-pyiso.txt" | grep -E "^==|^saved|Error" | cut -c1-300 ;;
    compare)
      COMFY_PY=python bash scripts/compare_setup.sh > "${base}-compare-setup.txt" 2>&1 \
        || { echo "compare_setup failed:"; tail -n 20 "${base}-compare-setup.txt"; continue; }
      grep "OK" "${base}-compare-setup.txt" | tail -n 2
      python bench/pyiso_compare.py --device cuda --iters 20 \
        --modes inprocess,nodecage,pyisolate,pyisolate-nosandbox,v4-inprocess,v4 --out "${base}-compare.json" 2>&1 \
        | tee "${base}-compare.txt" | grep -E "^==|^saved|Error" | cut -c1-300
      python3 scripts/compare_table.py --file "${base}-compare.json" | tail -n +3 ;;
    attacks)
      COMFY_PY=python bash scripts/compare_setup.sh > "${base}-attacks-setup.txt" 2>&1 \
        || { echo "compare_setup failed:"; tail -n 20 "${base}-attacks-setup.txt"; continue; }
      COMFYUI_DIR="$PWD/.pyiso/ComfyUI" python examples/demo/run_demo.py --device cuda \
        --modes inprocess,isolated,pyisolate,pyisolate-nosandbox,v4 --out "${base}-attacks.json" \
        > "${base}-attacks.txt" 2>&1
      tail -n 22 "${base}-attacks.txt" | cut -c1-200 ;;
    llm)
      python bench/llm_pipeline.py --device cuda --out "${base}-llm.json" 2>&1 \
        | tee "${base}-llm.txt" | grep -vE "Fetching|it/s\]" | cut -c1-300 ;;
    startup)
      COMFY_PY=python bash scripts/comfy_setup.sh > "${base}-comfy-setup.txt" 2>&1 \
        || { echo "comfy_setup failed:"; tail -n 20 "${base}-comfy-setup.txt"; continue; }
      COMFYUI_DIR="$PWD/.comfy/ComfyUI" python bench/comfy_startup.py --device cuda --out "${base}-startup.json" 2>&1 \
        | tee "${base}-startup.txt" ;;
    overhead)
      COMFY_PY=python bash scripts/comfy_setup.sh > "${base}-comfy-setup.txt" 2>&1 \
        || { echo "comfy_setup failed:"; tail -n 20 "${base}-comfy-setup.txt"; continue; }
      python bench/comfy_bench.py --device cuda --iters 30 --out "${base}-overhead.json" 2>&1 | tee "${base}-overhead.txt" ;;
    demo)
      COMFY_PY=python bash scripts/comfy_setup.sh > "${base}-comfy-setup.txt" 2>&1 \
        || { echo "comfy_setup failed:"; tail -n 20 "${base}-comfy-setup.txt"; continue; }
      COMFYUI_DIR="$PWD/.comfy/ComfyUI" python examples/demo/run_demo.py --device cuda --out "${base}-demo.json" 2>&1 \
        | tee "${base}-demo.txt" ;;
    diag)
      command -v strace > /dev/null || apt-get install -y -qq strace > /dev/null 2>&1
      python scripts/diag_cuda_sandbox.py --fs-method namespace --out "${base}-diag.json" 2>&1 | tee "${base}-diag.txt" ;;
    rpc)
      python bench/rpc_bench.py --device cuda --out "${base}-rpc.json" 2>&1 | tee "${base}-rpc.txt"
      if command -v nvidia-cuda-mps-control > /dev/null && nvidia-cuda-mps-control -d; then
        sleep 2
        python bench/rpc_bench.py --device cuda --note mps --out "${base}-rpc-mps.json" 2>&1 | tee "${base}-rpc-mps.txt"
        echo quit | nvidia-cuda-mps-control
      else
        echo "MPS not available: skipped the MPS run" | tee "${base}-rpc-mps.txt"
      fi ;;
    chain)
      for model in deeplab-mbv3 deeplab-r50; do
        python bench/chain_bench.py --device cuda --model "$model" --size 512 --iters 100 \
          --out "${base}-chain-${model}.json"
      done ;;
    vram)
      python bench/vram_bench.py --device cuda --model deeplab-r50 --budget-mb 6000 --frames 60 \
        --out "${base}-vram.json" ;;
    sandbox)
      python -c "from nodecage import sandbox; print('landlock abi', sandbox.landlock_abi(), \
        'namespace', sandbox.namespace_available())" | tee "${base}-sandbox-kernel.txt"; uname -r >> "${base}-sandbox-kernel.txt"
      python scripts/sandbox_diag.py --out "${base}-sandbox-diag.json" 2>&1 | tee "${base}-sandbox-diag.txt"
      python -m pytest -q -p no:cacheprovider -rs tests/test_sandbox.py > "${base}-sandbox.txt" 2>&1
      echo "pytest sandbox: exit $?"; tail -n 15 "${base}-sandbox.txt" ;;
    pytest)
      python -m pytest -q -p no:cacheprovider -m gpu tests/ > "${base}-pytest.txt" 2>&1
      echo "pytest -m gpu: exit $?"; tail -n 15 "${base}-pytest.txt" ;;
    *) echo "unknown suite: $suite" ;;
  esac
done

tar czf "nodecage-${name}-results.tgz" "${base}"*
echo "colab_run: wrote nodecage-${name}-results.tgz"
