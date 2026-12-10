#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2026 muskec06
# Build both wheels + sdists into dist/ and install the wheels into a fresh venv (no torch):
# imports, CLI, versions and wheel contents. Usage: bash scripts/package_check.sh
set -euo pipefail
cd "$(dirname "$0")/.."
rm -rf dist
uv build -q --out-dir dist .
uv build -q --out-dir dist adapters/comfyui
ls dist
venv="$(mktemp -d)/venv"
uv venv -q --python "${PYTHON:-3.11}" "$venv"
uv pip install -q --python "$venv/bin/python" dist/nodecage-*.whl dist/nodecage_comfyui-*.whl
cd "$(mktemp -d)"  # away from the source tree: import the installed packages only
DIST="$OLDPWD/dist" "$venv/bin/python" - <<'PY'
import importlib.metadata as md, zipfile, glob, os, sys
import nodecage, nodecage.host, nodecage.rpc, nodecage.sandbox, nodecage.pool
import importlib.util
import nodecage_comfy, nodecage_comfy.entry, nodecage_comfy.schema  # noqa: F401
assert importlib.util.find_spec("nodecage_comfy.custom_node"), "custom-node shim missing"  # loads only in ComfyUI
assert nodecage.__version__ == md.version("nodecage"), (nodecage.__version__, md.version("nodecage"))
assert nodecage_comfy.__version__ == md.version("nodecage-comfyui")
assert "site-packages" in nodecage.__file__, nodecage.__file__
for whl in glob.glob(os.environ["DIST"] + "/*.whl"):
    names = zipfile.ZipFile(whl).namelist()
    assert any(n.endswith("licenses/LICENSE") for n in names), (whl, "no LICENSE")
    assert not any(n.startswith(("tests/", "bench/", "results/")) for n in names), whl
print("package_check: imports + metadata OK", nodecage.__version__, file=sys.stderr)
PY
"$venv/bin/nodecage" --version
echo "package_check: OK"
