#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2026 muskec06
# ComfyUI adapter tests in the test bed (.comfy/, see scripts/comfy_setup.sh). Full log in /tmp.
# Usage: bash scripts/comfy_check.sh            run tests/comfy
#        bash scripts/comfy_check.sh --golden   regenerate tests/comfy/golden/ first
set -uo pipefail
cd "$(dirname "$0")/.."
py="${COMFY_PY:-.comfy/venv/bin/python}"
command -v "$py" > /dev/null || { echo "comfy_check: run bash scripts/comfy_setup.sh first"; exit 1; }
export COMFYUI_DIR="$PWD/.comfy/ComfyUI"
log=/tmp/nodecage-comfy-check.log
: > "$log"
if [ "${1:-}" = "--golden" ]; then
  "$py" tests/comfy/make_golden.py >> "$log" 2>&1 || { echo "comfy_check: golden FAIL (log $log)"; exit 1; }
  grep "^golden:" "$log"
fi
xml=/tmp/nodecage-comfy-junit.xml
"$py" -m pytest -q -p no:cacheprovider --junitxml="$xml" tests/comfy >> "$log" 2>&1
rc=$?
# ComfyUI replaces sys.stdout at import, so pytest's summary line can be lost: count from the XML
python3 -c "import sys,xml.etree.ElementTree as E; s=E.parse(sys.argv[1]).getroot().find('testsuite'); \
print('  pytest:', s.get('tests'), 'tests,', s.get('failures'), 'failed,', s.get('errors'), 'errors,', s.get('skipped'), 'skipped')" "$xml"
grep -E "^(FAILED|ERROR) " "$log" | head -5
echo "full log: $log"
[ $rc -eq 0 ] && echo "comfy_check: OK" || echo "comfy_check: FAIL"
exit $rc
