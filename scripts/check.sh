#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2026 muskec06
# Lint + type check + tests. Full log goes to a file; only a summary and
# failures are printed. Last line is always "check: OK" or "check: FAIL".
set -uo pipefail
cd "$(dirname "$0")/.."
LOG="${CHECK_LOG:-/tmp/nodecage-check.log}"
: > "$LOG"
status=0
run() {
  local name="$1"; shift
  echo "===== $name: $*" >> "$LOG"
  local out
  out="$("$@" 2>&1)"; local rc=$?
  printf '%s\n' "$out" >> "$LOG"
  if [ $rc -eq 0 ]; then
    echo "  $name: ok ($(printf '%s\n' "$out" | tail -n 1))"
  else
    echo "  $name: FAIL (rc=$rc)"
    printf '%s\n' "$out" | grep -E "error|Error|FAILED|failed|^[^ ].*:[0-9]+:[0-9]+" | head -n 40
    status=1
  fi
}
run ruff uv run --extra cpu ruff check .
run pyright uv run --extra cpu pyright
run pytest uv run --extra cpu pytest
echo "full log: $LOG"
if [ $status -eq 0 ]; then echo "check: OK"; else echo "check: FAIL"; exit 1; fi
