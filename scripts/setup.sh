#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2026 muskec06
# Install the dev environment (CPU PyTorch). Usage: bash scripts/setup.sh
set -euo pipefail
cd "$(dirname "$0")/.."
command -v uv >/dev/null || { echo "uv not found: https://docs.astral.sh/uv/"; exit 1; }
uv sync --extra cpu --group dev
echo "setup: OK"
