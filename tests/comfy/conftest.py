# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2026 muskec06
"""ComfyUI tests run only in the test bed venv (bash scripts/comfy_check.sh); elsewhere they are not collected."""

import os

collect_ignore_glob = [] if os.environ.get("COMFYUI_DIR") else ["*.py"]
