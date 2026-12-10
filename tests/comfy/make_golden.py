# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2026 muskec06
"""Write tests/comfy/golden/<case>.json from in-process runs (the reference for isolated runs).

Run in the ComfyUI test bed: bash scripts/comfy_check.sh --golden
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import cases  # noqa: E402
import harness  # noqa: E402


def main() -> int:
    comfy = os.environ["COMFYUI_DIR"]
    work = tempfile.mkdtemp(prefix="nc-golden-")
    harness.boot(comfy, work)
    out_dir = HERE / "golden"
    out_dir.mkdir(exist_ok=True)
    for name, case in cases.CASES.items():
        summary = cases.summarize(case(harness.run, work))
        (out_dir / f"{name}.json").write_text(json.dumps(summary, indent=1, sort_keys=True) + "\n")
        print(f"golden: {name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
