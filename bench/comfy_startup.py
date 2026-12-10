# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2026 muskec06
# pyright: reportMissingImports=false
"""ComfyUI startup (until its HTTP server answers) and first workflow run: in-process, isolated with a
cold description cache, isolated with a warm one. Uses tests/comfy/api_run.py; needs the
test bed (scripts/comfy_setup.sh) and COMFYUI_DIR.

    COMFYUI_DIR=.comfy/ComfyUI .comfy/venv/bin/python bench/comfy_startup.py --out results/x.json
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tests" / "comfy"))


def main() -> None:
    import api_run

    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    ap.add_argument("--repeat", type=int, default=2)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    rows: dict[str, list[dict[str, float]]] = {}
    for _ in range(a.repeat):
        work = Path(tempfile.mkdtemp(prefix="nc-startup-"))
        for mode in ("inprocess", "isolated", "isolated-cached"):
            r = api_run.run_workflow(mode, work, cpu=a.device == "cpu")
            rows.setdefault(mode, []).append({"startup_s": r["startup_s"], "first_run_s": r["run_s"]})
            print(f"{mode:16s} startup {r['startup_s']:6.1f} s  first workflow {r['run_s']:6.2f} s", flush=True)
    summary = {
        "env": {"device": a.device, "machine": platform.machine(), "python": platform.python_version()},
        "runs": rows,
        "median": {
            m: {k: sorted(x[k] for x in v)[len(v) // 2] for k in ("startup_s", "first_run_s")} for m, v in rows.items()
        },
    }
    print(json.dumps(summary["median"]))
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
