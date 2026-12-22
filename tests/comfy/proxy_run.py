# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2026 muskec06
"""Boot ComfyUI WITHOUT its custom nodes, load the nodecage adapter, run the cases through proxies.

Prints one JSON line: {"cases": {name: summary}, "checks": {...}}. Used by test_proxy.py
(a separate process: ComfyUI can be booted once per process).
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(HERE))

import cases  # noqa: E402
import harness  # noqa: E402


def main() -> int:
    comfy = os.environ["COMFYUI_DIR"]
    work = tempfile.mkdtemp(prefix="nc-proxy-", dir="/tmp")
    cfg = Path(work) / "nodecage.toml"
    packs = [
        "custom_nodes/ComfyUI-KJNodes",
        "custom_nodes/comfyui_controlnet_aux",
        "custom_nodes/ComfyUI-VideoHelperSuite",
        str(HERE / "crash_pack"),
    ]
    lines = [
        f'sandbox = "{os.environ.get("NODECAGE_SANDBOX", "auto")}"',
        f'sandbox_fs = "{os.environ.get("NODECAGE_SANDBOX_FS", "auto")}"',
        f'run_dir = "{work}/run"',
    ]
    for p in packs:
        lines += ["[[packs]]", f'path = "{p}"']
    cfg.write_text("\n".join(lines) + "\n")
    os.environ["NODECAGE_COMFY_CONFIG"] = str(cfg)
    t0 = time.monotonic()
    harness.boot(comfy, work, custom_nodes=False)
    assert harness.load_pack(str(ROOT / "adapters" / "comfyui" / "custom_node" / "nodecage"))
    import nodes

    report: dict = {"startup_s": round(time.monotonic() - t0, 1), "cases": {}, "checks": {}}
    c = report["checks"]
    proxied = {k for k, v in nodes.NODE_CLASS_MAPPINGS.items() if getattr(v, "NODECAGE_PACK", "")}
    c["targets_proxied"] = {
        "GrowMaskWithBlur",
        "ImageConcanate",
        "CannyEdgePreprocessor",
        "VHS_VideoCombine",
        "VHS_LoadVideoPath",
    } <= proxied
    c["model_node_skipped"] = "NodecageNeedsModel" not in nodes.NODE_CLASS_MAPPINGS
    report["proxied_nodes"] = len(proxied)
    for name, case in cases.CASES.items():
        report["cases"][name] = cases.summarize(case(harness.run, work))

    import torch

    img = torch.rand(1, 8, 8, 3)
    out, _ = harness.run("NodecageEcho", image=img, gain=2.0, unique_id="7", dynprompt=object())
    c["echo_ok"] = torch.allclose(out[0], img * 2) and out[1] != os.getpid()
    echo = nodes.NODE_CLASS_MAPPINGS["NodecageEcho"]
    c["is_changed_forwarded"] = echo.IS_CHANGED(image=[img], gain=[0.5]) == ["gain=0.5"]
    c["validate_forwarded"] = (
        echo.VALIDATE_INPUTS(gain=[1.0]) is True and echo.VALIDATE_INPUTS(gain=[-1.0]) == "gain must be >= 0"
    )
    try:
        harness.run("NodecageCrash", code=5)
        c["crash_reported"] = False
    except RuntimeError as exc:
        c["crash_reported"] = "crashed" in str(exc)
    out2, _ = harness.run("NodecageEcho", image=img, gain=1.0, unique_id="7", dynprompt=None)
    c["works_after_restart"] = torch.allclose(out2[0], img) and out2[1] != out[1]
    c["comfyui_alive"] = True  # we are still here
    statuses = [json.loads(f.read_text()) for f in Path(work, "run").glob("p/*/status.json")]
    report["sandbox_fs"] = sorted({(st.get("sandbox") or {}).get("fs", "off") for st in statuses})
    print("NODECAGE_REPORT " + json.dumps(report))
    return 0


if __name__ == "__main__":
    sys.exit(main())
