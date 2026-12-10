# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2026 muskec06
# pyright: reportMissingImports=false
"""Per-node cost of isolation in ComfyUI: the same node calls in-process vs through nodecage.

Runs in the ComfyUI test bed (scripts/comfy_setup.sh):

    .comfy/venv/bin/python bench/comfy_bench.py [--device cpu|cuda] [--iters 20] [--out results/...json]

--device cuda: ComfyUI starts without --cpu and the node inputs are CUDA tensors (they then
cross the process boundary through CUDA IPC pools). A node that fails on a device is reported
with its error, not measured.

Each mode runs in its own process (a pack cannot be loaded both ways at once). Every node is
called through ComfyUI's executor helper (tests/comfy/harness.run), so both sides pay the same
ComfyUI overhead; the difference is the proxy: RPC, tensor transfer, worker-side execution.
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import platform
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests" / "comfy"))
PACKS = ["ComfyUI-KJNodes", "comfyui_controlnet_aux", "ComfyUI-VideoHelperSuite"]
SIZES = {"64px": (64, 64), "512px": (512, 512)}


def calls(size: tuple[int, int], device: str = "cpu") -> dict[str, tuple[str, dict[str, Any]]]:
    import cases
    import torch

    h, w = size
    img = cases.pattern_image(1, h, w, 0).to(device)
    mask = (img[..., 2] > 0.5).float()
    return {
        "GrowMaskWithBlur": (
            "GrowMaskWithBlur",
            {
                "mask": mask,
                "expand": 3,
                "incremental_expandrate": 0.0,
                "tapered_corners": True,
                "flip_input": False,
                "blur_radius": 2.0,
                "lerp_alpha": 1.0,
                "decay_factor": 1.0,
            },
        ),
        "ImageConcanate": (
            "ImageConcanate",
            {"image1": img, "image2": torch.flip(img, [2]), "direction": "right", "match_image_size": True},
        ),
        "CannyEdgePreprocessor": (
            "CannyEdgePreprocessor",
            {"image": img, "low_threshold": 50, "high_threshold": 150, "resolution": min(h, w)},
        ),
        "VHS_VideoCombine(8 frames)": (
            "VHS_VideoCombine",
            {
                "images": img.repeat(8, 1, 1, 1),
                "frame_rate": 8,
                "loop_count": 0,
                "filename_prefix": "bench",
                "format": "video/h264-mp4",
                "pingpong": False,
                "save_output": False,
                "pix_fmt": "yuv420p",
                "crf": 19,
                "save_metadata": False,
                "trim_to_audio": False,
            },
        ),
    }


def measure(mode: str, iters: int, warmup: int, device: str = "cpu") -> dict[str, Any]:
    import harness
    import torch

    comfy = os.environ["COMFYUI_DIR"]
    work = tempfile.mkdtemp(prefix=f"nc-bench-{mode}-")
    t0 = time.monotonic()
    if mode == "inprocess":
        harness.boot(comfy, work, custom_nodes=True, cpu=device == "cpu")
    else:
        cfg = Path(work) / "nodecage.toml"
        lines = ['sandbox = "auto"', f'run_dir = "{work}/run"']
        for p in PACKS:
            lines += ["[[packs]]", f'path = "{Path(comfy) / "custom_nodes" / p}"']
        cfg.write_text("\n".join(lines) + "\n")
        os.environ["NODECAGE_COMFY_CONFIG"] = str(cfg)
        harness.boot(comfy, work, custom_nodes=False, cpu=device == "cpu")
        assert harness.load_pack(str(ROOT / "adapters" / "comfyui" / "custom_node" / "nodecage"))
    out: dict[str, Any] = {"startup_s": round(time.monotonic() - t0, 1), "nodes": {}}
    if mode == "isolated":
        statuses = [json.loads(f.read_text()) for f in Path(work, "run").glob("p/*/status.json")]
        out["sandbox_fs"] = sorted({(st.get("sandbox") or {}).get("fs", "off") for st in statuses})
    for size_name, size in SIZES.items():
        for label, (cls, inputs) in calls(size, device).items():
            sync = torch.cuda.synchronize if device.startswith("cuda") else (lambda: None)
            try:
                for _ in range(warmup):
                    harness.run(cls, **inputs)
                times = []
                for _ in range(iters):
                    t = time.perf_counter()
                    harness.run(cls, **inputs)
                    sync()
                    times.append((time.perf_counter() - t) * 1e3)
            except Exception as exc:  # report, keep measuring the others
                out["nodes"][f"{label} {size_name}"] = {"error": f"{type(exc).__name__}: {exc}"[:300]}
                continue
            times.sort()
            out["nodes"][f"{label} {size_name}"] = {
                "median_ms": round(statistics.median(times), 3),
                "p90_ms": round(times[int(0.9 * (len(times) - 1))], 3),
            }
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["inprocess", "isolated"])
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--mode-timeout", type=float, default=600.0, help="seconds per mode")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    os.environ.setdefault("COMFYUI_DIR", str(ROOT / ".comfy" / "ComfyUI"))
    if a.mode:  # child: one mode, JSON on the last stdout line
        res = measure(a.mode, a.iters, a.warmup, a.device)
        os.write(1, ("NODECAGE_BENCH " + json.dumps(res) + "\n").encode())  # ComfyUI replaces sys.stdout
        return 0
    modes = {}
    for mode in ("inprocess", "isolated"):
        cmd = [sys.executable, __file__, "--mode", mode, "--iters", str(a.iters), "--warmup", str(a.warmup)]
        cmd += ["--device", a.device]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=a.mode_timeout)
        except subprocess.TimeoutExpired as exc:
            tail = ((exc.stdout or b"") + (exc.stderr or b""))[-3000:]
            print(f"comfy_bench: {mode} timed out after {a.mode_timeout} s\n{tail!r}", file=sys.stderr)
            return 1
        lines = [ln for ln in proc.stdout.splitlines() if ln.startswith("NODECAGE_BENCH ")]
        if proc.returncode or not lines:
            print((proc.stdout + proc.stderr)[-3000:], file=sys.stderr)
            return 1
        modes[mode] = json.loads(lines[-1].removeprefix("NODECAGE_BENCH "))
    rows = {}
    for key, ip in modes["inprocess"]["nodes"].items():
        iso = modes["isolated"]["nodes"][key]
        if "error" in ip or "error" in iso:
            rows[key] = {"inprocess": ip, "isolated": iso}
            print(f"{key:40s} error: {ip.get('error') or iso.get('error')}")
            continue
        over = iso["median_ms"] - ip["median_ms"]
        rows[key] = {
            "inprocess_ms": ip["median_ms"],
            "isolated_ms": iso["median_ms"],
            "overhead_ms": round(over, 3),
            "overhead_pct": round(100 * over / ip["median_ms"], 1),
        }
        print(
            f"{key:40s} in-process {ip['median_ms']:9.2f} ms  isolated {iso['median_ms']:9.2f} ms  "
            f"+{over:7.2f} ms ({rows[key]['overhead_pct']:+.0f}%)"
        )
    import torch

    result = {
        "bench": "comfy_bench",
        "date": datetime.date.today().isoformat(),
        "machine": {"platform": platform.platform(), "cpu_count": os.cpu_count(), "torch": torch.__version__},
        "device": a.device,
        "gpu": torch.cuda.get_device_name(0) if a.device.startswith("cuda") else None,
        "iters": a.iters,
        "startup_s": {m: modes[m]["startup_s"] for m in modes},
        "sandbox_fs": modes["isolated"].get("sandbox_fs"),
        "nodes": rows,
    }
    out = Path(a.out or ROOT / "results" / f"{result['date']}-faz2-comfy-{a.device.split(':')[0]}.json")
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(f"comfy_bench: wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
