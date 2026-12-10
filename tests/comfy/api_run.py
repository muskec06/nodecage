# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2026 muskec06
"""Run one workflow through ComfyUI's HTTP API (main.py server + POST /prompt).

`run_workflow(mode, work)` starts an unmodified ComfyUI server in its own base
directory and queues WORKFLOW. mode "inprocess": the three target packs are
ordinary custom nodes. mode "isolated": only the nodecage custom node is
installed and it serves the packs from sandboxed workers. Returns the decoded
outputs (PNG frames, video frames) and the server's history entry.
"""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PACKS = ["ComfyUI-KJNodes", "comfyui_controlnet_aux", "ComfyUI-VideoHelperSuite"]
INPUT = "nodecage_pattern.png"

# API format; only core nodes and the three target packs, no models
WORKFLOW: dict[str, dict[str, Any]] = {
    "1": {"class_type": "LoadImage", "inputs": {"image": INPUT}},
    "2": {
        "class_type": "CannyEdgePreprocessor",
        "inputs": {"image": ["1", 0], "low_threshold": 50, "high_threshold": 150, "resolution": 64},
    },
    "3": {
        "class_type": "ImageConcanate",
        "inputs": {"image1": ["1", 0], "image2": ["2", 0], "direction": "right", "match_image_size": True},
    },
    "4": {"class_type": "ImageToMask", "inputs": {"image": ["2", 0], "channel": "red"}},
    "5": {
        "class_type": "GrowMaskWithBlur",
        "inputs": {
            "mask": ["4", 0],
            "expand": 3,
            "incremental_expandrate": 0.0,
            "tapered_corners": True,
            "flip_input": False,
            "blur_radius": 2.0,
            "lerp_alpha": 1.0,
            "decay_factor": 1.0,
        },
    },
    "6": {"class_type": "MaskToImage", "inputs": {"mask": ["5", 0]}},
    "7": {"class_type": "SaveImage", "inputs": {"images": ["3", 0], "filename_prefix": "concat"}},
    "8": {"class_type": "SaveImage", "inputs": {"images": ["6", 0], "filename_prefix": "mask"}},
    "9": {
        "class_type": "VHS_VideoCombine",
        "inputs": {
            "images": ["3", 0],
            "frame_rate": 8,
            "loop_count": 0,
            "filename_prefix": "video",
            "format": "video/h264-mp4",
            "pingpong": False,
            "save_output": True,
            "pix_fmt": "yuv420p",
            "crf": 19,
            "save_metadata": False,
            "trim_to_audio": False,
        },
    },
}


PNG_ATOL = 1 / 255 + 1e-6  # 8-bit outputs: at most one level apart
VIDEO_MEAN_ATOL = 1e-3  # decoded H.264 frames: mean absolute difference


def compare(a: dict[str, np.ndarray], b: dict[str, np.ndarray]) -> list[str]:
    """Problems between two runs' outputs (empty: same within the documented tolerance)."""
    if sorted(a) != sorted(b) or not a:
        return [f"outputs differ: {sorted(a)} vs {sorted(b)}"]
    problems = []
    for key in a:
        if a[key].shape != b[key].shape:
            problems.append(f"{key}: shape {a[key].shape} != {b[key].shape}")
            continue
        diff = np.abs(a[key] - b[key])
        if key.endswith(".png") and diff.max() > PNG_ATOL:
            problems.append(f"{key}: max diff {diff.max():.4f}")
        elif not key.endswith(".png") and diff.mean() > VIDEO_MEAN_ATOL:
            problems.append(f"{key}: mean diff {diff.mean():.5f}")
        if a[key].std() == 0:
            problems.append(f"{key}: blank output")  # a zero-filled buffer would also match
    return problems


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _get(url: str) -> Any:
    with urllib.request.urlopen(url, timeout=10) as r:
        return json.loads(r.read())


def _write_input(path: Path) -> None:
    import cases
    from PIL import Image

    frame = (cases.pattern_image(1, 96, 128, 3)[0].numpy() * 255).round().astype(np.uint8)
    Image.fromarray(frame).save(path)


def _setup(mode: str, base: Path) -> dict[str, str]:
    comfy = Path(os.environ["COMFYUI_DIR"])
    (base / "custom_nodes").mkdir(parents=True)
    (base / "input").mkdir()
    _write_input(base / "input" / INPUT)
    env = {**os.environ}
    if mode == "inprocess":
        for p in PACKS:
            (base / "custom_nodes" / p).symlink_to(comfy / "custom_nodes" / p)
    else:
        (base / "custom_nodes" / "nodecage").symlink_to(ROOT / "adapters" / "comfyui" / "custom_node" / "nodecage")
        cfg = base / "nodecage.toml"
        lines = [
            f'sandbox = "{os.environ.get("NODECAGE_SANDBOX", "require")}"',
            f'sandbox_fs = "{os.environ.get("NODECAGE_SANDBOX_FS", "auto")}"',
            f'run_dir = "{base.parent / "isolated"}/run"',  # "isolated-cached" reuses it: warm description cache
        ]
        for p in PACKS:
            lines += ["[[packs]]", f'path = "{comfy / "custom_nodes" / p}"']
        cfg.write_text("\n".join(lines) + "\n")
        env["NODECAGE_COMFY_CONFIG"] = str(cfg)
    return env


def _read_png(path: Path) -> np.ndarray:
    from PIL import Image

    return np.asarray(Image.open(path)).astype(np.float32) / 255


def _read_video(path: Path) -> np.ndarray:
    import cv2

    cap = cv2.VideoCapture(str(path))
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f.astype(np.float32) / 255)
    cap.release()
    return np.stack(frames)


def run_workflow(mode: str, work: Path, timeout: float = 300, cpu: bool = True) -> dict[str, Any]:
    base = work / mode
    env = _setup(mode, base)
    port = _free_port()
    log = open(base / "server.log", "w")  # noqa: SIM115 - kept open for the server's lifetime
    cmd = [
        sys.executable,
        str(Path(os.environ["COMFYUI_DIR"]) / "main.py"),
        *(["--cpu"] if cpu else []),
        "--listen",
        "127.0.0.1",
        "--port",
        str(port),
        "--base-directory",
        str(base),
        "--disable-assets",
        "--disable-partner-nodes",
        "--disable-auto-launch",
    ]
    t0 = time.monotonic()
    proc = subprocess.Popen(cmd, cwd=base, env=env, stdout=log, stderr=subprocess.STDOUT)
    url = f"http://127.0.0.1:{port}"
    try:
        deadline = time.monotonic() + timeout
        while True:
            assert proc.poll() is None, (base / "server.log").read_text()[-3000:]
            assert time.monotonic() < deadline, "server did not start"
            try:
                _get(url + "/system_stats")
                break
            except OSError:
                time.sleep(0.3)
        startup = time.monotonic() - t0
        info = _get(url + "/object_info")
        missing = [n["class_type"] for n in WORKFLOW.values() if n["class_type"] not in info]
        assert not missing, f"nodes not registered: {missing}"
        body = json.dumps({"prompt": WORKFLOW, "client_id": "nodecage-test"}).encode()
        req = urllib.request.Request(url + "/prompt", body, {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=30) as r:
            pid = json.loads(r.read())["prompt_id"]
        t1 = time.monotonic()
        while True:
            assert time.monotonic() < deadline, "workflow did not finish"
            hist = _get(f"{url}/history/{pid}")
            if pid in hist and hist[pid].get("status", {}).get("completed") is not None:
                entry = hist[pid]
                if entry["status"]["completed"]:
                    break
                raise AssertionError(json.dumps(entry["status"])[-3000:])
            time.sleep(0.2)
        elapsed = time.monotonic() - t1
    finally:
        proc.terminate()
        try:
            proc.wait(20)
        except subprocess.TimeoutExpired:
            proc.kill()
        log.close()
    out = base / "output"
    result: dict[str, Any] = {"startup_s": round(startup, 1), "run_s": round(elapsed, 2), "outputs": {}}
    for node, o in entry["outputs"].items():
        for img in o.get("images", []):
            result["outputs"][f"{node}:{img['filename']}"] = _read_png(out / img.get("subfolder", "") / img["filename"])
        for vid in o.get("gifs", []):
            if vid["filename"].endswith(".mp4"):
                result["outputs"][f"{node}:{vid['filename']}"] = _read_video(out / vid["subfolder"] / vid["filename"])
    if mode.startswith("isolated"):
        result["workers"] = {
            f.parent.name: (json.loads(f.read_text()).get("sandbox") or {}).get("fs", "off")
            for f in (base.parent / "isolated" / "run").glob("p/*/status.json")
        }
        result["log"] = (base / "server.log").read_text()
    return result
