# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2026 muskec06
"""Target nodes with fixed inputs, and a stable summary of their outputs.

A case runs one or more nodes through `harness.run` and returns named outputs.
`summarize` turns outputs into JSON-able facts: tensors -> shape, dtype, stats and
a hash; other values -> a normalized form (paths reduced to file names).
"""

from __future__ import annotations

import hashlib
import os
from collections.abc import Callable
from typing import Any

import torch


def pattern_image(b: int = 2, h: int = 64, w: int = 96, seed: int = 0) -> torch.Tensor:
    """IMAGE [B,H,W,3] float32 0..1: gradients + a disc + a little seeded noise (edges for Canny)."""
    g = torch.Generator().manual_seed(seed)
    y = torch.linspace(0, 1, h).view(h, 1).expand(h, w)
    x = torch.linspace(0, 1, w).view(1, w).expand(h, w)
    frames = []
    for i in range(b):
        disc = (((x - 0.3 - 0.1 * i) * w) ** 2 + ((y - 0.5) * h) ** 2 < (h / 4) ** 2).float()
        img = torch.stack([x, y, disc], dim=-1) * 0.8 + 0.2 * torch.rand(h, w, 3, generator=g)
        frames.append(img.clamp(0, 1))
    return torch.stack(frames)


def pattern_mask(b: int = 2, h: int = 64, w: int = 64) -> torch.Tensor:
    m = torch.zeros(b, h, w)
    for i in range(b):
        m[i, 16 + 2 * i : 40, 12 : 44 - 2 * i] = 1.0
    return m


def grow_mask(run: Callable[..., Any], work: str) -> dict[str, Any]:
    out, _ = run(
        "GrowMaskWithBlur",
        mask=pattern_mask(),
        expand=3,
        incremental_expandrate=0.5,
        tapered_corners=True,
        flip_input=False,
        blur_radius=2.0,
        lerp_alpha=1.0,
        decay_factor=1.0,
    )
    return {"mask": out[0], "mask_inverted": out[1]}


def image_concat(run: Callable[..., Any], work: str) -> dict[str, Any]:
    out, _ = run(
        "ImageConcanate",
        image1=pattern_image(2, 64, 96, 0),
        image2=pattern_image(2, 48, 80, 1),  # different size: exercises resizing
        direction="down",
        match_image_size=True,
    )
    return {"image": out[0]}


def canny(run: Callable[..., Any], work: str) -> dict[str, Any]:
    out, _ = run("CannyEdgePreprocessor", image=pattern_image(), low_threshold=50, high_threshold=150, resolution=64)
    return {"image": out[0]}


def video_roundtrip(run: Callable[..., Any], work: str) -> dict[str, Any]:
    out, ui = run(
        "VHS_VideoCombine",
        images=pattern_image(6, 64, 96, 2),
        frame_rate=8,
        loop_count=0,
        filename_prefix="golden",
        format="video/h264-mp4",
        pingpong=False,
        save_output=True,
        pix_fmt="yuv420p",
        crf=19,
        save_metadata=False,
        trim_to_audio=False,
    )
    video = [p for p in out[0][1] if p.endswith(".mp4")][0]
    loaded, _ = run(
        "VHS_LoadVideoPath",
        video=video,
        force_rate=0,
        custom_width=0,
        custom_height=0,
        frame_load_cap=0,
        skip_first_frames=1,
        select_every_nth=2,
    )
    return {"filenames": out[0], "ui": ui, "image": loaded[0], "frame_count": loaded[1], "video_info": loaded[3]}


CASES: dict[str, Callable[[Callable[..., Any], str], dict[str, Any]]] = {
    "kjnodes_grow_mask": grow_mask,
    "kjnodes_image_concat": image_concat,
    "controlnet_aux_canny": canny,
    "vhs_video_roundtrip": video_roundtrip,
}


def _norm(v: Any) -> Any:
    if isinstance(v, torch.Tensor):
        t = v.detach().to("cpu").contiguous()
        f = t.float()
        return {
            "shape": list(t.shape),
            "dtype": str(t.dtype).removeprefix("torch."),
            "mean": round(float(f.mean()), 6),
            "std": round(float(f.std()), 6) if f.numel() > 1 else 0.0,
            "min": round(float(f.min()), 6),
            "max": round(float(f.max()), 6),
            "sha256": hashlib.sha256(t.numpy().tobytes()).hexdigest()[:16],
        }
    if isinstance(v, str) and os.path.isabs(v):
        return os.path.basename(v)
    if isinstance(v, dict):
        return {k: _norm(x) for k, x in v.items() if k not in ("fullpath",)}
    if isinstance(v, list | tuple):
        return [_norm(x) for x in v]
    if isinstance(v, float):
        return round(v, 6)
    if v is None or isinstance(v, bool | int | str):
        return v
    return f"<{type(v).__name__}>"


def summarize(outputs: dict[str, Any]) -> dict[str, Any]:
    return {k: _norm(v) for k, v in outputs.items()}
