# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2026 muskec06
"""Stages of the vision example, shared by the plugins and bench/chain_bench.py.

decode : synthetic "decoded" RGB frame, uint8 [H, W, 3] (deterministic per frame)
model  : normalize + segmentation network -> float16 logits [21, H, W]
post   : argmax -> colour mask, validation, small summary [frame_ok, mask_sum, 0, 0]

Models: "tiny" (two convolutions, pure torch; for CPU tests), "deeplab-mbv3"
(torchvision deeplabv3_mobilenet_v3_large, light) and "deeplab-r50"
(deeplabv3_resnet50, heavy). Weights are random: the compute cost is that of the
real network, and no download is needed; outputs are not meaningful masks.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import torch

CLASSES = 21
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


@lru_cache(maxsize=4)
def _grid(h: int, w: int, device: str) -> torch.Tensor:
    y = torch.arange(h, device=device).view(h, 1, 1)
    x = torch.arange(w, device=device).view(1, w, 1)
    c = torch.arange(3, device=device).view(1, 1, 3)
    return (x + 2 * y + 64 * c).to(torch.int32)


def decode(seq: int, out: torch.Tensor) -> torch.Tensor:
    """Fill out (uint8 [H, W, 3]) with frame seq."""
    h, w, _ = out.shape
    torch.remainder(_grid(h, w, str(out.device)) + seq, 251, out=_scratch(out))
    out.copy_(_scratch(out)).add_(1)  # values 1..251: never an all-zero frame
    return out


@lru_cache(maxsize=4)
def _scratch_for(shape: tuple[int, ...], device: str) -> torch.Tensor:
    return torch.empty(shape, dtype=torch.int32, device=device)


def _scratch(out: torch.Tensor) -> torch.Tensor:
    return _scratch_for(tuple(out.shape), str(out.device))


class Tiny(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Conv2d(3, 16, 3, padding=1), torch.nn.ReLU(), torch.nn.Conv2d(16, CLASSES, 3, padding=1)
        )

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        return {"out": self.net(x)}


@lru_cache(maxsize=2)
def get_model(name: str, device: str) -> torch.nn.Module:
    torch.manual_seed(0)
    if name == "tiny":
        m: torch.nn.Module = Tiny()
    else:
        from torchvision.models import segmentation as seg  # type: ignore[import-not-found]

        builders = {"deeplab-mbv3": seg.deeplabv3_mobilenet_v3_large, "deeplab-r50": seg.deeplabv3_resnet50}
        if name not in builders:
            raise ValueError(f"unknown model {name!r}; known: tiny, {', '.join(builders)}")
        m = builders[name](weights=None, weights_backbone=None, num_classes=CLASSES, aux_loss=False)
    return m.eval().to(device)


@lru_cache(maxsize=4)
def _norm(device: str) -> tuple[torch.Tensor, torch.Tensor]:
    mean = torch.tensor(MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(STD, device=device).view(1, 3, 1, 1)
    return mean, std


@torch.inference_mode()
def model(frame: torch.Tensor, name: str, out: torch.Tensor) -> torch.Tensor:
    """uint8 [H, W, 3] -> float16 logits [21, H, W] written into out."""
    dev = str(frame.device)
    mean, std = _norm(dev)
    x = frame.permute(2, 0, 1).unsqueeze(0).float().div_(255).sub_(mean).div_(std)
    logits = get_model(name, dev)(x)["out"][0]
    out.copy_(logits)
    return out


@lru_cache(maxsize=4)
def _palette(device: str) -> torch.Tensor:
    g = torch.Generator().manual_seed(1)
    return torch.randint(0, 256, (CLASSES, 3), generator=g, dtype=torch.uint8).to(device)


@torch.inference_mode()
def post(logits: torch.Tensor) -> tuple[torch.Tensor, list[float]]:
    """Colour mask uint8 [H, W, 3] and a summary [ok, mask_sum, 0, 0]. ok = logits look real."""
    finite = bool(torch.isfinite(logits).all())
    nonzero = bool(logits.abs().amax() > 0)
    mask = logits.argmax(0)
    colour = _palette(str(logits.device))[mask]
    return colour, [float(finite and nonzero), float(mask.sum()), 0.0, 0.0]


def shapes(h: int, w: int) -> dict[str, Any]:
    """Topic shapes for a frame size."""
    return {
        "frames": ([h, w, 3], "uint8"),
        "logits": ([CLASSES, h, w], "float16"),
        "result": ([4], "float64"),
    }
