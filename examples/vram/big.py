# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2026 muskec06
"""Shared code of the VRAM example: a "big model" = a real network + ballast memory.

The ballast stands in for the weights of a model too large for the card next to
another one (e.g. a base model and a refiner). On unload the network goes back to
host memory and the ballast is freed; on load both return to the device, so the
measured reload time includes a real host -> device weight copy.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "vision"))
import stages  # noqa: E402


class Big:
    def __init__(self) -> None:
        self.net: torch.nn.Module | None = None
        self.ballast: torch.Tensor | None = None
        self.device = "cpu"

    def load(self, ctx: Any) -> None:
        self.device = "cuda" if torch.cuda.is_available() and not ctx.args.get("cpu") else "cpu"
        if self.net is None:
            self.net = stages.get_model(ctx.args.get("model", "tiny"), "cpu")
        self.net.to(self.device)
        mb = int(ctx.args.get("ballast_mb", 0))
        if mb:
            self.ballast = torch.empty(mb * 2**20, dtype=torch.uint8, device=self.device)
            self.ballast.fill_(1)  # touch it: really allocated
        if self.device == "cuda":
            torch.cuda.synchronize()

    def unload(self, ctx: Any) -> None:
        self.ballast = None
        if self.net is not None:
            self.net.to("cpu")
        if self.device == "cuda":
            torch.cuda.synchronize()
