# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2026 muskec06
"""Big model A: frames -> logits (segmentation network + ballast)."""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from big import Big, stages  # noqa: E402

from nodecage.sdk import plugin  # noqa: E402

model = Big()


@plugin.on("frames", out="logits")
def big_a(frame, out, ctx):
    assert model.net is not None, "called while unloaded"
    mean, std = stages._norm(str(frame.device))
    with torch.inference_mode():
        x = frame.permute(2, 0, 1).unsqueeze(0).float().div_(255).sub_(mean).div_(std)
        out.copy_(model.net(x)["out"][0])


big_a.on_load(model.load)
big_a.on_unload(model.unload)
