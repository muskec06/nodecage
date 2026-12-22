# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2026 muskec06
"""Big model B ("refiner"): logits -> refined logits -> summary [ok, mask_sum, 0, 0]."""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from big import Big, stages  # noqa: E402

from nodecage.sdk import plugin  # noqa: E402

model = Big()


@plugin.on("logits", out="result")
def big_b(logits, out, ctx):
    assert model.net is not None, "called while unloaded"
    with torch.inference_mode():
        # refine: run the class scores (first 3 channels as an "image") through the network again
        refined = model.net(logits[:3].unsqueeze(0).float())["out"][0]
        _, summary = stages.post(refined)
        summary[0] = summary[0] * float(torch.isfinite(logits).all())
    out.copy_(out.new_tensor(summary))


big_b.on_load(model.load)
big_b.on_unload(model.unload)
