# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2026 muskec06
"""Transform: validate the input, then y = 2x + 1 straight into the output slot."""

import torch

from nodecage.sdk import plugin


@plugin.on("frames", out="processed")
def transform(x, out):
    n, v = int(x.view(-1)[0].item()), float(x.view(-1)[0].item() % 250 + 1)
    if x.view(-1)[1].item() != v or x.view(-1)[-1].item() != v:
        raise SystemExit(f"transform: bad input for frame {n}")
    torch.mul(x, 2, out=out).add_(1)
