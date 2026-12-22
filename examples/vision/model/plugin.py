# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2026 muskec06
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import stages  # noqa: E402

from nodecage.sdk import plugin  # noqa: E402


@plugin.on("frames", out="logits")
def model(frame, out, ctx):
    stages.model(frame, ctx.args.get("model", "tiny"), out)
