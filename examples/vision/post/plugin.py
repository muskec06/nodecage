# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2026 muskec06
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import stages  # noqa: E402

from nodecage.sdk import plugin  # noqa: E402


@plugin.on("logits", out="result")
def post(logits, out, ctx):
    _, summary = stages.post(logits)
    if summary[0] != 1.0:
        print(f"post: BAD logits on frame {ctx.seq}", flush=True)
    out.copy_(out.new_tensor(summary))
    if ctx.seq % 100 == 0:
        print(f"post: frame {ctx.seq} ok={summary[0]:.0f}", flush=True)
