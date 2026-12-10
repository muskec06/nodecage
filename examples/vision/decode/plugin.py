# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2026 muskec06
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import stages  # noqa: E402

from nodecage.sdk import plugin  # noqa: E402


@plugin.source("frames")
def decode(out, ctx):
    stages.decode(ctx.seq, out)
    time.sleep(ctx.args.get("period", 0.0))
