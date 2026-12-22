# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2026 muskec06
"""Source: frame number n in element 0, a known non-zero value elsewhere."""

import time

from nodecage.sdk import plugin


@plugin.source("frames")
def source(out, ctx):
    out.fill_(float(ctx.seq % 250 + 1))  # never zero: an all-zero buffer is always caught
    out.view(-1)[0] = ctx.seq
    time.sleep(ctx.args.get("period", 0.0))
