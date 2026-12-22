# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2026 muskec06
"""SDK plugins used by tests/test_sdk.py in plugin processes."""

from nodecage.sdk import plugin


@plugin.source("t")
def counter(out, ctx):
    out.fill_(ctx.seq % 100 + 1)


@plugin.on("t")
def consume(x):
    pass
