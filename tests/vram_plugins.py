# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2026 muskec06
"""Plugins for tests/test_broker.py. 'Memory' is a ledger file: +name / -name lines in causal order."""

import time

from nodecage.sdk import plugin


def _ledger(ctx, line):
    with open(ctx.args["ledger"], "a") as fh:
        fh.write(line + "\n")


@plugin.source("frames")
def source(out, ctx):
    out.fill_(float(ctx.seq))
    time.sleep(0.002)


def _big(name, add):
    @plugin.on("frames" if name == "a" else "a_out", out=name + "_out")
    def handler(x, out, ctx):
        assert ctx.state_loaded, f"{name} called while unloaded"
        out.copy_(x).add_(add)

    @handler.on_load
    def load(ctx):
        _ledger(ctx, f"+{name}")
        time.sleep(ctx.args.get("load_s", 0.05))  # a model takes time to load
        ctx.state_loaded = True

    @handler.on_unload
    def unload(ctx):
        ctx.state_loaded = False
        _ledger(ctx, f"-{name}")

    return handler


big_a = _big("a", 1)
big_b = _big("b", 10)


@plugin.on("b_out")
def sink(y, ctx):
    v = float(y.view(-1)[0])
    ok = float(y.view(-1)[-1]) == v
    with open(ctx.args["out"], "a") as fh:
        fh.write(f"{v} {int(ok)}\n")
