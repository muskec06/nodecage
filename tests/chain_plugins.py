# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2026 muskec06
"""Plugins used by tests/test_host.py (loaded by file path in plugin processes)."""

import os
import time
from pathlib import Path

from nodecage.plugin import Context


def source(ctx: Context) -> None:
    out = ctx.output("src")
    out[0] = ctx.seq
    out[1] = ctx.seq * 3 + 7
    time.sleep(ctx.args.get("period", 0.005))


def middle(ctx: Context) -> bool:
    x = ctx.input
    n = int(x[0])
    if int(x[1]) != n * 3 + 7:
        raise SystemExit(f"bad input {x.tolist()}")  # the receiver always validates
    crash_at = ctx.args.get("crash_at")
    if crash_at is not None and n >= crash_at:
        marker = Path(ctx.args["marker"])
        if not marker.exists():
            marker.touch()
            print(f"crashing on frame {n}", flush=True)
            os._exit(1)
    out = ctx.output("mid")
    out[0] = n
    out[1] = n * 5 + 1
    return True


def sink(ctx: Context) -> None:
    x = ctx.input
    n = int(x[0])
    ok = int(x[1]) == n * 5 + 1
    with open(ctx.args["out"], "a") as fh:
        fh.write(f"{n}\n" if ok else f"ERR {x.tolist()}\n")


def always_crash(ctx: Context) -> None:
    print("about to crash", flush=True)
    os._exit(3)


def finite(ctx: Context) -> None:
    if ctx.seq > 3:
        raise SystemExit(0)
