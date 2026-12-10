# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2026 muskec06
"""Sink: validate every frame; append {n, ok, t} to args.out, or log every 100th frame."""

import json
import time

from nodecage.sdk import plugin


@plugin.on("processed")
def sink(y, ctx):
    n = int((y.view(-1)[0].item() - 1) / 2)
    want = 2 * float(n % 250 + 1) + 1
    ok = y.view(-1)[1].item() == want and y.view(-1)[-1].item() == want
    if out := ctx.args.get("out"):
        with open(out, "a") as fh:
            fh.write(json.dumps({"n": n, "ok": ok, "t": time.monotonic()}) + "\n")
    elif not ok or n % 100 == 0:
        print(f"sink: frame {n} {'ok' if ok else 'BAD'}", flush=True)
