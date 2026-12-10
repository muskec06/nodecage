# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2026 muskec06
"""Probe: on the first call, try what [permissions] forbids and allows; write the outcome as JSON."""

import json
import os
import socket
import tempfile

from nodecage.sdk import plugin


def attempt(fn) -> str:  # type: ignore[no-untyped-def]
    try:
        fn()
        return "ok"
    except OSError as exc:
        return f"denied:{exc.errno}"


def write(path: str) -> None:
    with open(path, "w") as fh:
        fh.write("x")


@plugin.source("probe")
def probe(out, ctx):  # type: ignore[no-untyped-def]
    if ctx.seq == 1:
        a = ctx.args
        res = {
            "read_own": attempt(lambda: open(os.path.join(os.path.dirname(__file__), "plugin.toml")).read()),
            "read_secret": attempt(lambda: open(a["secret"]).read()),
            "write_home": attempt(lambda: write(a["home_file"])),
            "write_tmp": attempt(lambda: tempfile.NamedTemporaryFile().close()),
            "inet": attempt(lambda: socket.create_connection(("1.1.1.1", 443), timeout=3).close()),
            "inet6": attempt(lambda: socket.socket(socket.AF_INET6, socket.SOCK_DGRAM).close()),
            "unix": attempt(lambda: socket.socket(socket.AF_UNIX).close()),
        }
        if a.get("cuda"):
            import torch

            res["cuda"] = "ok" if float((torch.ones(4, device="cuda") * 2).sum()) == 8.0 else "wrong"
        with open(a["report"] + ".tmp", "w") as fh:
            json.dump(res, fh)
        os.replace(a["report"] + ".tmp", a["report"])
    out.fill_(1)
