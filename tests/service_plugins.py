# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2026 muskec06
"""Service plugin used by tests/test_service.py."""

import os
import time


def make(args):  # type: ignore[no-untyped-def]
    time.sleep(args.get("startup_s", 0))  # a slow start must not look like a hang
    if args.get("fail_start"):
        raise RuntimeError("cannot start")  # e.g. CUDA unavailable in the worker

    def handler(value):  # type: ignore[no-untyped-def]
        if value.get("op") == "crash":
            os._exit(9)
        if value.get("op") == "pid":
            return os.getpid()
        return {"y": value["x"] * args.get("factor", 1)}

    return handler
