#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2026 muskec06
"""shape_bench.py - cost of variable shapes on the bus (one subscriber process).

Modes, each: publish -> subscriber views the tensor and checks one element -> ack,
round trip per frame:
  typed     typed pool, one fixed shape (baseline, as in phase 0/1)
  flexible  flexible pool, shape and dtype change every frame (all fit)
  grow      flexible pool that starts small; reports the time of each grow
            (flush + new pool + export + subscriber attach) separately
GPU numbers: not measured here (run with --device cuda on a GPU machine).
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import platform
import statistics
import sys
import tempfile
import time

import torch

SHAPES = [
    ((1, 512, 512, 3), "float32"),
    ((2, 384, 640, 3), "float32"),
    ((1, 4, 64, 64), "float16"),
    ((1, 512, 512), "float32"),
    ((3, 256, 256, 3), "float32"),
]


def _nbytes(shape, dtype) -> int:  # type: ignore[no-untyped-def]
    n = torch.empty((), dtype=getattr(torch, dtype)).element_size()
    for d in shape:
        n *= d
    return n


def _subscriber(address: str, q) -> None:  # type: ignore[no-untyped-def]
    from nodecage.bus import Subscription

    with Subscription.connect(address) as sub:
        q.put("ready")
        bad = 0
        while True:
            f = sub.recv(timeout=60)
            if f is None:
                break
            t = f.tensor()
            bad += float(t.reshape(-1)[0]) != f.seq % 100 + 1
            f.ack()
        q.put({"bad": bad, "switches": sub.pool_switches})


def run(mode: str, iters: int, device: str) -> dict:
    from nodecage.bus import Bus
    from nodecage.pool import BufferPool

    backend = "cuda" if device.startswith("cuda") else "shm"
    biggest = max(_nbytes(s, d) for s, d in SHAPES)
    if mode == "typed":
        pool = BufferPool(SHAPES[0][0], SHAPES[0][1], 4, backend)
    elif mode == "flexible":
        pool = BufferPool.flexible(biggest, 4, backend)
    else:
        pool = BufferPool.flexible(4096, 4, backend)
    bus = Bus(tempfile.mkdtemp(prefix="nc-shape-", dir="/tmp" if os.path.isdir("/tmp") else None))
    pub = bus.publisher("t", pool)
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    proc = ctx.Process(target=_subscriber, args=(pub.address, q))
    proc.start()
    assert q.get(timeout=60) == "ready"
    pub.wait_subscribers(1)
    lat, grow_ms = [], []
    try:
        for i in range(iters):
            shape, dtype = SHAPES[0] if mode == "typed" else SHAPES[i % len(SHAPES)]
            if mode == "grow":
                t0 = time.perf_counter()
                if pub.ensure_capacity(_nbytes(shape, dtype)):
                    grow_ms.append((time.perf_counter() - t0) * 1e3)
            t0 = time.perf_counter()
            slot = pub.acquire()
            pub.pool.tensor(slot, shape, dtype).reshape(-1)[0] = (pub.pool._seq + 1) % 100 + 1
            pub.publish(slot, shape, dtype)
            pub.flush(60)
            lat.append((time.perf_counter() - t0) * 1e6)
    finally:
        pub.close()
        pub.pool.close()
    res = q.get(timeout=60)
    proc.join(30)
    lat = lat[5:]
    return {
        "median_us": round(statistics.median(lat), 1),
        "p95_us": round(sorted(lat)[int(len(lat) * 0.95)], 1),
        "errors": res["bad"],
        "pool_switches": res["switches"],
        "grow_ms": [round(x, 2) for x in grow_ms],
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--iters", type=int, default=300)
    ap.add_argument("--modes", default="typed,flexible,grow")
    ap.add_argument("--out", default="shape_results.json")
    a = ap.parse_args()
    env = {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "platform": platform.platform(),
        "device": a.device,
        "cpus": os.cpu_count(),
    }
    results = {m: run(m, a.iters, a.device) for m in a.modes.split(",")}
    base = results.get("typed", {}).get("median_us")
    print(
        f"shape bench ({a.device}, {a.iters} frames)\n  {'mode':9s} {'median us':>10s} {'p95 us':>8s} "
        f"{'vs typed':>8s} {'errors':>6s}  grows (ms)"
    )
    for m, r in results.items():
        rel = f"{r['median_us'] / base:.2f}x" if base else "-"
        print(f"  {m:9s} {r['median_us']:10.1f} {r['p95_us']:8.1f} {rel:>8s} {r['errors']:6d}  {r['grow_ms']}")
    with open(a.out, "w") as fh:
        json.dump({"env": env, "results": results}, fh, indent=2)
    return 0 if all(r["errors"] == 0 for r in results.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
