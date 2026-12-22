#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2026 muskec06
"""vram_bench.py - two models that do not fit together, run through the VRAM broker.

Chain (examples/vram): this process publishes frames -> big_a -> big_b -> result.
Each big model = real network + ballast. Two runs:
  unlimited  broker budget large enough for both: both stay loaded (baseline)
  budget     broker budget too small for both: they take turns (load/unload)
Reports frames/s, wrong results, loads/unloads and load time per plugin, broker
peak reservation and the device memory actually in use (sampled every 20 ms).
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import platform
import sys
import tempfile
import threading
import time
import traceback
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
VRAM = ROOT / "examples" / "vram"


class MemSampler:
    def __init__(self, device: str) -> None:
        self.device = device
        self.peak_mb = 0.0
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._run, daemon=True)

    def used_mb(self) -> float:
        if not self.device.startswith("cuda"):
            return 0.0
        free, total = torch.cuda.mem_get_info()
        return (total - free) / 2**20

    def _run(self) -> None:
        while not self._stop.wait(0.02):
            self.peak_mb = max(self.peak_mb, self.used_mb())

    def __enter__(self) -> MemSampler:
        self._t.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self._stop.set()
        self._t.join(2)


def manifests(cfg: dict) -> dict:
    from nodecage.manifest import discover

    s = cfg["size"]
    shapes = {"frames": (s, s, 3), "logits": (21, s, s), "result": (4,)}
    backend = "cuda" if cfg["device"].startswith("cuda") else "shm"
    out = {}
    for m in discover(VRAM):
        ins = tuple(dataclasses.replace(i, shape=shapes[i.topic]) for i in m.inputs)
        outs = tuple(dataclasses.replace(o, shape=shapes[o.topic], backend=backend) for o in m.outputs)
        args = {**m.args, "model": cfg["model"], "ballast_mb": cfg["ballast_mb"], "cpu": backend == "shm"}
        out[m.name] = dataclasses.replace(m, inputs=ins, outputs=outs, args=args, vram_mb=cfg["vram_mb"])
    return out


def run(cfg: dict, budget_mb: int) -> dict:
    from nodecage.bus import Bus
    from nodecage.host import Host
    from nodecage.pool import BufferPool

    dev, s = cfg["device"], cfg["size"]
    backend = "cuda" if dev.startswith("cuda") else "shm"
    ms = manifests(cfg)
    run_dir = Path(tempfile.mkdtemp(prefix="nc-vram-", dir="/tmp" if os.path.isdir("/tmp") else None))
    pool = BufferPool((s, s, 3), "uint8", 4, backend, device=dev)
    base_mb = MemSampler(dev).used_mb()
    res: dict = {"budget_mb": budget_mb}
    with (
        MemSampler(dev) as mem,
        Host(run_dir, vram_budget_mb=budget_mb, context_mb=cfg["context_mb"], quantum_s=cfg["quantum"]) as host,
    ):
        bus = Bus(run_dir)
        pub = bus.publisher("frames", pool)
        host.spawn_manifest(ms["big_a"])
        host.spawn_manifest(ms["big_b"])
        sub = bus.subscribe("result", timeout=300)
        pub.wait_subscribers(1, timeout=300)
        deadline = time.monotonic() + 300
        while ((host.status("big_a") or {}).get("outputs", {}).get("logits", {}).get("subscribers", 0)) < 1:
            if time.monotonic() > deadline:
                raise RuntimeError("big_b did not subscribe to logits")
            time.sleep(0.02)
        sent = done = errors = 0
        t0 = time.perf_counter()
        try:
            while done < cfg["frames"]:
                while sent - done < 4 and sent < cfg["frames"]:
                    slot = pub.acquire(timeout=300)
                    pool.tensor(slot).fill_(sent % 250 + 1)
                    pub.publish(slot)
                    sent += 1
                frame = sub.recv(timeout=300)
                if frame is None:
                    raise RuntimeError("big_b went away")
                errors += float(frame.tensor()[0]) != 1.0
                frame.ack()
                done += 1
            elapsed = time.perf_counter() - t0
            time.sleep(0.5)  # let the status files catch up
            res["fps"] = round(done / elapsed, 2)
            res["seconds"] = round(elapsed, 2)
            res["errors"] = errors
            res["plugins"] = {}
            for name in ("big_a", "big_b"):
                st = host.status(name) or {}
                loads = st.get("loads", 0)
                res["plugins"][name] = {
                    "loads": loads,
                    "unloads": st.get("unloads", 0),
                    "mean_load_s": round(st.get("load_s_total", 0) / loads, 3) if loads else None,
                    "restarts": host.plugins[name].restarts,
                }
            assert host.broker is not None
            res["broker"] = {
                "grants": host.broker.stats.grants,
                "evictions": host.broker.stats.evictions,
                "peak_reserved_mb": host.broker.stats.peak_reserved_mb,
            }
        finally:
            sub.close()
            pub.close()
    pool.close()
    res["device_base_mb"] = round(base_mb)
    res["device_peak_mb"] = round(mem.peak_mb)
    return res


def main() -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    ap.add_argument("--device", default=None)
    ap.add_argument("--model", default=None, help="tiny | deeplab-mbv3 | deeplab-r50 (default: deeplab-r50 on cuda)")
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--frames", type=int, default=60)
    ap.add_argument("--budget-mb", type=int, default=6000)
    ap.add_argument("--context-mb", type=int, default=300, help="charged per registered plugin (CUDA context)")
    ap.add_argument("--ballast-mb", type=int, default=None, help="default 3000 on cuda, 20 on cpu")
    ap.add_argument("--vram-mb", type=int, default=None, help="declared per model, default ballast + 500")
    ap.add_argument("--quantum", type=float, default=1.0, help="minimum residency before eviction (s)")
    ap.add_argument("--modes", default="unlimited,budget")
    ap.add_argument("--out", default="vram_results.json")
    a = ap.parse_args()
    device = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    if device == "cpu" and "OMP_NUM_THREADS" not in os.environ:
        os.environ["OMP_NUM_THREADS"] = "1"
        torch.set_num_threads(1)
    ballast = a.ballast_mb if a.ballast_mb is not None else (3000 if device.startswith("cuda") else 20)
    cfg = {
        "device": device,
        "model": a.model or ("deeplab-r50" if device.startswith("cuda") else "tiny"),
        "size": a.size if device.startswith("cuda") else min(a.size, 128),
        "frames": a.frames,
        "ballast_mb": ballast,
        "vram_mb": a.vram_mb if a.vram_mb is not None else ballast + 500,
        "context_mb": a.context_mb,
        "quantum": a.quantum,
        "budget_mb": a.budget_mb,
    }
    env = {"python": sys.version.split()[0], "torch": torch.__version__, "platform": platform.platform()}
    if device.startswith("cuda"):
        env["gpu"] = torch.cuda.get_device_name(0)
        env["vram_mb"] = torch.cuda.get_device_properties(0).total_memory // 2**20
    need_both = 2 * (cfg["vram_mb"] + cfg["context_mb"])
    print(f"vram: {cfg}\nenv: {env}\nboth models need {need_both} MB; budget {cfg['budget_mb']} MB")
    results: dict = {}
    for mode in a.modes.split(","):
        budget = 10**6 if mode == "unlimited" else cfg["budget_mb"]
        print(f"running {mode} (budget {budget} MB) ...", flush=True)
        try:
            results[mode] = run(cfg, budget)
        except Exception as exc:
            results[mode] = {"failed": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()}
    print(
        f"\n  {'mode':10s} {'fps':>7s} {'errors':>6s} {'loads a/b':>10s} {'load s a/b':>13s} "
        f"{'evict':>5s} {'reserved':>9s} {'dev peak':>9s}"
    )
    for mode, r in results.items():
        if "failed" in r:
            print(f"  {mode:10s} FAILED {r['failed']}")
            continue
        pa, pb = r["plugins"]["big_a"], r["plugins"]["big_b"]
        print(
            f"  {mode:10s} {r['fps']:7.2f} {r['errors']:6d} {pa['loads']:>4}/{pb['loads']:<5} "
            f"{pa['mean_load_s']!s:>6}/{pb['mean_load_s']!s:<6} {r['broker']['evictions']:5d} "
            f"{r['broker']['peak_reserved_mb']:9d} {r['device_peak_mb']:9d}"
        )
    with open(a.out, "w") as fh:
        json.dump({"env": env, "config": cfg, "results": results}, fh, indent=2)
    print(f"\nsaved {a.out}")
    return 1 if any("failed" in r or r.get("errors") for r in results.values()) else 0


if __name__ == "__main__":
    sys.exit(main())
