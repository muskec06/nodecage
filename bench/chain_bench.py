#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2026 muskec06
"""chain_bench.py - cost of isolation on a real model chain (examples/vision).

decode -> model -> post, three ways:
  inproc  one process, stages called in a row (no isolation, the baseline)
  bus     model and post are isolated plugins (nodecage host + bus, zero copy);
          this process decodes and receives the small result
  socket  model and post are isolated processes; every hop copies the tensor
          to host bytes, sends it over a Unix socket and copies it back

Per mode: latency (one frame in flight), throughput (up to --depth frames in
flight), wrong results, device memory in use. Overhead = (mode - inproc) / inproc.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import multiprocessing as mp
import os
import platform
import statistics
import sys
import tempfile
import time
import traceback
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
VISION = ROOT / "examples" / "vision"
sys.path.insert(0, str(VISION))
import stages  # noqa: E402


def sync(device: str) -> None:
    if device.startswith("cuda"):
        torch.cuda.synchronize()


def device_used_mb(device: str) -> float | None:
    if not device.startswith("cuda"):
        return None
    free, total = torch.cuda.mem_get_info()
    return round((total - free) / 2**20, 1)


def stats(lat_ns: list[int], n_tp: int, tp_s: float, errors: int, mem: float | None, setup_s: float) -> dict:
    ms = sorted(x / 1e6 for x in lat_ns)
    return {
        "latency_ms": round(statistics.median(ms), 3),
        "latency_p95_ms": round(ms[min(len(ms) - 1, int(len(ms) * 0.95))], 3),
        "throughput_fps": round(n_tp / tp_s, 1) if tp_s > 0 else None,
        "errors": errors,
        "device_used_mb": mem,
        "setup_s": round(setup_s, 2),
    }


# --------------------------------------------------------------------- inproc


def run_inproc(cfg: dict) -> dict:
    dev, h, w, name = cfg["device"], cfg["size"], cfg["size"], cfg["model"]
    t_setup = time.perf_counter()
    frame = torch.empty((h, w, 3), dtype=torch.uint8, device=dev)
    logits = torch.empty((stages.CLASSES, h, w), dtype=torch.float16, device=dev)
    stages.get_model(name, dev)
    setup_s = time.perf_counter() - t_setup
    errors, lat = 0, []
    for i in range(cfg["warmup"] + cfg["iters"]):
        t0 = time.perf_counter_ns()
        stages.decode(i, frame)
        stages.model(frame, name, logits)
        _, summary = stages.post(logits)  # .item()-like reads: synchronizes
        t1 = time.perf_counter_ns()
        errors += summary[0] != 1.0
        if i >= cfg["warmup"]:
            lat.append(t1 - t0)
    mem = device_used_mb(dev)
    total = sum(lat) / 1e9
    return stats(lat, len(lat), total, errors, mem, setup_s)


# ------------------------------------------------------------------------ bus


def _vision_manifests(cfg: dict, backend: str) -> dict:
    from nodecage.manifest import check_chain, discover

    sh = stages.shapes(cfg["size"], cfg["size"])
    out = {}
    for m in discover(VISION):
        ins = tuple(dataclasses.replace(i, shape=tuple(sh[i.topic][0])) for i in m.inputs)
        outs = tuple(dataclasses.replace(o, shape=tuple(sh[o.topic][0]), backend=backend) for o in m.outputs)
        args = {**m.args, "model": cfg["model"]} if m.name == "model" else m.args
        out[m.name] = dataclasses.replace(m, inputs=ins, outputs=outs, args=args)
    check_chain(list(out.values()))
    return out


def run_bus(cfg: dict) -> dict:
    from nodecage.bus import Bus
    from nodecage.host import Host
    from nodecage.pool import BufferPool

    dev = cfg["device"]
    backend = "cuda" if dev.startswith("cuda") else "shm"
    manifests = _vision_manifests(cfg, backend)
    run_dir = Path(tempfile.mkdtemp(prefix="nc-chain-", dir="/tmp" if os.path.isdir("/tmp") else None))
    t_setup = time.perf_counter()
    with Host(run_dir) as host:
        pool = BufferPool((cfg["size"], cfg["size"], 3), "uint8", 4, backend, device=dev)
        bus = Bus(run_dir)
        pub = bus.publisher("frames", pool)
        host.spawn_manifest(manifests["model"])
        host.spawn_manifest(manifests["post"])
        sub = bus.subscribe("result", timeout=120)
        pub.wait_subscribers(1, timeout=120)
        # every hop must have its subscriber before the first frame, or that frame is dropped
        deadline = time.monotonic() + 120
        while time.monotonic() < deadline:
            st = host.status("model") or {}
            if st.get("outputs", {}).get("logits", {}).get("subscribers", 0) >= 1:
                break
            time.sleep(0.02)
        else:
            raise RuntimeError("post plugin did not subscribe to logits in 120 s")
        setup_s = time.perf_counter() - t_setup
        errors, lat = 0, []
        try:
            for i in range(cfg["warmup"] + cfg["iters"]):  # latency: one frame in flight
                t0 = time.perf_counter_ns()
                slot = pub.acquire(timeout=120)
                stages.decode(i, pool.tensor(slot))
                pub.publish(slot)
                frame = sub.recv(timeout=120)
                assert frame is not None, "post plugin went away"
                ok = float(frame.tensor()[0]) == 1.0
                frame.ack()
                t1 = time.perf_counter_ns()
                errors += not ok
                if i >= cfg["warmup"]:
                    lat.append(t1 - t0)
            mem = device_used_mb(dev)
            sent = done = 0
            t0 = time.perf_counter()
            while done < cfg["iters"]:  # throughput: up to depth frames in flight
                while sent - done < cfg["depth"] and sent < cfg["iters"]:
                    slot = pub.acquire(timeout=120)
                    stages.decode(sent, pool.tensor(slot))
                    pub.publish(slot)
                    sent += 1
                frame = sub.recv(timeout=120)
                assert frame is not None, "post plugin went away"
                errors += float(frame.tensor()[0]) != 1.0
                frame.ack()
                done += 1
            tp_s = time.perf_counter() - t0
        finally:
            sub.close()
            pub.close()
            pool.close()
    return stats(lat, cfg["iters"], tp_s, errors, mem, setup_s)


# --------------------------------------------------------------------- socket


def _send(conn, t: torch.Tensor) -> None:  # type: ignore[no-untyped-def]
    conn.send_bytes(t.contiguous().cpu().numpy().data.cast("B"))


def _recv(conn, shape: tuple[int, ...], dtype: torch.dtype, dev: str) -> torch.Tensor | None:  # type: ignore[no-untyped-def]
    data = conn.recv_bytes()
    if not data:
        return None
    return torch.frombuffer(bytearray(data), dtype=dtype).view(shape).to(dev)


def _socket_model(conn_in, conn_out, cfg: dict) -> None:  # type: ignore[no-untyped-def]
    dev, s = cfg["device"], cfg["size"]
    logits = torch.empty((stages.CLASSES, s, s), dtype=torch.float16, device=dev)
    stages.get_model(cfg["model"], dev)
    conn_out.send_bytes(b"ready")
    while (frame := _recv(conn_in, (s, s, 3), torch.uint8, dev)) is not None:
        stages.model(frame, cfg["model"], logits)
        _send(conn_out, logits)
    conn_out.send_bytes(b"")


def _socket_post(conn_in, conn_out, cfg: dict) -> None:  # type: ignore[no-untyped-def]
    dev, s = cfg["device"], cfg["size"]
    if conn_in.recv_bytes() != b"ready":
        return
    conn_out.send(None)
    while (logits := _recv(conn_in, (stages.CLASSES, s, s), torch.float16, dev)) is not None:
        _, summary = stages.post(logits)
        conn_out.send(summary)
    conn_out.send("bye")


def run_socket(cfg: dict) -> dict:
    dev, s = cfg["device"], cfg["size"]
    ctx = mp.get_context("spawn")
    a_out, a_in = ctx.Pipe()  # bench -> model
    b_out, b_in = ctx.Pipe()  # model -> post
    c_out, c_in = ctx.Pipe()  # post -> bench
    t_setup = time.perf_counter()
    pm = ctx.Process(target=_socket_model, args=(a_in, b_out, cfg), daemon=True)
    pp = ctx.Process(target=_socket_post, args=(b_in, c_out, cfg), daemon=True)
    pm.start()
    pp.start()
    try:
        if not c_in.poll(300):
            raise RuntimeError("socket chain did not start")
        c_in.recv()
        setup_s = time.perf_counter() - t_setup
        frame = torch.empty((s, s, 3), dtype=torch.uint8, device=dev)
        errors, lat = 0, []
        for i in range(cfg["warmup"] + cfg["iters"]):
            t0 = time.perf_counter_ns()
            stages.decode(i, frame)
            _send(a_out, frame)
            summary = c_in.recv()
            t1 = time.perf_counter_ns()
            errors += summary[0] != 1.0
            if i >= cfg["warmup"]:
                lat.append(t1 - t0)
        mem = device_used_mb(dev)
        sent = done = 0
        t0 = time.perf_counter()
        while done < cfg["iters"]:
            while sent - done < cfg["depth"] and sent < cfg["iters"]:
                stages.decode(sent, frame)
                _send(a_out, frame)
                sent += 1
            errors += c_in.recv()[0] != 1.0
            done += 1
        tp_s = time.perf_counter() - t0
        a_out.send_bytes(b"")
        if c_in.poll(30):
            c_in.recv()
    finally:
        for p in (pm, pp):
            p.join(10)
            if p.is_alive():
                p.kill()
    return stats(lat, cfg["iters"], tp_s, errors, mem, setup_s)


MODES = {"inproc": run_inproc, "bus": run_bus, "socket": run_socket}


def main() -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    ap.add_argument("--device", default=None, help="cuda or cpu (default: cuda if available)")
    ap.add_argument("--model", default=None, help="tiny | deeplab-mbv3 | deeplab-r50 (default: tiny on cpu)")
    ap.add_argument("--size", type=int, default=512, help="frame height and width")
    ap.add_argument("--iters", type=int, default=100)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--depth", type=int, default=3, help="frames in flight for the throughput run")
    ap.add_argument("--modes", default=",".join(MODES))
    ap.add_argument("--out", default="chain_results.json")
    args = ap.parse_args()
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    if device == "cpu" and "OMP_NUM_THREADS" not in os.environ:
        # one thread per process: otherwise 3 processes x N threads fight over the cores and the
        # comparison measures oversubscription, not isolation (inherited by every child process)
        os.environ["OMP_NUM_THREADS"] = "1"
        torch.set_num_threads(1)
    cfg = {
        "device": device,
        "model": args.model or ("deeplab-mbv3" if device.startswith("cuda") else "tiny"),
        "size": args.size,
        "iters": args.iters,
        "warmup": args.warmup,
        "depth": args.depth,
    }
    env = {"python": sys.version.split()[0], "torch": torch.__version__, "platform": platform.platform()}
    if device.startswith("cuda"):
        env["gpu"] = torch.cuda.get_device_name(0)
        env["vram_mb"] = torch.cuda.get_device_properties(0).total_memory // 2**20
    print(f"chain: {cfg}\nenv: {env}")
    results: dict = {}
    for name in args.modes.split(","):
        print(f"running {name} ...", flush=True)
        try:
            results[name] = MODES[name](cfg)
        except Exception as exc:  # one broken mode must not hide the others
            results[name] = {"failed": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()}
    base = results.get("inproc", {}).get("latency_ms")
    print(f"\n  {'mode':8s} {'lat ms':>8s} {'p95 ms':>8s} {'overhead':>9s} {'fps':>8s} {'dev MB':>8s} {'errors':>6s}")
    for name, r in results.items():
        if "failed" in r:
            print(f"  {name:8s} FAILED {r['failed']}")
            continue
        if base and name != "inproc":
            r["overhead_pct"] = round((r["latency_ms"] - base) / base * 100, 1)
        ov = f"{r['overhead_pct']:+.1f}%" if "overhead_pct" in r else "-"
        print(
            f"  {name:8s} {r['latency_ms']:8.2f} {r['latency_p95_ms']:8.2f} {ov:>9s} "
            f"{r['throughput_fps'] or 0:8.1f} {r['device_used_mb'] or 0:8.0f} {r['errors']:6d}"
        )
    with open(args.out, "w") as fh:
        json.dump({"env": env, "config": cfg, "results": results}, fh, indent=2)
    print(f"\nsaved {args.out}")
    bad = [n for n, r in results.items() if "failed" in r or r.get("errors")]
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
