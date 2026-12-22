#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2026 muskec06
"""
gpu_bus_bench.py - first proof-of-concept measurement for the plugin bus.

Question it answers: what does it cost to hand one large tensor from one
plugin to another, depending on how the two plugins are isolated?

Modes (each one: producer writes a frame on the device, consumer ends up
with the frame on the device and reads one element back to verify it):

  inproc       same process, pass a reference            (no isolation, floor)
  gpu_ipc      two processes, buffer pool shared once,
               only a small descriptor crosses per frame (the proposed design)
  shm_copy     two processes, device -> host shared memory -> device
  bus          like gpu_ipc, but through nodecage.bus (topic pub/sub, acks,
               generation check); must stay close to gpu_ipc
  socket_copy  two processes, device -> bytes over localhost TCP -> device
               (lower bound for a container + RPC boundary: no protobuf,
               no container network)

With --device cpu the same code paths run on host memory, which is only
useful to check that the harness itself works.

Usage:
  python gpu_bus_bench.py                 # 4K RGBA frame, CUDA if available
  python gpu_bus_bench.py --iters 500
  python gpu_bus_bench.py --shape 1,3,1024,1024 --dtype float32
"""

import argparse
import json
import platform
import statistics
import sys
import time
import traceback
from multiprocessing import shared_memory
from multiprocessing.connection import Client, Listener

import numpy as np
import torch
import torch.multiprocessing as mp

POOL_SIZE = 4
AUTHKEY = b"gpu-bus-bench"


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------


def sync(device):
    if device.startswith("cuda"):
        torch.cuda.synchronize()


def first_value(t):
    """Read one element back to the host; forces the data to really exist."""
    return int(t.reshape(-1)[0].item())


def frame_value(i):
    # never 0, so an all-zero buffer (a known failure of GPU sharing on
    # some platforms) is always detected as an error
    return (i % 250) + 1


def summarize(samples_ns, errors, nbytes, setup_ms):
    ms = sorted(s / 1e6 for s in samples_ns)
    med = statistics.median(ms)
    p95 = ms[min(len(ms) - 1, int(len(ms) * 0.95))]
    return {
        "median_ms": med,
        "p95_ms": p95,
        "min_ms": ms[0],
        "mb_per_s": (nbytes / 1e6) / (med / 1e3) if med > 0 else float("inf"),
        "errors": errors,
        "setup_ms": setup_ms,
        "iters": len(ms),
    }


# --------------------------------------------------------------------------
# mode: inproc
# --------------------------------------------------------------------------


def run_inproc(cfg):
    dev, shape, dtype = cfg["device"], cfg["shape"], cfg["dtype"]
    pool = [torch.empty(shape, dtype=dtype, device=dev) for _ in range(POOL_SIZE)]
    samples, errors = [], 0
    for i in range(cfg["warmup"] + cfg["iters"]):
        v = frame_value(i)
        t0 = time.perf_counter_ns()
        buf = pool[i % POOL_SIZE]
        buf.fill_(v)
        sync(dev)
        got = first_value(buf)  # "consumer" in the same process
        t1 = time.perf_counter_ns()
        if got != v:
            errors += 1
        if i >= cfg["warmup"]:
            samples.append(t1 - t0)
    return samples, errors, 0.0


# --------------------------------------------------------------------------
# mode: gpu_ipc  (shared buffer pool + descriptor passing)
# --------------------------------------------------------------------------


def _ipc_consumer(conn, queue):
    pool = queue.get()  # device handles are opened here, once
    conn.send("ready")
    while True:
        msg = conn.recv()
        if msg is None:
            break
        idx = msg
        conn.send(first_value(pool[idx]))
    del pool
    conn.send("bye")


def run_gpu_ipc(cfg):
    dev, shape, dtype = cfg["device"], cfg["shape"], cfg["dtype"]
    ctx = mp.get_context("spawn")
    parent, child = ctx.Pipe()
    queue = ctx.Queue()
    proc = ctx.Process(target=_ipc_consumer, args=(child, queue), daemon=True)
    proc.start()

    pool = [torch.empty(shape, dtype=dtype, device=dev) for _ in range(POOL_SIZE)]
    if not dev.startswith("cuda"):
        for t in pool:
            t.share_memory_()

    t_setup = time.perf_counter_ns()
    queue.put(pool)
    if not parent.poll(120):
        proc.kill()
        raise RuntimeError("consumer did not open the shared buffers in 120 s")
    parent.recv()
    setup_ms = (time.perf_counter_ns() - t_setup) / 1e6

    samples, errors = [], 0
    phases = {"fill": [], "sync": [], "round_trip": []}
    cfg.setdefault("phases", {})["gpu_ipc"] = phases
    for i in range(cfg["warmup"] + cfg["iters"]):
        v = frame_value(i)
        idx = i % POOL_SIZE
        t0 = time.perf_counter_ns()
        pool[idx].fill_(v)
        tf = time.perf_counter_ns()
        sync(dev)  # data must be complete before the
        ts = time.perf_counter_ns()
        parent.send(idx)  # descriptor leaves this process
        got = parent.recv()
        t1 = time.perf_counter_ns()
        if got != v:
            errors += 1
        if i >= cfg["warmup"]:
            samples.append(t1 - t0)
            for k, d in zip(phases, (tf - t0, ts - tf, t1 - ts), strict=True):
                phases[k].append(d)

    parent.send(None)
    if parent.poll(30):
        parent.recv()  # consumer released its handles
    proc.join(30)
    del pool
    return samples, errors, setup_ms


# --------------------------------------------------------------------------
# mode: bus  (nodecage.bus: pool shared once, descriptor + ack per frame)
# --------------------------------------------------------------------------


def _bus_consumer(run_dir, out):
    from nodecage.bus import Bus

    errors = 0
    with Bus(run_dir).subscribe("bench") as sub:
        while (frame := sub.recv()) is not None:
            if first_value(frame.tensor()) != frame_value(frame.seq - 1):
                errors += 1
            frame.ack()
    out.send(errors)


def run_bus(cfg):
    import shutil
    import tempfile

    from nodecage.bus import Bus
    from nodecage.pool import BufferPool

    dev, shape = cfg["device"], cfg["shape"]
    dtype_name = str(cfg["dtype"]).removeprefix("torch.")
    run_dir = tempfile.mkdtemp(prefix="nodecage-bench-")
    ctx = mp.get_context("spawn")
    parent, child = ctx.Pipe()
    backend = "cuda" if dev.startswith("cuda") else "shm"
    pool = BufferPool(shape, dtype_name, POOL_SIZE, backend, device=dev)
    pub = Bus(run_dir).publisher("bench", pool)
    proc = ctx.Process(target=_bus_consumer, args=(run_dir, child), daemon=True)
    try:
        t_setup = time.perf_counter_ns()
        proc.start()
        pub.wait_subscribers(1, timeout=120)
        setup_ms = (time.perf_counter_ns() - t_setup) / 1e6

        samples = []
        phases = {"acquire": [], "fill": [], "publish": [], "wait_ack": []}
        for i in range(cfg["warmup"] + cfg["iters"]):
            t0 = time.perf_counter_ns()
            slot = pub.acquire()
            ta = time.perf_counter_ns()
            pool.tensor(slot).fill_(frame_value(i))
            tf = time.perf_counter_ns()
            pub.publish(slot)  # syncs the device before sending
            tp = time.perf_counter_ns()
            pub.flush()  # wait for the ack: same round trip as gpu_ipc
            t1 = time.perf_counter_ns()
            if i >= cfg["warmup"]:
                samples.append(t1 - t0)
                for k, v in zip(phases, (ta - t0, tf - ta, tp - tf, t1 - tp), strict=True):
                    phases[k].append(v)
        cfg.setdefault("phases", {})["bus"] = phases
        pub.close()
        errors = parent.recv() if parent.poll(30) else cfg["iters"]
        proc.join(30)
    finally:
        pub.close()
        pool.close()
        if proc.is_alive():
            proc.kill()
        shutil.rmtree(run_dir, ignore_errors=True)
    return samples, errors, setup_ms


# --------------------------------------------------------------------------
# mode: shm_copy  (device -> host shared memory -> device)
# --------------------------------------------------------------------------


def _shm_consumer(conn, shm_name, shape, np_dtype, dev):
    shm = shared_memory.SharedMemory(name=shm_name)
    host = np.ndarray(shape, dtype=np_dtype, buffer=shm.buf)
    conn.send("ready")
    while True:
        msg = conn.recv()
        if msg is None:
            break
        t = torch.from_numpy(host).to(dev, copy=True)
        conn.send(first_value(t))
    del host
    shm.close()


def run_shm_copy(cfg):
    dev, shape, dtype = cfg["device"], cfg["shape"], cfg["dtype"]
    np_dtype = torch.empty(0, dtype=dtype).numpy().dtype
    nbytes = cfg["nbytes"]
    ctx = mp.get_context("spawn")
    shm = shared_memory.SharedMemory(create=True, size=nbytes)
    try:
        host = np.ndarray(shape, dtype=np_dtype, buffer=shm.buf)
        host_t = torch.from_numpy(host)
        parent, child = ctx.Pipe()
        proc = ctx.Process(target=_shm_consumer, args=(child, shm.name, shape, np_dtype, dev), daemon=True)
        t_setup = time.perf_counter_ns()
        proc.start()
        if not parent.poll(120):
            proc.kill()
            raise RuntimeError("consumer did not start in 120 s")
        parent.recv()
        setup_ms = (time.perf_counter_ns() - t_setup) / 1e6

        src = torch.empty(shape, dtype=dtype, device=dev)
        samples, errors = [], 0
        for i in range(cfg["warmup"] + cfg["iters"]):
            v = frame_value(i)
            t0 = time.perf_counter_ns()
            src.fill_(v)
            host_t.copy_(src)  # device -> shared host memory
            parent.send(1)
            got = parent.recv()
            t1 = time.perf_counter_ns()
            if got != v:
                errors += 1
            if i >= cfg["warmup"]:
                samples.append(t1 - t0)
        parent.send(None)
        proc.join(30)
        del host_t, host
    finally:
        shm.close()
        shm.unlink()
    return samples, errors, setup_ms


# --------------------------------------------------------------------------
# mode: socket_copy  (device -> bytes over localhost TCP -> device)
# --------------------------------------------------------------------------


def _socket_consumer(address, shape, np_dtype, dev):
    conn = Client(address, authkey=AUTHKEY)
    conn.send("ready")
    while True:
        data = conn.recv_bytes()
        if len(data) == 0:
            break
        host = np.frombuffer(data, dtype=np_dtype).reshape(shape)
        t = torch.from_numpy(host.copy()).to(dev)
        conn.send(first_value(t))
    conn.close()


def run_socket_copy(cfg):
    dev, shape, dtype = cfg["device"], cfg["shape"], cfg["dtype"]
    np_dtype = torch.empty(0, dtype=dtype).numpy().dtype
    ctx = mp.get_context("spawn")
    listener = Listener(("127.0.0.1", 0), authkey=AUTHKEY)
    proc = ctx.Process(target=_socket_consumer, args=(listener.address, shape, np_dtype, dev), daemon=True)
    t_setup = time.perf_counter_ns()
    proc.start()
    conn = listener.accept()
    conn.recv()
    setup_ms = (time.perf_counter_ns() - t_setup) / 1e6

    src = torch.empty(shape, dtype=dtype, device=dev)
    samples, errors = [], 0
    for i in range(cfg["warmup"] + cfg["iters"]):
        v = frame_value(i)
        t0 = time.perf_counter_ns()
        src.fill_(v)
        payload = src.cpu().numpy()  # device -> host
        conn.send_bytes(payload.data.cast("B"))
        got = conn.recv()
        t1 = time.perf_counter_ns()
        if got != v:
            errors += 1
        if i >= cfg["warmup"]:
            samples.append(t1 - t0)
    conn.send_bytes(b"")
    proc.join(30)
    conn.close()
    listener.close()
    return samples, errors, setup_ms


MODES = {
    "inproc": run_inproc,
    "gpu_ipc": run_gpu_ipc,
    "bus": run_bus,
    "shm_copy": run_shm_copy,
    "socket_copy": run_socket_copy,
}


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------


def environment(device):
    env = {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "platform": platform.platform(),
        "wsl": "microsoft" in platform.release().lower(),
        "device": device,
    }
    if device.startswith("cuda"):
        env["gpu"] = torch.cuda.get_device_name(0)
        env["cuda"] = torch.version.cuda
        env["vram_mb"] = torch.cuda.get_device_properties(0).total_memory // (1 << 20)
    return env


def main():
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    ap.add_argument("--device", default=None, help="cuda or cpu (default: cuda if available)")
    ap.add_argument("--shape", default="2160,3840,4", help="tensor shape, default one 4K RGBA frame")
    ap.add_argument("--dtype", default="uint8", choices=["uint8", "float32"])
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--modes", default=",".join(MODES), help="comma separated subset")
    ap.add_argument("--out", default="gpu_bus_results.json")
    args = ap.parse_args()

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    shape = tuple(int(x) for x in args.shape.split(","))
    dtype = getattr(torch, args.dtype)
    nbytes = int(np.prod(shape)) * torch.empty(0, dtype=dtype).element_size()
    cfg = {
        "device": device,
        "shape": shape,
        "dtype": dtype,
        "nbytes": nbytes,
        "iters": args.iters,
        "warmup": args.warmup,
    }

    env = environment(device)
    print("Environment")
    for k, v in env.items():
        print(f"  {k:9s} {v}")
    print(
        f"  payload   {shape} {args.dtype} = {nbytes / 1e6:.1f} MB, "
        f"{args.iters} iterations after {args.warmup} warm-up\n"
    )
    if device == "cpu":
        print("  NOTE: running on CPU. This only checks the harness; the numbers say nothing about GPU sharing.\n")

    results = {}
    for name in args.modes.split(","):
        name = name.strip()
        if name not in MODES:
            print(f"unknown mode: {name}")
            continue
        print(f"running {name} ...", flush=True)
        try:
            samples, errors, setup_ms = MODES[name](cfg)
            results[name] = summarize(samples, errors, nbytes, setup_ms)
            if name in cfg.get("phases", {}):  # median microseconds per phase
                results[name]["phases_us"] = {
                    k: round(statistics.median(v) / 1e3, 1) for k, v in cfg["phases"][name].items() if v
                }
        except Exception as exc:  # one broken mode must not hide the others
            results[name] = {"failed": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()}

    base = results.get("inproc", {}).get("median_ms")
    print("\nResult (time per frame, lower is better)")
    print(
        f"  {'mode':12s} {'median ms':>10s} {'p95 ms':>9s} {'vs inproc':>10s} "
        f"{'MB/s':>9s} {'setup ms':>9s} {'errors':>7s}"
    )
    for name, r in results.items():
        if "failed" in r:
            print(f"  {name:12s} FAILED  {r['failed']}")
            continue
        ratio = f"{r['median_ms'] / base:.1f}x" if base else "-"
        print(
            f"  {name:12s} {r['median_ms']:10.3f} {r['p95_ms']:9.3f} {ratio:>10s} "
            f"{r['mb_per_s']:9.0f} {r['setup_ms']:9.1f} {r['errors']:7d}"
        )

    for name, r in results.items():
        if "phases_us" in r:
            print(f"  {name:12s} phases (median us): " + "  ".join(f"{k}={v}" for k, v in r["phases_us"].items()))

    bad = [n for n, r in results.items() if r.get("errors")]
    if bad:
        print(f"\n  WARNING: wrong data received in: {', '.join(bad)}. Timings of those modes are meaningless.")

    with open(args.out, "w") as fh:
        json.dump(
            {"env": env, "payload_bytes": nbytes, "shape": shape, "dtype": args.dtype, "results": results}, fh, indent=2
        )
    print(f"\nsaved {args.out}")


if __name__ == "__main__":
    main()
