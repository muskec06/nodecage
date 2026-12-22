# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2026 muskec06
# pyright: reportMissingImports=false
"""Where does a service call's time go?

A nodecage service is called with a logits-sized tensor (151936 float32 = 600 KB, as in
bench/llm_pipeline.py's guard) in several variants; the handler reports its own time, so
per call: overhead = total - handler. Variants:

  empty       no tensor, handler returns 0
  touch-none  tensor sent, handler ignores it (transport only)
  gpu-argmax  handler runs argmax on the device and reads the int (one kernel + sync)
  cpu-argmax  handler copies the tensor to the CPU first, then argmax
  busy-*      the caller queues ~N ms of GPU work right before each call (like a decoding step)

The same handlers run in-process as the baseline. On CUDA, two processes alternating on one GPU
pay a context switch (time slicing) unless MPS is running; `--note mps` labels such a run.

    python bench/rpc_bench.py --device cuda --out results/<date>-rpc-t4.json
"""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

BENCH = Path(__file__).resolve().parent
VOCAB = 151936


def make(args: dict[str, Any]):  # type: ignore[no-untyped-def]
    """Service entry: {"op", "x"?} -> {"r": int, "handler_ms": float}."""
    import torch

    def handler(value: dict[str, Any]) -> dict[str, Any]:
        t0 = time.perf_counter()
        op, x = value["op"], value.get("x", 0)
        if op in ("empty", "touch-none"):
            r = 0
        elif op == "gpu-argmax":
            r = int(torch.argmax(x))
        elif op == "cpu-argmax":
            r = int(torch.argmax(x.cpu()))
        else:
            raise ValueError(op)
        return {"r": r, "handler_ms": (time.perf_counter() - t0) * 1000}

    return handler


def _busy(dev: str, ms: float, a: Any) -> None:
    """Queue roughly ``ms`` of GPU work without waiting for it (a decoding step stand-in)."""
    import torch

    if dev != "cuda" or ms <= 0:
        return
    n = max(1, int(ms / _busy.unit_ms))  # type: ignore[attr-defined]
    for _ in range(n):
        torch.mm(a, a)


def main() -> None:
    import torch

    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--busy-ms", type=float, default=30.0)
    ap.add_argument("--note", default="")
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    dev = a.device
    sys.path.insert(0, str(BENCH))
    from nodecage import rpc
    from nodecage.host import Host

    x = torch.randn(VOCAB, device=dev)
    mat = torch.randn(1024, 1024, device=dev)
    if dev == "cuda":  # calibrate one 1024^3 matmul
        torch.mm(mat, mat)
        torch.cuda.synchronize()
        t = time.perf_counter()
        for _ in range(20):
            torch.mm(mat, mat)
        torch.cuda.synchronize()
        _busy.unit_ms = (time.perf_counter() - t) / 20 * 1000  # type: ignore[attr-defined]
    local = make({})
    host = Host(Path(tempfile.mkdtemp(prefix="rpcbench-")), pythonpath=[str(BENCH)])
    host.spawn("svc", "rpc_bench:make", service=True)
    host.wait_ready("svc", timeout=300)
    client = rpc.Client.connect(host.service_address("svc"))

    variants: list[tuple[str, str, bool, float]] = [  # name, op, send tensor, busy ms before
        ("empty", "empty", False, 0),
        ("touch-none", "touch-none", True, 0),
        ("gpu-argmax", "gpu-argmax", True, 0),
        ("cpu-argmax", "cpu-argmax", True, 0),
    ]
    if dev == "cuda":
        variants += [
            ("busy-touch-none", "touch-none", True, a.busy_ms),
            ("busy-gpu-argmax", "gpu-argmax", True, a.busy_ms),
        ]
    results: dict[str, Any] = {}
    for name, op, send, busy in variants:
        row: dict[str, Any] = {}
        for where in ("inprocess", "nodecage"):
            tot, hnd, pre = [], [], []
            for i in range(a.iters + 10):
                if dev == "cuda":
                    torch.cuda.synchronize()
                _busy(dev, busy, mat)
                value = {"op": op, "x": x} if send else {"op": op}
                t0 = time.perf_counter()
                if where == "inprocess":
                    out = local(value)
                else:
                    out = client.call(value).value
                t1 = time.perf_counter()
                if dev == "cuda":  # what was left of the queued work after the call returned
                    torch.cuda.synchronize()
                t2 = time.perf_counter()
                if i >= 10:  # warm-up
                    tot.append((t1 - t0) * 1000)
                    hnd.append(out["handler_ms"])
                    pre.append((t2 - t1) * 1000)
            row[where] = {
                "total_ms": round(statistics.median(tot), 3),
                "handler_ms": round(statistics.median(hnd), 3),
                "overhead_ms": round(statistics.median([t - h for t, h in zip(tot, hnd, strict=True)]), 3),
                "p90_total_ms": round(sorted(tot)[int(0.9 * len(tot))], 3),
                "gpu_left_after_ms": round(statistics.median(pre), 3),
            }
        row["extra_vs_inprocess_ms"] = round(row["nodecage"]["total_ms"] - row["inprocess"]["total_ms"], 3)
        results[name] = row
        n, p = row["nodecage"], row["inprocess"]
        print(
            f"{name:18s} inproc {p['total_ms']:8.3f} ms (handler {p['handler_ms']:.3f}) | "
            f"nodecage {n['total_ms']:8.3f} ms (handler {n['handler_ms']:.3f}, overhead {n['overhead_ms']:.3f}) "
            f"| +{row['extra_vs_inprocess_ms']:.3f} ms",
            flush=True,
        )
    client.close()
    host.close()
    summary = {
        "env": {
            "device": dev,
            "gpu": torch.cuda.get_device_name(0) if dev == "cuda" else None,
            "cpu": platform.processor() or platform.machine(),
            "torch": torch.__version__,
            "iters": a.iters,
            "busy_ms": a.busy_ms if dev == "cuda" else 0,
            "busy_unit_ms": round(getattr(_busy, "unit_ms", 0.0), 3),
            "note": a.note,
            "tensor_bytes": VOCAB * 4,
        },
        "results": results,
    }
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(summary, indent=2) + "\n")
        print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
