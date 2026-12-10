#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2026 muskec06
"""Phase 0 gate: the end-to-end target of phase 0, checked in one run.

1. A three plugin chain (examples/chain) runs and every frame arrives correct.
2. The middle plugin is killed (SIGKILL): the host stays up, the neighbours keep
   their processes, the plugin is restarted and frames flow again, correct.
3. No slot leaks: after the middle plugin is stopped, nothing stays in flight.
4. With --bench <results json>: GPU sharing had no errors and the socket copy is
   at least 5x slower than gpu_ipc.

Prints a table, writes --out JSON, exits 0 only if every check passed.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import signal
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CHAIN = ROOT / "examples" / "chain"


def wait_for(cond, timeout: float):  # type: ignore[no-untyped-def]
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        v = cond()
        if v:
            return v
        time.sleep(0.05)
    return None


def read_sink(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def check_chain(device: str, shape: list[int], frames_before: int, frames_after: int, timeout: float) -> dict:
    from nodecage.host import Host, PluginState
    from nodecage.manifest import check_chain, discover

    backend = "cuda" if device.startswith("cuda") else "shm"
    run_dir = Path(tempfile.mkdtemp(prefix="nc-gate-", dir="/tmp" if os.path.isdir("/tmp") else None))
    out = run_dir / "sink.jsonl"
    res: dict = {"device": device, "shape": shape, "checks": {}}
    checks = res["checks"]
    manifests = {
        m.name: m.with_overrides(
            shape=tuple(shape), backend=backend, args={"out": str(out)} if m.name == "sink" else None
        )
        for m in discover(CHAIN)
    }
    check_chain(list(manifests.values()))

    with Host(run_dir) as host:
        src = host.spawn_manifest(manifests["source"])
        mid = host.spawn_manifest(manifests["transform"])
        snk = host.spawn_manifest(manifests["sink"])
        t0 = time.monotonic()
        for name in ("source", "transform", "sink"):
            host.wait_running(name, timeout)
        res["startup_s"] = round(time.monotonic() - t0, 2)
        pids = (src.pid, mid.pid, snk.pid)

        got = wait_for(lambda: len(read_sink(out)) >= frames_before, timeout)
        checks["chain_runs"] = bool(got)
        rows = read_sink(out)
        if len(rows) >= 2:
            span = rows[-1]["t"] - rows[0]["t"]
            res["fps_before_kill"] = round((len(rows) - 1) / span, 1) if span > 0 else None

        # kill the middle plugin the hard way
        n_at_kill = len(rows)
        assert mid.pid is not None
        os.kill(mid.pid, signal.SIGKILL)
        t_kill = time.monotonic()
        restarted = wait_for(lambda: mid.restarts >= 1 and mid.state is PluginState.RUNNING, timeout)
        checks["middle_restarted"] = bool(restarted)
        flowing = wait_for(lambda: len(read_sink(out)) >= n_at_kill + frames_after, timeout)
        checks["stream_resumed"] = bool(flowing)
        if flowing:
            after = read_sink(out)[n_at_kill:]
            res["recovery_s"] = round(after[0]["t"] - t_kill, 2) if after else None
        checks["host_alive"] = host._monitor.is_alive()
        checks["neighbours_untouched"] = (
            src.pid == pids[0] and snk.pid == pids[2] and src.restarts == 0 and snk.restarts == 0
        )

        rows = read_sink(out)
        nums = [r["n"] for r in rows]
        checks["data_correct"] = bool(rows) and all(r["ok"] for r in rows)
        checks["in_order_no_duplicates"] = nums == sorted(set(nums))
        res["frames"] = len(rows)
        # frames the source produced while nobody consumed them (restart window); not bus loss
        res["frame_gap_around_kill"] = (max(nums) - min(nums) + 1 - len(nums)) if nums else None

        host.stop("transform")
        st = wait_for(
            lambda: (
                (s := host.status("source"))
                and s["outputs"]["frames"]["subscribers"] == 0
                and s["outputs"]["frames"]["in_flight"] == 0
                and s
            ),
            timeout,
        )
        checks["no_slot_leak"] = bool(st)
        if not all(checks.values()):
            res["logs"] = {n: host.tail(n, 10) for n in ("source", "transform", "sink")}
    return res


def check_bench(path: Path) -> dict:
    data = json.loads(path.read_text())
    r = data["results"]
    gi, sc = r.get("gpu_ipc", {}), r.get("socket_copy", {})
    res: dict = {"file": str(path), "device": data["env"].get("device"), "gpu": data["env"].get("gpu"), "checks": {}}
    res["checks"]["gpu_ipc_no_errors"] = "failed" not in gi and gi.get("errors") == 0
    res["checks"]["bus_no_errors"] = "failed" not in r.get("bus", {}) and r.get("bus", {}).get("errors") == 0
    if "median_ms" in gi and "median_ms" in sc:
        res["socket_over_gpu_ipc"] = round(sc["median_ms"] / gi["median_ms"], 1)
        res["checks"]["socket_copy_at_least_5x"] = res["socket_over_gpu_ipc"] >= 5
    else:
        res["checks"]["socket_copy_at_least_5x"] = False
    return res


def main() -> int:
    ap = argparse.ArgumentParser(description="Phase 0 gate")
    ap.add_argument("--device", default="cpu", help="cpu or cuda")
    ap.add_argument("--shape", default="3,256,256")
    ap.add_argument("--frames-before", type=int, default=100)
    ap.add_argument("--frames-after", type=int, default=100)
    ap.add_argument("--timeout", type=float, default=120.0)
    ap.add_argument("--bench", type=Path, help="bench results JSON to check (GPU run)")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()

    report: dict = {"python": sys.version.split()[0], "platform": platform.platform()}
    report["chain"] = check_chain(
        args.device, [int(x) for x in args.shape.split(",")], args.frames_before, args.frames_after, args.timeout
    )
    if args.bench:
        report["bench"] = check_bench(args.bench)
    checks = {f"chain.{k}": v for k, v in report["chain"]["checks"].items()}
    if "bench" in report:
        checks.update({f"bench.{k}": v for k, v in report["bench"]["checks"].items()})
    report["passed"] = all(checks.values())

    print(f"Phase 0 gate ({args.device}, shape {args.shape})")
    for k, v in checks.items():
        print(f"  {'PASS' if v else 'FAIL'}  {k}")
    for k in ("startup_s", "fps_before_kill", "recovery_s", "frames", "frame_gap_around_kill"):
        print(f"  {k:24s} {report['chain'].get(k)}")
    if "bench" in report:
        print(f"  {'socket_over_gpu_ipc':24s} {report['bench'].get('socket_over_gpu_ipc')}")
    print(f"gate: {'PASS' if report['passed'] else 'FAIL'}")
    if args.out:
        args.out.write_text(json.dumps(report, indent=2))
        print(f"saved {args.out}")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
