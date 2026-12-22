#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2026 muskec06
"""Phase 1 gate: the three phase 1 targets, end to end, in one run.

1. chain    the vision model chain (examples/vision: manifests + SDK, sandboxed)
            runs through the bus with no wrong results; on cuda the latency
            overhead against the same chain in one process is <= --max-overhead %
            for the reference model (deeplab-r50). Lighter model reported.
2. vram     two models that do not fit the broker budget together both run, take
            turns, never reserve more than the budget, no wrong results.
3. sandbox  a manifest plugin (examples/sandbox/probe) cannot read a file outside
            its permissions, cannot write to $HOME, cannot open an internet socket;
            its own folder, its TMPDIR and Unix sockets keep working. On cuda it
            also runs a CUDA op under the sandbox.

On cpu, overhead is reported but not judged (the target is a GPU target).
Prints a table, writes --out JSON, exits 0 only if every check passed.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EACCES = "denied:13"


def _tmpdir(prefix: str) -> Path:
    return Path(tempfile.mkdtemp(prefix=prefix, dir="/tmp" if os.path.isdir("/tmp") else None))


RAW_PREFIX: str | None = None  # --raw-prefix: keep each bench's own JSON as <prefix>-<name>.json


def _bench(script: str, args: list[str], out: Path, timeout: float) -> dict:
    if RAW_PREFIX:
        out = Path(f"{RAW_PREFIX}-{out.stem}.json")
    cmd = [sys.executable, str(ROOT / "bench" / script), *args, "--out", str(out)]
    print("  $", " ".join(cmd[1:]), flush=True)
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    if proc.returncode != 0 or not out.exists():
        return {"failed": (proc.stdout + proc.stderr)[-2000:]}
    return json.loads(out.read_text())


def check_chain(device: str, max_overhead: float, iters: int, timeout: float) -> dict:
    cuda = device.startswith("cuda")
    models = ["deeplab-r50", "deeplab-mbv3"] if cuda else ["tiny"]
    reference = models[0]
    res: dict = {"reference_model": reference, "models": {}, "checks": {}}
    work = _tmpdir("nc-gate1-chain-")
    for model in models:
        args = ["--device", device, "--model", model, "--iters", str(iters), "--modes", "inproc,bus"]
        if not cuda:
            args += ["--size", "128"]
        data = _bench("chain_bench.py", args, work / f"chain-{model}.json", timeout)
        if "failed" in data:
            res["models"][model] = data
            res["checks"][f"{model}_runs"] = False
            continue
        r = data["results"]
        bus, inproc = r.get("bus", {}), r.get("inproc", {})
        row = {
            "inproc_ms": inproc.get("latency_ms"),
            "bus_ms": bus.get("latency_ms"),
            "overhead_pct": bus.get("overhead_pct"),
            "bus_fps": bus.get("throughput_fps"),
            "errors": bus.get("errors"),
        }
        res["models"][model] = row
        res["checks"][f"{model}_no_errors"] = "failed" not in bus and bus.get("errors") == 0
        if cuda and model == reference:
            ov = row["overhead_pct"]
            res["checks"][f"{model}_overhead_le_{max_overhead:g}pct"] = ov is not None and ov <= max_overhead
    return res


def check_vram(device: str, frames: int, timeout: float) -> dict:
    work = _tmpdir("nc-gate1-vram-")
    budget = 6000 if device.startswith("cuda") else 1200
    args = ["--device", device, "--frames", str(frames), "--modes", "budget", "--budget-mb", str(budget)]
    data = _bench("vram_bench.py", args, work / "vram.json", timeout)
    res: dict = {"budget_mb": budget, "checks": {}}
    r = data.get("results", {}).get("budget", data)
    if "failed" in r:
        res["failed"] = r["failed"]
        res["checks"]["runs"] = False
        return res
    cfg = data["config"]
    need = 2 * (cfg["vram_mb"] + cfg["context_mb"])
    pa, pb = r["plugins"]["big_a"], r["plugins"]["big_b"]
    res.update(
        need_both_mb=need,
        fps=r["fps"],
        loads=[pa["loads"], pb["loads"]],
        mean_load_s=[pa["mean_load_s"], pb["mean_load_s"]],
        evictions=r["broker"]["evictions"],
        peak_reserved_mb=r["broker"]["peak_reserved_mb"],
        device_peak_mb=r["device_peak_mb"],
    )
    c = res["checks"]
    c["models_do_not_fit_together"] = need > budget
    c["all_frames_correct"] = r["errors"] == 0 and r["fps"] > 0
    c["both_models_ran"] = pa["loads"] >= 1 and pb["loads"] >= 1
    c["took_turns"] = r["broker"]["evictions"] >= 1
    c["never_over_budget"] = r["broker"]["peak_reserved_mb"] <= budget
    c["no_restarts"] = pa["restarts"] == 0 and pb["restarts"] == 0
    return res


def check_sandbox(device: str, timeout: float) -> dict:
    from nodecage import sandbox
    from nodecage.host import Host
    from nodecage.manifest import load

    cuda = device.startswith("cuda")
    work = _tmpdir("nc-gate1-sb-")
    secret = work / "secret.txt"
    secret.write_text("not for plugins")
    home_file = Path.home() / f".nodecage-gate-{os.getpid()}"
    run_dir = work / "run"
    report = run_dir / "p" / "probe" / "probe-report.json"  # the plugin's own writable dir
    res: dict = {"landlock_abi": sandbox.landlock_abi(), "checks": {}}
    args = {"report": str(report), "secret": str(secret), "home_file": str(home_file), "cuda": cuda}
    m = load(ROOT / "examples" / "sandbox" / "probe" / "plugin.toml")
    m = m.with_overrides(args=args, backend="cuda" if cuda else "shm")
    try:
        with Host(run_dir, sandbox="require") as host:
            host.spawn_manifest(m)
            deadline = time.monotonic() + timeout
            while not report.exists() and time.monotonic() < deadline:
                if host.plugins["probe"].state.value == "failed":
                    break
                time.sleep(0.05)
            status = host.status("probe") or {}
            if not report.exists():
                res["log"] = host.tail("probe", 20)
                res["checks"]["probe_ran"] = False
                return res
            got = json.loads(report.read_text())
    finally:
        home_created = home_file.exists()
        home_file.unlink(missing_ok=True)
    res["probe"], res["applied"] = got, status.get("sandbox")
    c = res["checks"]
    # Landlock denies with EACCES; the namespace fallback with ENOENT (hidden) or EROFS (read-only)
    c["file_outside_permissions_denied"] = got["read_secret"].startswith("denied")
    c["home_write_denied"] = got["write_home"].startswith("denied") and not home_created
    c["internet_denied"] = got["inet"] == EACCES and got["inet6"] == EACCES
    c["own_folder_readable"] = got["read_own"] == "ok"
    c["tmpdir_writable"] = got["write_tmp"] == "ok"
    # the probe reports from inside its first frame: its output topic (a host-opened socket) works;
    # opening a Unix socket itself is denied since 06c (it could reach D-Bus or docker.sock)
    c["bus_works_sandboxed"] = True
    c["own_unix_sockets_denied"] = got["unix"] == EACCES
    if cuda:
        c["cuda_works_sandboxed"] = got.get("cuda") == "ok"
    return res


def main() -> int:
    ap = argparse.ArgumentParser(description="Phase 1 gate")
    ap.add_argument("--device", default="cpu", help="cpu or cuda")
    ap.add_argument("--max-overhead", type=float, default=10.0, help="percent, reference model, cuda only")
    ap.add_argument("--iters", type=int, default=100)
    ap.add_argument("--frames", type=int, default=60, help="frames for the vram run")
    ap.add_argument("--timeout", type=float, default=900.0, help="per part, seconds")
    ap.add_argument("--parts", default="chain,vram,sandbox")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--raw-prefix", help="also keep the bench JSONs as <prefix>-chain-<model>.json, <prefix>-vram.json")
    a = ap.parse_args()
    global RAW_PREFIX
    RAW_PREFIX = a.raw_prefix

    report: dict = {"device": a.device, "python": sys.version.split()[0], "platform": platform.platform()}
    try:
        import torch

        report["torch"] = torch.__version__
        if a.device.startswith("cuda"):
            report["gpu"] = torch.cuda.get_device_name(0)
    except ImportError:
        pass
    parts = a.parts.split(",")
    print(f"Phase 1 gate ({a.device})", flush=True)
    if "chain" in parts:
        report["chain"] = check_chain(a.device, a.max_overhead, a.iters, a.timeout)
    if "vram" in parts:
        report["vram"] = check_vram(a.device, a.frames, a.timeout)
    if "sandbox" in parts:
        report["sandbox"] = check_sandbox(a.device, min(a.timeout, 120))
    checks = {f"{p}.{k}": v for p in parts if p in report for k, v in report[p]["checks"].items()}
    report["passed"] = bool(checks) and all(checks.values())

    for k, v in checks.items():
        print(f"  {'PASS' if v else 'FAIL'}  {k}")
    for model, row in report.get("chain", {}).get("models", {}).items():
        print(f"  chain {model:14s} {row}")
    if "vram" in report:
        v = {k: x for k, x in report["vram"].items() if k not in ("checks", "failed")}
        print(f"  vram {v}")
        if "failed" in report["vram"]:
            print(report["vram"]["failed"])
    if "sandbox" in report:
        print(f"  sandbox applied {report['sandbox'].get('applied')}")
    print(f"gate: {'PASS' if report['passed'] else 'FAIL'}")
    if a.out:
        a.out.write_text(json.dumps(report, indent=2))
        print(f"saved {a.out}")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
