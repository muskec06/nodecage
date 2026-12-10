#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2026 muskec06
# pyright: reportMissingImports=false
"""Phase 2 gate: unmodified popular custom nodes give correct outputs in isolated processes.

Runs in the ComfyUI test bed (scripts/comfy_setup.sh; on Colab: COMFY_PY=python):

    .comfy/venv/bin/python scripts/gate_faz2.py [--device cpu|cuda] [--out gate2.json] [--raw-prefix P]

1. nodes    the three target packs run isolated through the adapter; the four
            cases give the golden outputs (tests/comfy/golden, made in-process on CPU)
2. api      an unmodified ComfyUI server runs a workflow over the three packs (POST
            /prompt) in-process and isolated; outputs are the same (api_run.compare)
3. crash    a pack that crashes mid-call reports an error, is restarted and works
            again; ComfyUI stays up
4. sandbox  every worker ran under the file and network restriction (mode require):
            Landlock, or the namespace fallback
5. overhead per-node cost of isolation (bench/comfy_bench.py); reported, not judged:
            the phase 2 target is correctness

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
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
COMFY = ROOT / "tests" / "comfy"
sys.path.insert(0, str(COMFY))


def check_nodes(timeout: float) -> dict:
    """Parts 1, 3, 4 from one isolated ComfyUI run (tests/comfy/proxy_run.py)."""
    from test_golden import close

    env = {**os.environ, "NODECAGE_SANDBOX": "require"}
    proc = subprocess.run(
        [sys.executable, str(COMFY / "proxy_run.py")], capture_output=True, text=True, timeout=timeout, env=env
    )
    lines = [ln for ln in proc.stdout.splitlines() if ln.startswith("NODECAGE_REPORT ")]
    if proc.returncode or not lines:
        return {"failed": (proc.stdout + proc.stderr)[-3000:], "checks": {"ran": False}}
    rep = json.loads(lines[-1].removeprefix("NODECAGE_REPORT "))
    c = rep["checks"]
    out: dict = {"startup_s": rep["startup_s"], "proxied_nodes": rep["proxied_nodes"], "sandbox_fs": rep["sandbox_fs"]}
    nodes = {"targets_proxied": c["targets_proxied"], "model_node_skipped": c["model_node_skipped"]}
    diffs = {}
    for name, got in rep["cases"].items():
        want = json.loads((COMFY / "golden" / f"{name}.json").read_text())
        diffs[name] = close(got, want)
        nodes[f"{name}_matches_golden"] = diffs[name] == []
    out["golden_diffs"] = {k: v for k, v in diffs.items() if v}
    crash = {k: c[k] for k in ("crash_reported", "works_after_restart", "comfyui_alive")}
    fs = rep["sandbox_fs"]
    sandbox = {"every_worker_restricted": bool(fs) and all(f.startswith(("landlock", "namespace")) for f in fs)}
    return {**out, "parts": {"nodes": nodes, "crash": crash, "sandbox": sandbox}}


def check_api(cuda: bool, timeout: float) -> dict:
    import api_run

    work = Path(tempfile.mkdtemp(prefix="nc-gate2-api-", dir="/tmp"))
    os.environ.setdefault("NODECAGE_SANDBOX", "require")
    try:
        runs = {m: api_run.run_workflow(m, work, timeout=timeout, cpu=not cuda) for m in ("inprocess", "isolated")}
    except AssertionError as exc:
        logs = [work / "isolated" / "server.log", *sorted((work / "isolated" / "run" / "logs").glob("*.log"))]
        tails = {str(f.relative_to(work)): f.read_text(errors="replace")[-1500:] for f in logs if f.exists()}
        return {"failed": str(exc)[-2000:], "log_tails": tails, "checks": {"ran": False}}
    problems = api_run.compare(runs["inprocess"]["outputs"], runs["isolated"]["outputs"])
    workers = runs["isolated"]["workers"]
    return {
        "outputs": sorted(runs["inprocess"]["outputs"]),
        "problems": problems,
        "workers": workers,
        "timing_s": {m: {"startup": r["startup_s"], "workflow": r["run_s"]} for m, r in runs.items()},
        "checks": {
            "same_outputs": problems == [],
            "packs_isolated": set(workers) == set(api_run.PACKS)
            and all(f.startswith(("landlock", "namespace")) for f in workers.values()),
        },
    }


def overhead(device: str, iters: int, raw_prefix: str | None, timeout: float) -> dict:
    out = Path(f"{raw_prefix}-comfy-bench.json") if raw_prefix else Path(tempfile.mkstemp(suffix=".json")[1])
    cmd = [sys.executable, str(ROOT / "bench" / "comfy_bench.py"), "--device", device, "--iters", str(iters)]
    cmd += ["--mode-timeout", str(timeout / 2)]
    proc = subprocess.run([*cmd, "--out", str(out)], capture_output=True, text=True, timeout=timeout + 60)
    if proc.returncode or not out.exists():
        return {"failed": (proc.stdout + proc.stderr)[-2000:]}
    return json.loads(out.read_text())


def main() -> int:
    ap = argparse.ArgumentParser(description="Phase 2 gate")
    ap.add_argument("--device", default="cpu", help="cpu or cuda (cuda: ComfyUI and the bench use the GPU)")
    ap.add_argument("--iters", type=int, default=20, help="overhead bench iterations")
    ap.add_argument("--timeout", type=float, default=900.0, help="per part, seconds")
    ap.add_argument("--parts", default="nodes,api,overhead")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--raw-prefix", help="also keep the bench JSON as <prefix>-comfy-bench.json")
    a = ap.parse_args()
    os.environ.setdefault("COMFYUI_DIR", str(ROOT / ".comfy" / "ComfyUI"))
    cuda = a.device.startswith("cuda")
    import torch

    report: dict = {
        "device": a.device,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name(0) if cuda else None,
    }
    from nodecage import sandbox

    report["landlock_abi"] = sandbox.landlock_abi()
    report["namespace_available"] = sandbox.namespace_available()
    parts = a.parts.split(",")
    print(f"Phase 2 gate ({a.device})", flush=True)
    checks: dict[str, bool] = {}
    report["checks"] = checks

    def save() -> None:  # after every part: a later part that hangs must not lose the earlier ones
        report["passed"] = bool(checks) and all(checks.values())
        if a.out:
            a.out.write_text(json.dumps(report, indent=2) + "\n")

    def guarded(name: str, fn, *args) -> dict:  # type: ignore[no-untyped-def]
        try:
            return fn(*args)
        except Exception as exc:  # incl. subprocess.TimeoutExpired
            return {"failed": f"{type(exc).__name__}: {exc}"[-3000:], "checks": {"ran": False}}

    if "nodes" in parts:
        r = guarded("nodes", check_nodes, a.timeout)
        report["nodes"] = r
        new = (
            {f"{p}.{k}": bool(v) for p, d in r["parts"].items() for k, v in d.items()}
            if "parts" in r
            else {"nodes.ran": False}
        )
        checks |= new
        for k, v in new.items():
            print(f"  {'PASS' if v else 'FAIL'}  {k}", flush=True)
        save()
    if "api" in parts:
        r = guarded("api", check_api, cuda, a.timeout)
        report["api"] = r
        new = {f"api.{k}": bool(v) for k, v in r["checks"].items()}
        checks |= new
        for k, v in new.items():
            print(f"  {'PASS' if v else 'FAIL'}  {k}", flush=True)
        save()
    if "overhead" in parts:
        report["overhead"] = guarded("overhead", overhead, a.device, a.iters, a.raw_prefix, a.timeout)
    save()

    for part in ("nodes", "api"):
        if "failed" in report.get(part, {}):
            print(f"--- {part} failed:\n{report[part]['failed']}")
            for name, tail in report[part].get("log_tails", {}).items():
                print(f"--- {name}:\n{tail}")
    if report.get("nodes", {}).get("golden_diffs"):
        print(f"  golden diffs: {report['nodes']['golden_diffs']}")
    if report.get("api", {}).get("problems"):
        print(f"  api problems: {report['api']['problems']}")
    print(
        f"  sandbox: landlock abi {report['landlock_abi']}, namespace {report['namespace_available']}, "
        f"applied {report.get('nodes', {}).get('sandbox_fs')}"
    )
    for key, row in report.get("overhead", {}).get("nodes", {}).items():
        print(f"  overhead {key:38s} {row}")
    if "failed" in report.get("overhead", {}):
        print(f"--- overhead failed:\n{report['overhead']['failed']}")
    print(f"gate: {'PASS' if report['passed'] else 'FAIL'}")
    if a.out:
        print(f"saved {a.out}")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
