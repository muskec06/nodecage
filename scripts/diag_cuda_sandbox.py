# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2026 muskec06
"""Which sandbox rule stops CUDA? Initialises CUDA in a child process under variants of a plugin's
sandbox (the one Host gives a CUDA plugin) and reports which variants work.

    python scripts/diag_cuda_sandbox.py [--fs-method namespace|landlock|auto] [--out results/x.json]

Variants switch one part off at a time (seccomp, the Unix socket rule, the file view, the
environment allowlist), so the part whose removal makes CUDA work is the one that breaks it. With
strace installed, the failing system calls of the full variant are listed as well.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]

CHILD = r"""
import json, os, sys
sys.path.insert(0, {src!r})
from nodecage import sandbox as sb
variant, fs_method, work = {variant!r}, {fs_method!r}, {work!r}
real_seccomp = sb._seccomp
if variant == "no-seccomp":
    sb._seccomp = lambda *a, **k: None
elif variant == "seccomp-base":  # only the rules every plugin gets: io_uring, x32, ptrace
    sb._seccomp = lambda no_inet, protect, no_trace=True, no_unix=False: real_seccomp(False, [], no_trace, False)
elif variant == "no-fs":
    sb._namespace_view = lambda *a, **k: "namespace (diag: skipped)"
    sb.landlock_abi = lambda: 0
out = {{"variant": variant}}
if variant != "none":
    policy = sb.Policy(read=[], write=[work], network="none", mode="auto", fs_method=fs_method,
                       protect_pids=[os.getppid()], unix_sockets=(variant == "unix-sockets"))
    try:
        out["applied"] = sb.apply(policy).as_dict()
    except Exception as exc:
        out["applied"] = f"{{type(exc).__name__}}: {{exc}}"
os.chdir(work)
try:
    import torch
    out["available"] = torch.cuda.is_available()
    out["alloc"] = float(torch.ones(4, device="cuda").sum()) == 4.0
except Exception as exc:
    out["error"] = f"{{type(exc).__name__}}: {{str(exc)[:300]}}"
print("DIAG " + json.dumps(out), flush=True)
"""

VARIANTS = ["none", "full", "full-plugin-env", "unix-sockets", "no-seccomp", "seccomp-base", "no-fs"]


def run(variant: str, fs_method: str, strace: bool = False) -> dict[str, Any]:
    sys.path.insert(0, str(ROOT / "src"))
    from nodecage.host import plugin_env

    work = tempfile.mkdtemp(prefix="nc-diag-")
    code = CHILD.format(
        src=str(ROOT / "src"), variant=variant.replace("-plugin-env", ""), fs_method=fs_method, work=work
    )
    env = plugin_env(os.environ) if variant.endswith("plugin-env") else dict(os.environ)
    cmd = [sys.executable, "-c", code]
    trace = Path(work + ".strace")
    if strace:
        cmd = ["strace", "-f", "-Z", "-o", str(trace), *cmd]  # -Z: failing calls only
    p = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=300)
    line = next((ln for ln in p.stdout.splitlines() if ln.startswith("DIAG ")), None)
    res: dict[str, Any] = json.loads(line[5:]) if line else {"variant": variant, "error": "no result"}
    res["variant"] = variant
    if not res.get("alloc"):
        res["stderr_tail"] = p.stderr[-1500:]
    if strace and trace.exists():
        lines = [ln for ln in trace.read_text(errors="replace").splitlines() if "= -1" in ln]
        res["failing_syscalls"] = lines[-80:]
    shutil.rmtree(work, ignore_errors=True)
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fs-method", default="namespace")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    results = [run(v, args.fs_method) for v in VARIANTS]
    if shutil.which("strace"):
        results.append({**run("full", args.fs_method, strace=True), "variant": "full (strace)"})
    else:
        results.append({"variant": "full (strace)", "error": "strace not installed (apt-get install -y strace)"})
    for r in results:
        ok = "CUDA OK" if r.get("alloc") else "CUDA FAILS"
        print(f"{r['variant']:<18} {ok:<11} {r.get('error', '')[:150]}")
    if args.out:
        Path(args.out).write_text(json.dumps({"fs_method": args.fs_method, "results": results}, indent=1) + "\n")
        print(f"saved {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
