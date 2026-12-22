#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2026 muskec06
"""Why does CUDA (not) start under the sandbox? One fresh process per variant.

    python scripts/sandbox_diag.py [--out diag.json]

Variants (VARIANTS): none; seccomp (network filter only); caps (capability drop
only); view-* (the namespace view without a user namespace, root only): view-keepcaps
(no capability drop), view, view-wide (also /run /var /tmp /root ...), view-rw (no
read-only remounts); fs (file restriction as applied, network open); full. Each
child applies its variant BEFORE importing torch (as a plugin does), then records
torch.cuda.is_available() with the warning text, the CUDA driver's own cuInit
error, and whether key driver paths can be opened.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

VARIANTS = ("none", "seccomp", "caps", "view-keepcaps", "view", "view-wide", "view-rw", "fs", "full")
CHILD = r"""
import ctypes, glob, json, os, sys, warnings
variant, fs_method = sys.argv[1], sys.argv[2]
from nodecage import sandbox
out = {"variant": variant}
try:
    if variant == "seccomp":
        sandbox._seccomp(True, []); out["applied"] = "seccomp"
    elif variant == "caps":  # capability drop + no_new_privs only, no file view
        sandbox._drop_capabilities(); out["applied"] = "caps"
    elif variant.split("-")[0] == "view":  # the namespace view without a user namespace (root), in pieces
        read, write = sandbox.default_read_paths(), ["/dev/shm"]
        if variant == "view-wide":  # also the usual paths the view hides
            read += [p for p in ("/run", "/var", "/tmp", "/root", "/home", "/content", "/mnt") if os.path.exists(p)]
        if variant == "view-rw":  # nothing remounted read-only
            write, read = write + read, []
        out["applied"] = sandbox._namespace_view(read, write, sandbox.device_paths(), user_ns=False,
                                                 drop_caps=variant != "view-keepcaps")
    elif variant in ("fs", "full"):
        a = sandbox.apply(sandbox.Policy(network="open" if variant == "fs" else "none", mode="require",
                                         fs_method=fs_method))
        out["applied"] = {"fs": a.fs, "net": a.net}
except Exception as exc:
    out["apply_error"] = repr(exc)
paths = sorted(set(glob.glob("/dev/nvidia*") + glob.glob("/dev/nvidia-caps/*") +
                   ["/proc/driver/nvidia/params", "/proc/driver/nvidia/version", "/sys/bus/pci/devices",
                    "/proc/devices", "/proc/self/maps", "/dev/shm"]))
acc = {}
for p in paths:
    try:
        fd = os.open(p, os.O_RDONLY | (os.O_DIRECTORY if os.path.isdir(p) else 0)); os.close(fd); acc[p] = "ok"
    except OSError as e:
        acc[p] = f"errno {e.errno} {e.strerror}"
out["open"] = acc
out["LD_LIBRARY_PATH"] = os.environ.get("LD_LIBRARY_PATH")
import resource
out["memlock"] = resource.getrlimit(resource.RLIMIT_MEMLOCK)
out["uid"] = os.getuid()
try:
    cuda = ctypes.CDLL("libcuda.so.1")
    out["libcuda"] = getattr(cuda, "_name", "libcuda.so.1")
    rc = cuda.cuInit(0)
    msg = ctypes.c_char_p()
    cuda.cuGetErrorString(rc, ctypes.byref(msg))
    out["cuInit"] = f"{rc} {msg.value.decode() if msg.value else ''}"
except OSError as exc:
    out["libcuda"] = f"load failed: {exc}"
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    import torch
    out["torch_cuda"] = torch.cuda.is_available()
    out["torch_warnings"] = [str(x.message)[:600] for x in w]
print("DIAG " + json.dumps(out))
"""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path)
    ap.add_argument("--fs-method", default="auto")
    a = ap.parse_args()
    from nodecage import sandbox

    report: dict = {
        "landlock_abi": sandbox.landlock_abi(),
        "namespace_available": sandbox.namespace_available(),
        "variants": {},
    }
    for variant in VARIANTS:
        proc = subprocess.run(
            [sys.executable, "-c", CHILD, variant, a.fs_method], capture_output=True, text=True, timeout=120
        )
        lines = [ln for ln in proc.stdout.splitlines() if ln.startswith("DIAG ")]
        res = json.loads(lines[-1][5:]) if lines else {"crashed": proc.returncode, "stderr": proc.stderr[-2000:]}
        report["variants"][variant] = res
        bad = {p: r for p, r in res.get("open", {}).items() if r != "ok"}
        print(
            f"{variant:8s} applied={res.get('applied', res.get('apply_error'))} cuInit={res.get('cuInit')} "
            f"torch_cuda={res.get('torch_cuda')} memlock={res.get('memlock')} denied={bad}"
        )
        for w in res.get("torch_warnings", []):
            print(f"         warning: {w}")
    if a.out:
        a.out.write_text(json.dumps(report, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
