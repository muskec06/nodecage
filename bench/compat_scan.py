#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2026 muskec06
"""Pack compatibility scan: how many nodes of the 30 most downloaded ComfyUI packs
register unmodified under Nodecage, against plain ComfyUI.

    bash scripts/compat_setup.sh
    .compat/venv/bin/python bench/compat_scan.py --out results/<date>-compat-cpu.json

Each pack runs alone, twice: in ComfyUI's process (the reference node list, from /object_info)
and under Nodecage (the pack in a sandboxed worker). Every reference node is then one of:

- isolated: registered by Nodecage and served from the worker;
- model: not isolated because it takes or returns model objects (MODEL, CLIP, VAE ...);
- duplicate: its class_type is already registered (ComfyUI's own node or an earlier pack);
- missing: the pack did not start in its worker, or did not describe the node.

A pack's worker error is sorted into a coarse cause from its log. Packs are pinned in
bench/compat_packs.txt. ComfyUI runs with the proxy variables removed, so no pack reaches the
network during the scan (in either mode). CPU only; no node is executed.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import platform
import re
import shutil
import signal
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
COMPAT = ROOT / ".compat"
COMFY = COMPAT / "ComfyUI"
PACKS = COMPAT / "packs"
# the other projects' checkouts (scripts/compat_setup.sh others): ComfyUI's pyisolate-support
# branch and ComfyUI pull request #17647 (V4 pack isolation), each with its own venv
OTHERS = {
    # each checkout's folder must be named ComfyUI: pyisolate finds the ComfyUI root by that name
    "pyiso": (COMPAT / "pyiso" / "ComfyUI", COMPAT / "pyiso" / "venv" / "bin" / "python"),
    "v4": (COMPAT / "v4" / "ComfyUI", COMPAT / "v4" / "venv" / "bin" / "python"),
}
# what pyisolate needs to isolate a pack, added to the pack's copy (the pack itself is unchanged)
PYISO_OPT_IN = "\n[tool.comfy.isolation]\ncan_isolate = true\nshare_torch = true\n"
LIST = ROOT / "bench" / "compat_packs.txt"
sys.path.insert(0, str(ROOT / "adapters" / "comfyui"))

# coarse causes, first match wins (pattern on the worker's error and log tail)
CAUSES = [
    ("description too large for Nodecage's RPC limit", r"message metadata is \d+ bytes"),
    ("sandbox: write into ComfyUI's models folder", r"Permission denied: '[^']*/models/"),
    ("sandbox: reads git metadata", r"Permission denied: '[^']*\.git/"),
    ("sandbox: file access", r"PermissionError|Permission denied|Read-only file system|EACCES|EROFS"),
    ("sandbox: system call", r"Operation not permitted|EPERM|Bad system call|SIGSYS"),
    ("network at import", r"URLError|ConnectionError|Name or service not known|NewConnectionError|getaddrinfo"),
    (
        "needs ComfyUI's process",
        r"PromptServer|_RouterStub|not accessible in isolated nodes|comfy\.model_management|folder_paths",
    ),
    ("missing module", r"ModuleNotFoundError|No module named|ImportError"),
    ("timeout", r"timed out|did not start in|TimeoutError"),
]


def packs() -> list[dict[str, Any]]:
    out = []
    for line in LIST.read_text().splitlines():
        if line.strip() and not line.startswith("#"):
            rank, pid, downloads, repo, sha = line.split()
            out.append({"rank": int(rank), "id": pid, "downloads": int(downloads), "repo": repo, "commit": sha})
    return out


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _get(url: str, timeout: float = 10) -> Any:
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.loads(r.read())


def _env() -> dict[str, str]:
    drop = {"http_proxy", "https_proxy", "all_proxy", "no_proxy"}
    return {k: v for k, v in os.environ.items() if k.lower() not in drop}


def _pyiso_install(pack: str) -> Path:
    """A copy of the pack inside the pyisolate checkout's custom_nodes (pyisolate looks only
    there), with the [tool.comfy.isolation] opt-in added to its pyproject.toml."""
    dst = OTHERS["pyiso"][0] / "custom_nodes" / pack
    shutil.rmtree(dst, ignore_errors=True)
    shutil.copytree(PACKS / pack, dst, ignore=shutil.ignore_patterns(".git"), symlinks=True)
    pp = dst / "pyproject.toml"
    text = pp.read_text() if pp.exists() else f'[project]\nname = "{pack}"\nversion = "0"\n'
    if "[tool.comfy.isolation]" not in text:
        pp.write_text(text.rstrip("\n") + "\n" + PYISO_OPT_IN)
    return dst


def _descendants(pid: int) -> list[int]:
    children: dict[int, list[int]] = {}
    for d in Path("/proc").iterdir():
        if d.name.isdigit():
            try:
                ppid = int((d / "stat").read_text().rsplit(")", 1)[1].split()[1])
            except (OSError, ValueError, IndexError):
                continue
            children.setdefault(ppid, []).append(int(d.name))
    out, todo = [], [pid]
    while todo:
        for c in children.get(todo.pop(), []):
            out.append(c)
            todo.append(c)
    return out


def _workers(pid: int) -> int:
    """Python processes below ComfyUI (pack workers), not torch_shm_manager."""
    n = 0
    for p in _descendants(pid):
        try:
            cmd = (Path("/proc") / str(p) / "cmdline").read_bytes().decode(errors="replace")
        except OSError:
            continue
        n += "python" in cmd and "torch_shm" not in cmd
    return n


def run_comfy(pack: str, mode: str, work: Path, timeout: float) -> dict[str, Any]:
    """Start ComfyUI with one pack in one mode; return /object_info, the log and the workers."""
    base = work / pack / mode
    for d in ("input", "output", "temp", "user", "custom_nodes"):
        (base / d).mkdir(parents=True, exist_ok=True)
    env = _env()
    comfy, py = COMFY, Path(sys.executable)
    dirs = ["--base-directory", str(base)]
    installed: Path | None = None
    if mode in ("inprocess", "v4-inprocess", "v4"):
        link = base / "custom_nodes" / pack
        if not link.exists():
            link.symlink_to(PACKS / pack)
        if mode.startswith("v4"):
            comfy, py = OTHERS["v4"]
        if mode == "v4":  # the PR's own switch
            env["COMFY_PACK_ISOLATION"] = "true"
    elif mode in ("pyiso-inprocess", "pyisolate"):
        comfy, py = OTHERS["pyiso"]
        installed = _pyiso_install(pack)
        shutil.rmtree(comfy / ".pyisolate_venvs" / pack / "cache", ignore_errors=True)
        dirs = [x for d in ("output", "input", "temp", "user") for x in (f"--{d}-directory", str(base / d))]
        # the in-process run before may have created model folders (models/LLM ...) in the
        # checkout; start each run from the fresh checkout, as Nodecage's runs do
        subprocess.run(["git", "-C", str(comfy), "clean", "-fdxq", "--", "models"], check=False)
        if mode == "pyisolate":
            # as in docs/compare (06j/06k): pyisolate's own sandbox, network off
            policy = base / "host_policy.toml"
            writable = ["/dev/shm", *(str(base / d) for d in ("output", "temp"))]
            policy.write_text(
                f'[tool.comfy.host]\nsandbox_mode = "required"\nallow_network = false\n'
                f"writable_paths = {json.dumps(writable)}\n"
            )
            env["COMFY_HOST_POLICY_PATH"] = str(policy)
            # pyisolate installs a pack's declared dependencies into its own venv when the
            # worker starts, which needs the network; the host does not import the pack in
            # this mode and the worker has no network (allow_network = false)
            env = {**os.environ, **env}
            env["PYISO_CHILD_ARGS"] = "--cpu"
            dirs.append("--use-process-isolation")
    else:
        link = base / "custom_nodes" / "nodecage"
        if not link.exists():
            link.symlink_to(ROOT / "adapters/comfyui/custom_node/nodecage")
        cfg = base / "nodecage.toml"
        # a short run dir: Unix socket paths are limited to 108 bytes
        run = Path("/tmp/ncc") / hashlib.sha1(str(base).encode()).hexdigest()[:8]
        shutil.rmtree(run, ignore_errors=True)
        cfg.write_text(f'sandbox = "require"\nrun_dir = "{run}"\n[[packs]]\npath = "{PACKS / pack}"\n')
        env["NODECAGE_COMFY_CONFIG"] = str(cfg)
    port = _free_port()
    cmd = [str(py), str(comfy / "main.py"), "--listen", "127.0.0.1", "--port", str(port), "--cpu"]
    cmd += ["--disable-auto-launch", *dirs]
    log_path = base / "server.log"
    res: dict[str, Any] = {}
    with open(log_path, "wb") as log:
        t0 = time.monotonic()
        proc = subprocess.Popen(cmd, cwd=base, env=env, stdout=log, stderr=subprocess.STDOUT)
        try:
            while True:
                if proc.poll() is not None:
                    res["error"] = "ComfyUI exited during start"
                    break
                if time.monotonic() - t0 > timeout:
                    res["error"] = "ComfyUI did not start in time"
                    break
                try:
                    res["object_info"] = _get(f"http://127.0.0.1:{port}/object_info", 60)
                    res["startup_s"] = round(time.monotonic() - t0, 1)
                    res["workers"] = _workers(proc.pid)
                    break
                except OSError:
                    time.sleep(0.5)
        finally:
            below = _descendants(proc.pid)
            proc.terminate()
            try:
                proc.wait(20)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            for c in below:  # workers that outlive ComfyUI would skew the next pack's run
                try:
                    os.kill(c, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            if installed is not None:
                shutil.rmtree(installed, ignore_errors=True)
    res["log"] = log_path.read_text(errors="replace")
    if mode == "nodecage":
        run = Path("/tmp/ncc") / hashlib.sha1(str(base).encode()).hexdigest()[:8]
        summary = run / "comfy_packs.json"
        res["summary"] = json.loads(summary.read_text()) if summary.exists() else {}
        logs = sorted(run.glob("**/*.log"))
        res["worker_log"] = "\n".join(f.read_text(errors="replace")[-4000:] for f in logs)
    return res


def cause(text: str) -> str:
    for name, pat in CAUSES:
        if re.search(pat, text):
            return name
    return "other"


def _first_error(text: str) -> str:
    noise = r"Potential Error in code|database|sqlalche|comfy_kitchen backend"
    lines = [
        ln.strip()
        for ln in text.splitlines()
        if re.search(r"Error|Exception|failed|denied", ln) and not re.search(noise, ln)
    ]
    return lines[-1][:300] if lines else ""


def scan_pack(p: dict[str, Any], work: Path, timeout: float) -> dict[str, Any]:
    from nodecage_comfy.schema import blocking_types

    pid = p["id"]
    ref = run_comfy(pid, "inprocess", work, timeout)
    info = ref.get("object_info") or {}
    nodes = {n: d for n, d in info.items() if str(d.get("python_module", "")).startswith("custom_nodes.")}
    out: dict[str, Any] = {**p, "inprocess": {"nodes": len(nodes), "startup_s": ref.get("startup_s")}}
    if "error" in ref or "IMPORT FAILED" in ref["log"] or not nodes:
        out["inprocess"]["error"] = ref.get("error") or _first_error(ref["log"]) or "no nodes registered"
        out["inprocess"]["cause"] = cause(ref["log"][-6000:])
        if not nodes:
            return out  # nothing to compare against
    nc = run_comfy(pid, "nodecage", work, timeout)
    ninfo = nc.get("object_info") or {}
    served = {n for n, d in ninfo.items() if d.get("python_module") == "custom_nodes.nodecage"}
    packs_info = (nc.get("summary") or {}).get("packs", {})
    pinfo = next(iter(packs_info.values()), {})
    skipped = set(pinfo.get("skipped") or [])
    status: dict[str, str] = {}
    model_types: dict[str, int] = {}
    for name, d in nodes.items():
        if name in served:
            status[name] = "isolated"
        elif name in skipped:
            desc = {"input_types": d.get("input", {}), "return_types": d.get("output", [])}
            try:
                blocked = blocking_types(desc)
            except Exception:  # noqa: BLE001 - an odd description is "duplicate/other"
                blocked = []
            status[name] = "model" if blocked else "duplicate"
            for t in blocked:
                model_types[t] = model_types.get(t, 0) + 1
        else:
            status[name] = "missing"
    counts = {k: sum(1 for s in status.values() if s == k) for k in ("isolated", "model", "duplicate", "missing")}
    out["nodecage"] = {"startup_s": nc.get("startup_s"), **counts, "model_types": model_types, "status": status}
    err = pinfo.get("error") or nc.get("error")
    if not packs_info:
        m = re.search(r"Cannot import .*custom_nodes/nodecage module for custom nodes: (.*)", nc.get("log", ""))
        err = err or (f"nodecage did not load: {m.group(1)}" if m else "nodecage wrote no pack summary")
    if err or counts["missing"]:
        text = f"{err or ''}\n{nc.get('worker_log', '')[-6000:]}"
        out["nodecage"]["error"] = (err or _first_error(nc.get("worker_log", "")) or "nodes not described")[:300]
        out["nodecage"]["cause"] = cause(text)
        out["nodecage"]["log_tail"] = nc.get("worker_log", "")[-2000:]
    return out


def scan_other(p: dict[str, Any], project: str, work: Path, timeout: float) -> dict[str, Any]:
    """One pack in another project's checkout: its own in-process reference, then isolated."""
    base_mode, iso_mode = ("pyiso-inprocess", "pyisolate") if project == "pyisolate" else ("v4-inprocess", "v4")
    ref = run_comfy(p["id"], base_mode, work, timeout)
    # the pack's nodes, not those of files ComfyUI itself ships in custom_nodes/ (websocket_image_save.py)
    ships = OTHERS["pyiso" if project == "pyisolate" else "v4"][0] / "custom_nodes"
    own = {f"custom_nodes.{f.stem}" for f in ships.glob("*.py")}
    names = {
        n
        for n, d in (ref.get("object_info") or {}).items()
        if str(d.get("python_module", "")).startswith("custom_nodes.") and d.get("python_module") not in own
    }
    out: dict[str, Any] = {"inprocess_nodes": len(names)}
    if not names:
        out["error"] = ref.get("error") or _first_error(ref["log"]) or "no nodes registered"
        out["cause"] = cause(ref["log"][-6000:])
        return out
    iso = run_comfy(p["id"], iso_mode, work, timeout)
    got = set(iso.get("object_info") or {}) & names
    out.update(nodes=len(got), workers=iso.get("workers", 0), startup_s=iso.get("startup_s"))
    if len(got) < len(names):
        out["missing_nodes"] = sorted(names - got)[:50]
    if iso.get("error") or len(got) < len(names):
        out["error"] = (iso.get("error") or _first_error(iso["log"]) or "nodes not registered")[:300]
        out["cause"] = cause(iso["log"][-8000:])
        out["log_tail"] = iso["log"][-2000:]
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "scan").splitlines()[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", default="", help="comma-separated registry ids (default: all 30)")
    ap.add_argument("--timeout", type=float, default=300)
    ap.add_argument(
        "--projects", default="nodecage", help="nodecage (06la), pyisolate and/or v4 (06lb), comma-separated"
    )
    ap.add_argument("--work", default=os.environ.get("COMPAT_WORK", "/tmp/nodecage-compat"))
    a = ap.parse_args()
    chosen = [p for p in packs() if not a.only or p["id"] in a.only.split(",")]
    work = Path(a.work)

    def git(*args: str) -> str:
        return subprocess.run(["git", *args], capture_output=True, text=True, cwd=ROOT).stdout.strip()

    report: dict[str, Any] = {
        "date": datetime.date.today().isoformat(),
        "device": "cpu",
        "machine": platform.machine(),
        "nodecage_commit": git("rev-parse", "--short", "HEAD"),
        "comfyui_commit": subprocess.run(
            ["git", "-C", str(COMFY), "rev-parse", "--short", "HEAD"], capture_output=True, text=True
        ).stdout.strip(),
        "projects": a.projects,
        "other_commits": {
            k: subprocess.run(
                ["git", "-C", str(c), "rev-parse", "--short", "HEAD"], capture_output=True, text=True
            ).stdout.strip()
            for k, (c, _) in OTHERS.items()
            if c.exists()
        },
        "pack_list": LIST.relative_to(ROOT).as_posix(),
        "install": {f.name: f.read_text() for f in sorted(COMPAT.glob("install*.txt"))},
        "packs": [],
    }
    for p in chosen:
        print(f"== {p['rank']} {p['id']}", flush=True)
        projects = a.projects.split(",")
        try:
            r = scan_pack(p, work, a.timeout) if "nodecage" in projects else dict(p)
            for proj in (x for x in projects if x != "nodecage"):
                r[proj] = scan_other(p, proj, work, a.timeout)
                o = r[proj]
                print(f"   {proj}: in-process {o.get('inprocess_nodes')}  registered {o.get('nodes')}  "
                      f"workers {o.get('workers')}  {o.get('cause') or ''}", flush=True)  # fmt: skip
        except Exception as e:  # noqa: BLE001 - recorded per pack
            r = {**p, "error": f"{type(e).__name__}: {str(e)[:500]}"}
        if "nodecage" not in projects:
            report["packs"].append(r)
            Path(a.out).write_text(json.dumps(report, indent=1) + "\n")
            continue
        n = r.get("nodecage", {})
        print(f"   in-process {r.get('inprocess', {}).get('nodes')}  isolated {n.get('isolated')}  "
              f"model {n.get('model')}  duplicate {n.get('duplicate')}  missing {n.get('missing')}  "
              f"{n.get('cause') or r.get('inprocess', {}).get('cause') or ''}", flush=True)  # fmt: skip
        report["packs"].append(r)
        Path(a.out).write_text(json.dumps(report, indent=1) + "\n")
    print(f"saved {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
