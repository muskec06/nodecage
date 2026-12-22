# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2026 muskec06
"""``python -m nodecage_comfy``: move a custom node pack into or out of isolation, show status.

    python -m nodecage_comfy [--comfy DIR] isolate ComfyUI-KJNodes [--network none|open]
    python -m nodecage_comfy [--comfy DIR] restore ComfyUI-KJNodes
    python -m nodecage_comfy [--comfy DIR] status

``isolate`` moves custom_nodes/<pack> to custom_nodes_isolated/<pack>, adds it to nodecage.toml
and installs the proxy node (custom_nodes/nodecage); ``restore`` undoes both. Restart ComfyUI
afterwards. Needs no ComfyUI import: it only edits files.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
import tomllib
from pathlib import Path
from typing import Any

ISOLATED = "custom_nodes_isolated"
SHIM = "nodecage"  # custom_nodes/<SHIM>: the proxy node that starts the workers
CONFIG = "nodecage.toml"
RUN_DIR = ".nodecage/run"  # relative to ComfyUI unless the config sets run_dir
SUMMARY = "comfy_packs.json"  # written by entry.load() into the run dir


class ToolError(RuntimeError):
    pass


# ----------------------------------------------------------------------------- config file


def read_config(comfy: Path) -> dict[str, Any]:
    path = comfy / CONFIG
    if not path.exists():
        return {"sandbox": "auto", "sandbox_fs": "auto", "packs": []}
    with open(path, "rb") as fh:
        cfg = tomllib.load(fh)
    cfg.setdefault("packs", [])
    return cfg


def _toml_value(v: Any) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, int | float):
        return repr(v)
    if isinstance(v, str):
        return json.dumps(v)  # a JSON string is a valid TOML basic string
    if isinstance(v, list):
        return "[" + ", ".join(_toml_value(x) for x in v) + "]"
    raise ToolError(f"cannot write {type(v).__name__} to {CONFIG}")


def write_config(comfy: Path, cfg: dict[str, Any]) -> None:
    """Rewrite nodecage.toml (flat keys + [[packs]]; comments are not kept)."""
    lines = ["# Packs run isolated by nodecage; edit with `python -m nodecage_comfy isolate|restore`.", ""]
    for k, v in cfg.items():
        if k != "packs":
            lines.append(f"{k} = {_toml_value(v)}")
    for p in cfg.get("packs", []):
        lines += ["", "[[packs]]"] + [f"{k} = {_toml_value(v)}" for k, v in p.items()]
    tmp = comfy / (CONFIG + ".tmp")
    tmp.write_text("\n".join(lines) + "\n")
    os.replace(tmp, comfy / CONFIG)


def _entry_index(cfg: dict[str, Any], comfy: Path, pack: str) -> int | None:
    for i, p in enumerate(cfg["packs"]):
        if Path(comfy, p["path"]).resolve() == (comfy / ISOLATED / pack).resolve():
            return i
    return None


# ----------------------------------------------------------------------------- commands


def find_comfy(given: str | None) -> Path:
    for cand in (given, os.environ.get("COMFYUI_DIR"), os.getcwd()):
        if cand and (Path(cand) / "main.py").exists() and (Path(cand) / "custom_nodes").is_dir():
            return Path(cand).resolve()
    raise ToolError("ComfyUI folder not found: pass --comfy DIR (the folder with main.py and custom_nodes/)")


def install_shim(comfy: Path) -> Path:
    """Copy the proxy node into custom_nodes/nodecage (kept if already there, e.g. a symlink)."""
    dst = comfy / "custom_nodes" / SHIM
    if dst.exists() or dst.is_symlink():
        return dst
    src = Path(__file__).resolve().parent / "custom_node"  # shipped in the wheel
    if not src.exists():  # source checkout
        src = Path(__file__).resolve().parents[1] / "custom_node" / "nodecage"
    dst.mkdir(parents=True)
    shutil.copy2(src / "__init__.py", dst / "__init__.py")
    return dst


def isolate(comfy: Path, pack: str, network: str = "none") -> str:
    if network not in ("none", "local", "open"):
        raise ToolError(f"network must be none, local or open, not {network!r}")
    pack = Path(pack).name
    if pack == SHIM:
        raise ToolError("that is nodecage's own proxy node")
    src, dst = comfy / "custom_nodes" / pack, comfy / ISOLATED / pack
    cfg = read_config(comfy)
    if dst.exists():
        if _entry_index(cfg, comfy, pack) is not None:
            return f"{pack} is already isolated"
        raise ToolError(f"{dst} exists but is not in {CONFIG}; move it back or add it by hand")
    if not src.is_dir():
        raise ToolError(f"no pack {src}")
    dst.parent.mkdir(exist_ok=True)
    install_shim(comfy)
    shutil.move(str(src), str(dst))
    cfg["packs"].append({"path": f"{ISOLATED}/{pack}", "network": network})
    write_config(comfy, cfg)
    return f"{pack}: moved to {ISOLATED}/ and added to {CONFIG} (network {network}); restart ComfyUI"


def restore(comfy: Path, pack: str) -> str:
    pack = Path(pack).name
    src, dst = comfy / ISOLATED / pack, comfy / "custom_nodes" / pack
    cfg = read_config(comfy)
    i = _entry_index(cfg, comfy, pack)
    if not src.is_dir():
        raise ToolError(f"{pack} is not in {ISOLATED}/")
    if dst.exists():
        raise ToolError(f"{dst} already exists; remove one copy first")
    shutil.move(str(src), str(dst))
    if i is not None:
        del cfg["packs"][i]
        write_config(comfy, cfg)
    return f"{pack}: back in custom_nodes/ and removed from {CONFIG}; restart ComfyUI"


def run_dir(comfy: Path, cfg: dict[str, Any] | None = None) -> Path:
    cfg = read_config(comfy) if cfg is None else cfg
    return Path(cfg.get("run_dir") or comfy / RUN_DIR)


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def status(comfy: Path) -> dict[str, Any]:
    """Configured packs, what the last ComfyUI start reported (nodes, skipped model nodes) and the workers."""
    cfg = read_config(comfy)
    rd = run_dir(comfy, cfg)
    summary: dict[str, Any] = {}
    if (rd / SUMMARY).exists():
        summary = json.loads((rd / SUMMARY).read_text())
    out: dict[str, Any] = {
        "comfy": str(comfy),
        "config": str(comfy / CONFIG),
        "shim": (comfy / "custom_nodes" / SHIM).exists(),
        "run_dir": str(rd),
        "sandbox": cfg.get("sandbox", "auto"),
        "packs": [],
    }
    for p in cfg["packs"]:
        path = Path(comfy, p["path"])
        name = summary.get("names", {}).get(str(path.resolve()))
        row: dict[str, Any] = {"path": p["path"], "exists": path.is_dir(), "network": p.get("network", "none")}
        info = summary.get("packs", {}).get(name or "", {})
        row.update({k: info[k] for k in ("nodes", "skipped", "error") if k in info})
        st_path = rd / "p" / name / "status.json" if name else None  # nodecage.host.plugin_dir
        if st_path is not None and st_path.exists():
            st = json.loads(st_path.read_text())
            fresh = time.time() - float(st.get("time", 0)) < 15
            row["worker"] = "running" if fresh and _alive(int(st.get("pid", 0))) else "not running"
            row["pid"] = st.get("pid")
            row["sandbox_applied"] = st.get("sandbox")
            row["log"] = str(rd / "logs" / f"{name}.log")
        else:
            row["worker"] = "not started yet"
        out["packs"].append(row)
    return out


def _print_status(s: dict[str, Any]) -> None:
    print(f"ComfyUI: {s['comfy']}")
    print(f"config:  {s['config']} (sandbox {s['sandbox']}; proxy node {'installed' if s['shim'] else 'MISSING'})")
    if not s["packs"]:
        print("no isolated packs")
    for p in s["packs"]:
        print(f"- {p['path']}: worker {p['worker']}" + (f" (pid {p['pid']})" if p.get("pid") else ""))
        if not p["exists"]:
            print("    folder missing")
        if "nodes" in p:
            print(f"    nodes: {p['nodes']} isolated, network {p['network']}")
        if p.get("skipped"):
            print(f"    not isolated (need model objects): {', '.join(p['skipped'])}")
        if p.get("error"):
            print(f"    did not start: {p['error']}")
        sb = p.get("sandbox_applied")
        if sb:
            print(f"    sandbox: files {sb.get('fs')}, network {sb.get('net')}, signals {sb.get('signals', '-')}")
        if p.get("log"):
            print(f"    log: {p['log']}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m nodecage_comfy", description="Move ComfyUI custom node packs into or out of isolation."
    )
    ap.add_argument("--comfy", help="ComfyUI folder (default: $COMFYUI_DIR or the current folder)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("isolate", help="run a custom node pack in an isolated process")
    p.add_argument("pack")
    p.add_argument("--network", default="none", choices=["none", "local", "open"])
    p = sub.add_parser("restore", help="put an isolated pack back into custom_nodes")
    p.add_argument("pack")
    p = sub.add_parser("status", help="isolated packs and their workers")
    p.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    try:
        comfy = find_comfy(a.comfy)
        if a.cmd == "isolate":
            print(isolate(comfy, a.pack, a.network))
        elif a.cmd == "restore":
            print(restore(comfy, a.pack))
        else:
            s = status(comfy)
            print(json.dumps(s, indent=2)) if a.json else _print_status(s)
    except ToolError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0
