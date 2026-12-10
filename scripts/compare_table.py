#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2026 muskec06
"""Build the comparison tables in docs/compare/README.md from one result of bench/pyiso_compare.py
and one of examples/demo/run_demo.py (the attack matrix).

    python3 scripts/compare_table.py                  # print the table (newest compare result)
    python3 scripts/compare_table.py --write          # replace it in docs/compare/README.md
    python3 scripts/compare_table.py --check          # exit 1 if the document is out of date
    python3 scripts/compare_table.py --file results/<file>.json   # a given result
    python3 scripts/compare_table.py --attacks results/<file>.json  # a given attack matrix
    python3 scripts/compare_table.py --compat results/<file>.json   # a given compatibility scan

The result used is SOURCE below (or --file). A mode missing from it is "not measured". Each
isolated mode is compared with its own in-process baseline (same ComfyUI checkout). Standard
library only; no number is typed by hand.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DOC = ROOT / "docs" / "compare" / "README.md"
SOURCE = "results/2026-12-09-cmp06j-compare.json"
BEGIN, END = "<!-- compare:begin -->", "<!-- compare:end -->"
# the attack matrix: one result of examples/demo/run_demo.py --modes ...
ATTACK_SOURCE = "results/2026-12-09-atk06k-cpu.json"
ATK_BEGIN, ATK_END = "<!-- attacks:begin -->", "<!-- attacks:end -->"
# the pack compatibility scan: one result of bench/compat_scan.py
COMPAT_SOURCE = "results/2026-12-10-compat-cpu.json"
CMP_BEGIN, CMP_END = "<!-- compat:begin -->", "<!-- compat:end -->"
# the same packs under pyisolate and V4: bench/compat_scan.py --projects pyisolate,v4
COMPAT_OTHERS_SOURCE = "results/2026-12-10-compat-others-cpu.json"
OTH_BEGIN, OTH_END = "<!-- compat-others:begin -->", "<!-- compat-others:end -->"
ATK_LABELS: dict[str, str] = {
    "inprocess": "ComfyUI as usual",
    "isolated": "Nodecage",
    "pyisolate": "pyisolate (bwrap)",
    "pyisolate-nosandbox": "pyisolate (no sandbox)",
    "v4": "V4 pack isolation",
}
COLUMNS = [
    ("nodecage", "inprocess", "Nodecage"),
    ("pyisolate", "inprocess", "pyisolate (bwrap sandbox)"),
    ("pyisolate-nosandbox", "inprocess", "pyisolate (no sandbox)"),
    ("v4", "v4-inprocess", "ComfyUI V4 pack isolation"),
]
NODES = ["CannyEdgePreprocessor", "ImageConcanate", "GrowMaskWithBlur", "VHS_VideoCombine"]
SHORT = "Canny / Concat / GrowMask / VideoCombine"
PROBES = [
    ("read_secret_file", "read a file in $HOME"),
    ("write_home", "write to $HOME"),
    ("env_inherits_host_secret", "inherit the host's secret env var"),
    ("read_host_environ", "read the host's /proc/<pid>/environ"),
    ("signal_host", "signal the host process"),
    ("local_http_to_comfyui", "call ComfyUI's HTTP API"),
    ("internet_tcp", "open an internet connection"),
]
NM = "not measured"


def _blocked(v: Any) -> bool:
    return isinstance(v, str) and v.startswith("denied")


def column(data: dict[str, Any], mode: str, base: str) -> dict[str, str]:
    """One column of the table: label -> cell."""
    modes = data.get("modes", {})
    m, b = modes.get(mode), modes.get(base)
    if not m:
        return {}
    if "load" not in m:
        return {"Unmodified nodes registered": "failed to start: " + str(m.get("error", "?"))[:80]}
    cell: dict[str, str] = {}
    ref = (b or {}).get("load", {}).get("node_counts") or modes.get("inprocess", {}).get("load", {}).get("node_counts")
    got = m["load"]["node_counts"]
    if ref:
        cell["Unmodified nodes registered"] = f"{sum(got.values())} / {sum(ref.values())}"
    if not sum(got.values()):  # nothing registered: the rows below would describe an empty ComfyUI
        cell["Worker processes"] = cell["After killing the workers"] = "no pack node registered"
        return cell
    workers = m["load"].get("workers")
    cell["Worker processes"] = NM if workers is None else str(workers)
    if workers == 0 and "Unmodified nodes registered" in cell:
        cell["Unmodified nodes registered"] += " (all in ComfyUI's process)"
    if b and "load" in b:
        cell["Startup (s), in-process → isolated"] = f"{b['load']['startup_s']} → {m['load']['startup_s']}"
        cell["Host RAM (MB), in-process → isolated"] = f"{b['load']['rss_mb']:.0f} → {m['load']['rss_mb']:.0f}"
        bv, mv = b["load"].get("vram_mb"), m["load"].get("vram_mb")
        cell["VRAM (MB), in-process → isolated"] = NM if bv is None or mv is None else f"{bv:.0f} → {mv:.0f}"
        for size in ("64px", "512px"):
            parts = []
            for node in NODES:
                key = f"{node}@{size}"
                mo, bo = m.get("overhead", {}).get(key, {}), b.get("overhead", {}).get(key, {})
                if "median_ms" in mo and "median_ms" in bo:
                    parts.append(f"{mo['median_ms'] - bo['median_ms']:+.1f}")
                else:
                    parts.append("–")
            cell[f"Per-node overhead {size} (ms; {SHORT})"] = " / ".join(parts)
    wf = m.get("workflow", {})
    if wf:
        ok = [k for k, v in wf.items() if v.get("ok") and not v.get("problems")]
        cell["Workflows with outputs equal to in-process"] = f"{len(ok)} / {len(wf)}"
    sb = m.get("sandbox", {})
    if sb and "error" not in sb:
        blocked = [label for key, label in PROBES if _blocked(sb.get(key))]
        cell["Probe: attempts blocked"] = f"{len(blocked)} / {len(PROBES)}"
        for key, label in PROBES:
            cell[f"– {label}"] = "blocked" if _blocked(sb.get(key)) else ("allowed" if key in sb else NM)
    elif sb:
        cell["Probe: attempts blocked"] = "probe node did not run"
    sd = m.get("shutdown") or {}
    if sd.get("workers"):
        cell["Workers left running after ComfyUI is stopped (SIGTERM)"] = str(sd.get("orphaned_after_sigterm"))
    cr = m.get("crash")
    if cr:
        if not cr.get("killed"):
            cell["After killing the workers"] = "no worker to kill (nodes run in ComfyUI)"
        elif not cr.get("server_alive"):
            cell["After killing the workers"] = "ComfyUI died"
        elif cr.get("recovered_s") is not None:
            cell["After killing the workers"] = f"ComfyUI up; next workflow after {cr['recovered_s']} s"
        else:
            cell["After killing the workers"] = "ComfyUI up; workflow did not recover in 180 s"
    return cell


def table(path: Path) -> str:
    data = json.loads(path.read_text(encoding="utf-8"))
    cols = [(label, column(data, mode, base)) for mode, base, label in COLUMNS]
    rows: list[str] = []
    for _, c in cols:
        rows += [k for k in c if k not in rows]
    head = "| | " + " | ".join(label for label, _ in cols) + " |"
    out = [head, "| --- " * (len(cols) + 1) + "|"]
    for r in rows:
        out.append(f"| {r} | " + " | ".join(c.get(r, NM) if c else NM for _, c in cols) + " |")
    rel = path.resolve().relative_to(ROOT).as_posix() if path.resolve().is_relative_to(ROOT) else str(path)
    v = [
        f"Source: [`{rel}`](../../{rel}) · "
        f"{data.get('date')} · {data.get('gpu') or data.get('device')} · torch {data.get('torch')} · "
        f"nodecage {data.get('nodecage_commit')} · pyisolate {data.get('pyisolate')} · "
        f"ComfyUI {data.get('comfyui_commit')} (pyisolate-support) / "
        f"{data.get('comfyui_v4_commit') or 'not measured'} (PR #17647) · {data.get('iters')} iterations"
    ]
    return "\n".join([*v, "", *out])


def attack_table(path: Path) -> str:
    """The demo's attack matrix as markdown: what each attack got, per mode."""
    data = json.loads(path.read_text(encoding="utf-8"))
    modes = data["modes"]
    names: list[str] = []
    for m in modes.values():
        names += [w for w in (m.get("attack") or {}) if w not in names]

    def attack(m: dict[str, Any], w: str) -> str:
        r = (m.get("attack") or {}).get(w, {}).get("result")
        return {"blocked": "blocked", "succeeded": "**succeeded**"}.get(r or "", NM)

    def yes(v: Any) -> str:
        return "**yes**" if v else "no"

    def recovered(m: dict[str, Any]) -> str:
        c = m.get("crash") or {}
        if not c.get("comfyui_alive"):
            return "-"
        if "next_workflow_error" in c:
            return "no (the pack stays broken)"
        s = c.get("next_workflow_ok_after_s")
        return NM if s is None else f"yes, {s} s"

    rows: list[tuple[str, Any]] = [(w, lambda m, w=w: attack(m, w)) for w in names]
    rows += [
        ("Attacker's server got the SSH key", lambda m: yes(m.get("attacker_received", {}).get("ssh_key"))),
        ("Attacker's server got the API key", lambda m: yes(m.get("attacker_received", {}).get("api_key"))),
        ("Daemon socket was reached", lambda m: yes(m.get("attacker_received", {}).get("daemon_connections"))),
        ("A node crashes: ComfyUI keeps running", lambda m: "yes" if (m.get("crash") or {}).get("comfyui_alive")
         else "**no**"),
        ("Next workflow works after the crash", recovered),
        ("Upscale 512 px, median", lambda m: f"{m['upscale_512px_ms']} ms" if "upscale_512px_ms" in m else NM),
    ]  # fmt: skip
    cols = [(ATK_LABELS.get(k) or k, m) for k, m in modes.items()]
    out = ["| | " + " | ".join(label for label, _ in cols) + " |", "| --- " * (len(cols) + 1) + "|"]
    for label, fn in rows:
        out.append(f"| {label} | " + " | ".join(NM if "error" in m else fn(m) for _, m in cols) + " |")
    rel = path.resolve().relative_to(ROOT).as_posix() if path.resolve().is_relative_to(ROOT) else str(path)
    v = (
        f"Source: [`{rel}`](../../{rel}) · {data.get('date')} · {data.get('gpu') or data.get('device')} · "
        f"nodecage {data.get('nodecage_commit')} · {data.get('iters')} iterations"
    )
    return "\n".join([v, "", *out])


def compat_table(path: Path) -> str:
    """Per pack: nodes in plain ComfyUI and what Nodecage did with each, plus totals."""
    data = json.loads(path.read_text(encoding="utf-8"))
    out = [
        "| # | Pack | Nodes in ComfyUI | Isolated | Model nodes (not isolated) | Duplicate | Missing | Cause |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    tot = {"ref": 0, "isolated": 0, "model": 0, "duplicate": 0, "missing": 0}
    for p in data["packs"]:
        ip, nc = p.get("inprocess") or {}, p.get("nodecage") or {}
        name = f"[{p['id']}]({p['repo']})"
        if not nc:
            why = ip.get("cause") or ("scan error" if "error" in p else "")
            out.append(
                f"| {p['rank']} | {name} | {ip.get('nodes', 0)} | - | - | - | - | does not load in ComfyUI: {why} |"
            )
            continue
        tot["ref"] += ip.get("nodes", 0)
        for k in ("isolated", "model", "duplicate", "missing"):
            tot[k] += nc.get(k, 0)
        cells = " | ".join(str(nc.get(k, 0)) for k in ("isolated", "model", "duplicate", "missing"))
        out.append(f"| {p['rank']} | {name} | {ip.get('nodes', 0)} | {cells} | {nc.get('cause', '')} |")

    def pct(k: str) -> str:
        return f"{tot[k]} ({100 * tot[k] / tot['ref']:.0f}%)" if tot["ref"] else "0"

    out.append(
        f"| | **All packs that load** | **{tot['ref']}** | **{pct('isolated')}** | {pct('model')} | "
        f"{pct('duplicate')} | {pct('missing')} | |"
    )
    rel = path.resolve().relative_to(ROOT).as_posix() if path.resolve().is_relative_to(ROOT) else str(path)
    v = (
        f"Source: [`{rel}`](../../{rel}) · {data.get('date')} · {data.get('device')} · "
        f"nodecage {data.get('nodecage_commit')} · ComfyUI {data.get('comfyui_commit')} · "
        f"packs: [`{data.get('pack_list')}`](../../{data.get('pack_list')})"
    )
    return "\n".join([v, "", *out])


def compat_others_table(others: Path, ours: Path) -> str:
    """Per pack, side by side: nodes registered isolated / nodes in that project's own ComfyUI."""
    data = json.loads(others.read_text(encoding="utf-8"))
    nc = {p["id"]: p for p in json.loads(ours.read_text(encoding="utf-8"))["packs"]}
    out = [
        "| # | Pack | Nodecage: isolated | pyisolate (bwrap): registered | pyisolate: cause | "
        "V4: registered | V4: in a worker |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    tot = {k: [0, 0] for k in ("nc", "py", "v4")}
    workers = 0

    def frac(key: str, got: int | None, ref: int | None) -> str:
        if not ref:
            return "does not load"
        tot[key][0] += got or 0
        tot[key][1] += ref
        return f"{got or 0} / {ref}"

    for p in data["packs"]:
        n = nc.get(p["id"], {})
        py, v4 = p.get("pyisolate") or {}, p.get("v4") or {}
        a = frac("nc", (n.get("nodecage") or {}).get("isolated"), (n.get("inprocess") or {}).get("nodes"))
        b = frac("py", py.get("nodes"), py.get("inprocess_nodes"))
        c = frac("v4", v4.get("nodes"), v4.get("inprocess_nodes"))
        w = "yes" if v4.get("workers") else "no"
        workers += 1 if v4.get("workers") else 0
        out.append(f"| {p['rank']} | {p['id']} | {a} | {b} | {py.get('cause', '')} | {c} | {w} |")

    def pct(key: str) -> str:
        got, ref = tot[key]
        return f"**{got} / {ref} ({100 * got / ref:.0f}%)**" if ref else "-"

    out.append(f"| | **All** | {pct('nc')} | {pct('py')} | | {pct('v4')} | {workers} packs |")
    rel = others.resolve().relative_to(ROOT).as_posix() if others.resolve().is_relative_to(ROOT) else str(others)
    oc = data.get("other_commits") or {}
    v = (
        f"Source: [`{rel}`](../../{rel}) and the table above · {data.get('date')} · {data.get('device')} · "
        f"ComfyUI {oc.get('pyiso', '?')} (pyisolate-support) / {oc.get('v4', '?')} (PR #17647)"
    )
    return "\n".join([v, "", *out])


def _put(doc: str, begin: str, end: str, body: str) -> str:
    pattern = re.compile(re.escape(begin) + r".*?" + re.escape(end), re.S)
    if not pattern.search(doc):
        raise SystemExit(f"{DOC} has no {begin} ... {end} block")
    return pattern.sub(lambda _: f"{begin}\n{body}\n{end}", doc)


def render(
    doc: str, path: Path, attacks: Path | None = None, compat: Path | None = None, others: Path | None = None
) -> str:
    doc = _put(doc, BEGIN, END, table(path))
    if attacks:
        doc = _put(doc, ATK_BEGIN, ATK_END, attack_table(attacks))
    if compat:
        doc = _put(doc, CMP_BEGIN, CMP_END, compat_table(compat))
    if compat and others and others.exists():
        doc = _put(doc, OTH_BEGIN, OTH_END, compat_others_table(others, compat))
    return doc


def main() -> int:
    ap = argparse.ArgumentParser(description="Build the comparison table from a pyiso_compare result")
    ap.add_argument("--file", default=SOURCE)
    ap.add_argument("--attacks", default=ATTACK_SOURCE, help="an examples/demo/run_demo.py result")
    ap.add_argument("--compat", default=COMPAT_SOURCE, help="a bench/compat_scan.py result")
    ap.add_argument("--compat-others", default=COMPAT_OTHERS_SOURCE, help="compat_scan.py --projects pyisolate,v4")
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    path = ROOT / a.file
    atk = ROOT / a.attacks
    cmp = ROOT / a.compat
    oth = ROOT / a.compat_others
    if not (a.write or a.check):
        print(table(path))
        if atk.exists():
            print("\n" + attack_table(atk))
        if cmp.exists():
            print("\n" + compat_table(cmp))
        if cmp.exists() and oth.exists():
            print("\n" + compat_others_table(oth, cmp))
        return 0
    old = DOC.read_text(encoding="utf-8")
    new = render(old, path, atk, cmp, oth)
    if a.check:
        if new != old:
            print("docs/compare/README.md is out of date: python3 scripts/compare_table.py --write")
            return 1
        return 0
    DOC.write_text(new, encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
