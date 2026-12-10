# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2026 muskec06
"""Command line: ``nodecage check <folder>`` and ``nodecage run <folder>``."""

from __future__ import annotations

import argparse
import signal
import sys
import time
from pathlib import Path

from . import __version__
from .manifest import Manifest, ManifestError, check_chain, discover


def _load(folder: str, backend: str | None) -> tuple[list[Manifest], list[str]]:
    manifests = discover(folder)
    if backend:
        manifests = [m.with_overrides(backend=backend) for m in manifests]
    return manifests, check_chain(manifests)


def _print_chain(manifests: list[Manifest], warnings: list[str]) -> None:
    for m in manifests:
        ins = ", ".join(i.topic for i in m.inputs) or "-"
        outs = ", ".join(o.topic for o in m.outputs) or "-"
        print(f"  {m.name:16s} {m.version:10s} in: {ins:20s} out: {outs}")
    for w in warnings:
        print(f"  warning: {w}")


def cmd_check(args: argparse.Namespace) -> int:
    manifests, warnings = _load(args.folder, None)
    print(f"{len(manifests)} plugin(s) in {args.folder}: OK")
    _print_chain(manifests, warnings)
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    from .host import Host, PluginState

    manifests, warnings = _load(args.folder, args.backend)
    print(f"starting {len(manifests)} plugin(s) from {args.folder}")
    _print_chain(manifests, warnings)
    stop = False

    def on_signal(*_: object) -> None:
        nonlocal stop
        stop = True

    signal.signal(signal.SIGINT, on_signal)
    signal.signal(signal.SIGTERM, on_signal)
    with Host(args.run_dir, sandbox=args.sandbox) as host:
        print(f"run dir: {host.run_dir} (logs in {host.log_dir})")
        for m in manifests:
            host.spawn_manifest(m)
        t0 = time.monotonic()
        next_print = t0 + args.interval
        while not stop and (args.duration is None or time.monotonic() - t0 < args.duration):
            time.sleep(0.1)
            if time.monotonic() >= next_print:
                next_print += args.interval
                _print_status(host)
            if all(p.state in (PluginState.EXITED, PluginState.FAILED) for p in host.plugins.values()):
                break
        _print_status(host)
        failed = [p.name for p in host.plugins.values() if p.state is PluginState.FAILED]
    for name in failed:
        print(f"  {name} FAILED; last log lines:")
        for line in host.tail(name, 10):
            print(f"    {line}")
    return 1 if failed else 0


def _print_status(host: object) -> None:
    from .host import Host

    assert isinstance(host, Host)
    parts = []
    for name, p in host.plugins.items():
        st = host.status(name) or {}
        parts.append(
            f"{name}[{p.state.value} in={st.get('frames_in', 0)} out={st.get('frames_out', 0)} restarts={p.restarts}]"
        )
    print("  " + "  ".join(parts), flush=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="nodecage", description="Isolated plugin runtime with zero-copy tensor passing.")
    ap.add_argument("--version", action="version", version=f"nodecage {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("check", help="validate the plugin.toml files in a folder and how they connect")
    p.add_argument("folder")
    p.set_defaults(fn=cmd_check)
    p = sub.add_parser("run", help="start every plugin in a folder and watch them")
    p.add_argument("folder")
    p.add_argument("--run-dir", type=Path, help="sockets, status and logs (default: a new temp folder)")
    p.add_argument("--backend", choices=["auto", "cuda", "shm"], help="override every output's backend")
    p.add_argument("--duration", type=float, help="stop after this many seconds (default: until Ctrl-C)")
    p.add_argument("--interval", type=float, default=2.0, help="seconds between status lines")
    p.add_argument(
        "--sandbox",
        choices=["auto", "require", "off"],
        default="auto",
        help="enforce [permissions]: auto = where the kernel allows (warns otherwise), require = refuse to start",
    )
    p.set_defaults(fn=cmd_run)
    args = ap.parse_args(argv)
    try:
        return args.fn(args)
    except ManifestError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
