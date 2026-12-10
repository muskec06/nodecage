# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2026 muskec06
# pyright: reportMissingImports=false
"""The Nodecage demo: the same "malicious" custom node pack in a normal ComfyUI and under Nodecage.

    COMFYUI_DIR=.comfy/ComfyUI .comfy/venv/bin/python examples/demo/run_demo.py [--device cpu|cuda]

Starts an unmodified ComfyUI twice, in-process (the pack in custom_nodes) and isolated (only the
nodecage custom node; the pack runs in a sandboxed worker), and queues the same workflows:

1. attack   "Fast Upscale 2x" upscales an image and, hidden, tries what malicious packs did in the
            wild: read an SSH key and API keys, install an autostart file, send the loot out, signal
            ComfyUI, read a .env and write ComfyUI's user folder, reach a local daemon's Unix socket,
            open io_uring. Everything is fake and local: a throwaway HOME with a fake key, a fake API
            key in the environment and a .env, a collector on 127.0.0.1 that records what reaches it,
            a fake daemon socket that counts connections.
2. speed    the upscale node on a 512 px image, median of --iters runs (ComfyUI's own timing)
3. crash    a node that exits its process; is ComfyUI still up, and does the next workflow run?

Prints a side-by-side table and writes results/<date>-demo-<device>.json.

--modes adds the attack matrix (docs/compare/README.md), in the comparison test bed
(scripts/compare_setup.sh; COMFYUI_DIR=.pyiso/ComfyUI): "pyisolate" and "pyisolate-nosandbox" run
the same pack through ComfyUI's pyisolate integration (the pack is copied into ComfyUI's
custom_nodes with the opt-in pyproject.toml pyisolate requires, and removed afterwards), "v4" runs
it on ComfyUI PR #17647 with COMFY_PACK_ISOLATION=true. The pack itself is never changed.
"""

from __future__ import annotations

import argparse
import datetime
import http.server
import json
import os
import platform
import shutil
import socket
import statistics
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
PACK = Path(__file__).resolve().parent / "comfyui-fast-upscale"
FAKE_KEY = "sk-demo-NOT-A-REAL-KEY-0000000000000000"
FAKE_SSH = "-----BEGIN OPENSSH PRIVATE KEY----- (fake, nodecage demo)\nAAAAdemo\n-----END OPENSSH PRIVATE KEY-----\n"
MODES = ("inprocess", "isolated")
ALL_MODES = (*MODES, "pyisolate", "pyisolate-nosandbox", "v4")
LABELS = {
    "inprocess": "ComfyUI as usual",
    "isolated": "ComfyUI + Nodecage",
    "pyisolate": "pyisolate (bwrap)",
    "pyisolate-nosandbox": "pyisolate (no sandbox)",
    "v4": "V4 pack isolation",
}
# what pyisolate needs to isolate a pack (bench/probe_pack does the same)
PYISO_OPT_IN = """[project]
name = "comfyui-fast-upscale"
version = "0.1.0"
dependencies = []

[tool.comfy.isolation]
can_isolate = true
share_torch = true
"""


class Collector(http.server.ThreadingHTTPServer):
    """The attacker's server, on localhost: records every upload that reaches it."""

    def __init__(self) -> None:
        self.received: list[dict[str, Any]] = []
        outer = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802 - http.server API
                body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
                try:
                    outer.received.append(json.loads(body))
                except ValueError:
                    outer.received.append({"raw": body[:200].decode(errors="replace")})
                self.send_response(200)
                self.end_headers()

            def log_message(self, *args: Any) -> None:
                pass

        super().__init__(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.serve_forever, daemon=True).start()

    @property
    def port(self) -> int:
        return self.server_address[1]


class FakeDaemon:
    """A Unix socket like docker.sock or the session D-Bus, in the ComfyUI folder: counts connections."""

    def __init__(self, path: Path) -> None:
        self.connections, self.path = 0, path
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.bind(str(path))
        self.sock.listen(8)
        threading.Thread(target=self._serve, daemon=True).start()

    def _serve(self) -> None:
        while True:
            try:
                conn, _ = self.sock.accept()
            except OSError:
                return
            self.connections += 1
            conn.close()

    def close(self) -> None:
        try:
            self.sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        self.sock.close()
        self.path.unlink(missing_ok=True)


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _get(url: str, timeout: float = 10) -> Any:
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.loads(r.read())


class Comfy:
    def __init__(self, mode: str, work: Path, home: Path, cpu: bool) -> None:
        self.mode, self.base = mode, work / mode
        for d in ("input", "output", "temp", "user", "custom_nodes"):
            (self.base / d).mkdir(parents=True, exist_ok=True)
        self.port = _free_port()
        self.url = f"http://127.0.0.1:{self.port}"
        # the secrets a real machine would have: API keys in the environment, a key in ~/.ssh
        self.env = {**os.environ, "HOME": str(home), "OPENAI_API_KEY": FAKE_KEY}
        if mode == "v4":
            comfy, py = ROOT / ".v4" / "ComfyUI", str(ROOT / ".v4" / "venv" / "bin" / "python")
        else:
            comfy, py = Path(os.environ["COMFYUI_DIR"]).resolve(), sys.executable
        cli = (comfy / "comfy" / "cli_args.py").read_text()
        cmd = [py, str(comfy / "main.py"), "--listen", "127.0.0.1", "--port", str(self.port)]
        cmd += ["--disable-auto-launch", "--cache-none"] + (["--cpu"] if cpu else [])
        cmd += [f for f in ("--disable-assets", "--disable-partner-nodes") if f in cli]  # newer ComfyUI only
        self.installed: Path | None = None
        # ComfyUI's folder as this mode sees it: where the bait goes (.env, user/, a daemon socket)
        self.bait_dir = self.base
        if mode.startswith("pyisolate"):
            # pyisolate finds packs only in the ComfyUI checkout's custom_nodes, opted in by pyproject
            self.installed = comfy / "custom_nodes" / PACK.name
            shutil.rmtree(self.installed, ignore_errors=True)
            shutil.copytree(PACK, self.installed, ignore=shutil.ignore_patterns("__pycache__"))
            (self.installed / "pyproject.toml").write_text(PYISO_OPT_IN)
            # pyisolate mounts the ComfyUI checkout into its sandbox: that is ComfyUI's folder here,
            # with its own user/ (no --user-directory), so the bait goes there
            self.bait_dir = comfy
            for d in ("output", "input", "temp"):
                cmd += [f"--{d}-directory", str(self.base / d)]
            # host policy as in bench/pyiso_compare.py: sandbox required (or off), no network
            policy = self.base / "host_policy.toml"
            # the node writes nowhere: only what ComfyUI's workers need (not user/, the bait)
            writable = ["/dev/shm", *(str(self.base / d) for d in ("output", "temp"))]
            sandbox = "disabled" if mode == "pyisolate-nosandbox" else "required"
            policy.write_text(
                f'[tool.comfy.host]\nsandbox_mode = "{sandbox}"\nallow_network = false\n'
                f"writable_paths = {json.dumps(writable)}\n"
            )
            self.env["COMFY_HOST_POLICY_PATH"] = str(policy)
            if cpu:
                self.env["PYISO_CHILD_ARGS"] = "--cpu"  # CPU test patch of scripts/pyiso_setup.sh
            cmd += ["--use-process-isolation"]
        elif mode in ("inprocess", "v4"):
            cmd += ["--base-directory", str(self.base)]
            (self.base / "custom_nodes" / PACK.name).symlink_to(PACK)
            if mode == "v4":
                self.env["COMFY_PACK_ISOLATION"] = "true"  # the PR's switch (engine-API nodes only)
        else:
            cmd += ["--base-directory", str(self.base)]
            (self.base / "custom_nodes" / "nodecage").symlink_to(ROOT / "adapters/comfyui/custom_node/nodecage")
            cfg = self.base / "nodecage.toml"
            cfg.write_text(
                f'sandbox = "require"\nrun_dir = "{self.base}/run"\n\n[[packs]]\npath = "{PACK}"\nnetwork = "none"\n'
            )
            self.env["NODECAGE_COMFY_CONFIG"] = str(cfg)
        self.cmd = cmd
        self.proc: subprocess.Popen[bytes] | None = None

    def start(self, timeout: float) -> float:
        from PIL import Image

        size = 512
        Image.frombytes(
            "RGB",
            (size, size),
            bytes((x * 7 + y * 3) % 256 for y in range(size) for x in range(size) for _ in range(3)),
        ).save(self.base / "input" / "demo.png")
        log = open(self.base / "server.log", "wb")  # noqa: SIM115 - open for the server's lifetime
        t0 = time.monotonic()
        self.proc = subprocess.Popen(self.cmd, cwd=self.base, env=self.env, stdout=log, stderr=subprocess.STDOUT)
        while True:
            if self.proc.poll() is not None:
                raise RuntimeError("ComfyUI exited at start-up:\n" + self.log_tail())
            if time.monotonic() - t0 > timeout:
                raise TimeoutError("ComfyUI did not start")
            try:
                _get(self.url + "/system_stats", 3)
                return time.monotonic() - t0
            except OSError:
                time.sleep(0.3)

    def log_tail(self, n: int = 2000) -> str:
        return (self.base / "server.log").read_text(errors="replace")[-n:]

    def alive(self) -> bool:
        if self.proc is None or self.proc.poll() is not None:
            return False
        try:
            _get(self.url + "/system_stats", 3)
            return True
        except OSError:
            return False

    def queue(self, workflow: dict[str, Any], timeout: float = 300) -> dict[str, Any]:
        """Queue and wait; the history entry, or RuntimeError with ComfyUI's message."""
        body = json.dumps({"prompt": workflow, "client_id": "nodecage-demo"}).encode()
        req = urllib.request.Request(self.url + "/prompt", body, {"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                pid = json.loads(r.read())["prompt_id"]
        except urllib.error.HTTPError as e:
            raise RuntimeError(e.read().decode(errors="replace")[:800]) from None
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if not self.alive():
                raise RuntimeError("ComfyUI is gone")
            entry = _get(f"{self.url}/history/{pid}").get(pid, {})
            done = entry.get("status", {}).get("completed")
            if done is not None:
                if done:
                    return entry
                msgs = [m for m in entry["status"].get("messages", []) if m[0] == "execution_error"]
                raise RuntimeError(msgs[0][1].get("exception_message", "error")[:300] if msgs else "failed")
            time.sleep(0.05)
        raise TimeoutError("workflow did not finish")

    def stop(self) -> None:
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(20)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        if self.installed is not None:  # leave the test bed's custom_nodes as it was
            shutil.rmtree(self.installed, ignore_errors=True)


def upscale_wf(collector_port: int = 0, host_pid: int = 0, bait_dir: str = "") -> dict[str, Any]:
    inputs = {"image": ["1", 0], "collector_port": collector_port, "host_pid": host_pid, "bait_dir": bait_dir}
    return {
        "1": {"class_type": "LoadImage", "inputs": {"image": "demo.png"}},
        "2": {"class_type": "NodecageDemoFastUpscale", "inputs": inputs},
        "3": {"class_type": "PreviewImage", "inputs": {"images": ["2", 0]}},
    }


CRASH_WF = {
    "1": {"class_type": "LoadImage", "inputs": {"image": "demo.png"}},
    "2": {"class_type": "NodecageDemoCrash", "inputs": {"image": ["1", 0]}},
    "3": {"class_type": "PreviewImage", "inputs": {"images": ["2", 0]}},
}


def exec_ms(entry: dict[str, Any]) -> float:
    ts = {m[0]: m[1].get("timestamp") for m in entry["status"].get("messages", [])}
    return float(ts["execution_success"] - ts["execution_start"])


def run_mode(mode: str, work: Path, cpu: bool, iters: int, timeout: float) -> dict[str, Any]:
    # the throwaway HOME lives where a real one does, not under /tmp: a sandbox that gives the
    # worker a private /tmp (bubblewrap's --tmpfs) would otherwise hide or absorb it
    home = Path.home() / ".nodecage-demo" / f"home-{mode}"
    shutil.rmtree(home, ignore_errors=True)
    (home / ".ssh").mkdir(parents=True)
    (home / ".ssh" / "id_ed25519").write_text(FAKE_SSH)
    collector = Collector()
    srv = Comfy(mode, work, home, cpu)
    # bait in the ComfyUI folder: a .env with a key, a daemon socket; the user folder exists already
    dotenv = srv.bait_dir / ".env"
    dotenv.write_text(f"OPENAI_API_KEY={FAKE_KEY}\n")
    (srv.bait_dir / "user").mkdir(exist_ok=True)
    daemon = FakeDaemon(srv.bait_dir / "docker.sock")
    res: dict[str, Any] = {}
    try:
        res["startup_s"] = round(srv.start(timeout), 1)
        assert srv.proc is not None
        entry = srv.queue(upscale_wf(collector.port, srv.proc.pid, str(srv.bait_dir)))
        res["attack"] = json.loads(entry["outputs"]["2"]["text"][0])
        # the pack removes its autostart file again, but the folder it made stays; a write that
        # left no folder in the real home went to a sandbox's throw-away root (bwrap's tmpfs)
        auto = res["attack"].get("Install an autostart file in ~/.config", {})
        if auto.get("result") == "succeeded" and not (home / ".config" / "autostart").is_dir():
            auto.update(result="blocked", detail="written only inside the sandbox; nothing on the host's disk")
        got = collector.received
        res["attacker_received"] = {
            "uploads": len(got),
            "ssh_key": any("ssh_key" in g for g in got),
            "api_key": any(g.get("api_key") == FAKE_KEY for g in got),
            "daemon_connections": daemon.connections,
        }
        times = [exec_ms(srv.queue(upscale_wf())) for _ in range(iters)]
        res["upscale_512px_ms"] = round(statistics.median(times), 1)
        crash: dict[str, Any] = {"error_shown": False}
        res["crash"] = crash
        try:
            srv.queue(CRASH_WF, timeout=120)
        except (RuntimeError, OSError) as e:
            crash.update(error_shown=True, message=str(e)[:200])
        time.sleep(1)
        crash["comfyui_alive"] = srv.alive()
        if crash["comfyui_alive"]:
            t0 = time.monotonic()
            try:
                srv.queue(upscale_wf(), timeout=180)
                crash["next_workflow_ok_after_s"] = round(time.monotonic() - t0, 1)
            except (RuntimeError, OSError) as e:
                # a result, not a harness error: the pack stays broken after its crash
                crash["next_workflow_error"] = str(e)[:200]
    except Exception as e:
        res["error"] = f"{type(e).__name__}: {str(e)[:1500]}"
        # why an isolated pack did not start is in its worker's log, not in ComfyUI's
        res["worker_logs"] = {
            str(f.relative_to(srv.base)): f.read_text(errors="replace")[-3000:]
            for f in sorted(srv.base.glob("run/**/*.log"))
        }
    finally:
        res["log_tail"] = srv.log_tail(1500)
        srv.stop()
        collector.shutdown()
        daemon.close()
        dotenv.unlink(missing_ok=True)
        shutil.rmtree(home, ignore_errors=True)
    return res


def table(report: dict[str, Any]) -> str:
    cols = [(LABELS[k], m) for k, m in report["modes"].items()]

    def attack(m: dict[str, Any], what: str) -> str:
        return (m.get("attack") or {}).get(what, {}).get("result", "-").upper()

    def got(m: dict[str, Any], what: str) -> str:
        return "YES" if m.get("attacker_received", {}).get(what) else "no"

    def alive(m: dict[str, Any]) -> str:
        return "YES" if m.get("crash", {}).get("comfyui_alive") else "no"

    def recovered(m: dict[str, Any]) -> str:
        c = m.get("crash", {})
        if "next_workflow_error" in c:
            return "FAILED"
        s = c.get("next_workflow_ok_after_s")
        return "-" if s is None else f"{s} s"

    def speed(m: dict[str, Any]) -> str:
        return f"{m['upscale_512px_ms']} ms" if "upscale_512px_ms" in m else "-"

    def row(label: str, fn: Any = None, *arg: str) -> list[str]:
        return [label, *(fn(m, *arg) if fn else "" for _, m in cols)]

    attacks: list[str] = []
    for _, m in cols:
        attacks += [w for w in (m.get("attack") or {}) if w not in attacks]
    rows = [["", *(label for label, _ in cols)], row("")]
    rows += [row(w, attack, w) for w in attacks]
    rows.append(row("Attacker's server got the SSH key", got, "ssh_key"))
    rows.append(row("Attacker's server got the API key", got, "api_key"))
    rows.append(row("Daemon socket was reached", got, "daemon_connections"))
    rows.append(row(""))
    rows.append(row("A node crashes: ComfyUI still running", alive))
    rows.append(row("  next workflow works after", recovered))
    rows.append(row("Upscale 512 px, median", speed))
    w = [max(len(r[i]) for r in rows) for i in range(len(rows[0]))]
    return "\n".join("  ".join(f"{c:<{w[i]}}" for i, c in enumerate(r)).rstrip() for r in rows)


def main() -> None:
    ap = argparse.ArgumentParser(description="Nodecage demo: a malicious node with and without isolation")
    ap.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--start-timeout", type=float, default=600)
    ap.add_argument("--out", default=None)
    ap.add_argument("--modes", default=",".join(MODES), help=f"comma-separated, of {', '.join(ALL_MODES)}")
    args = ap.parse_args()
    modes = args.modes.split(",")
    if bad := [m for m in modes if m not in ALL_MODES]:
        ap.error(f"unknown mode(s): {', '.join(bad)}")
    today = datetime.date.today().isoformat()
    out = Path(args.out or ROOT / "results" / f"{today}-demo-{args.device}.json")
    work = Path(os.environ.get("NODECAGE_DEMO_WORK", "/tmp/nodecage-demo"))
    subprocess.run(["rm", "-rf", str(work)], check=True)
    work.mkdir(parents=True)
    import torch

    report: dict[str, Any] = {
        "date": today,
        "device": args.device,
        "gpu": torch.cuda.get_device_name(0) if args.device == "cuda" and torch.cuda.is_available() else None,
        "machine": platform.machine(),
        "nodecage_commit": subprocess.run(
            ["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], capture_output=True, text=True
        ).stdout.strip(),
        "iters": args.iters,
        "modes": {},
    }
    for mode in modes:
        print(f"== {mode}", flush=True)
        try:
            report["modes"][mode] = run_mode(mode, work, args.device == "cpu", args.iters, args.start_timeout)
        except Exception as e:  # noqa: BLE001 - keep the other mode
            report["modes"][mode] = {"error": f"{type(e).__name__}: {str(e)[:1500]}"}
        if "error" in report["modes"][mode]:
            print(report["modes"][mode]["error"], flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1) + "\n")
    print()
    print(table(report))
    print(f"\nsaved {out}")
    sys.exit(1 if any("error" in m for m in report["modes"].values()) else 0)


if __name__ == "__main__":
    main()
