# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2026 muskec06
# pyright: reportMissingImports=false
"""Head-to-head: in-process vs nodecage vs pyisolate vs ComfyUI's V4 pack isolation.

Runs in the comparison test bed (scripts/compare_setup.sh): ComfyUI's pyisolate-support branch
(modes inprocess, nodecage, pyisolate*), ComfyUI pull request #17647 (modes v4-inprocess, v4:
``COMFY_PACK_ISOLATION=true``, its own venv), the same three target packs and a probe pack
(bench/probe_pack), all black-box through ComfyUI's HTTP API, one server per mode:

    .pyiso/venv/bin/python bench/pyiso_compare.py [--device cpu|cuda] [--iters 20] [--out results/...json]

Parts, saved after each (a later failure or timeout keeps the earlier ones):
  load      startup time, which pack nodes register, idle memory (RSS, VRAM if nvidia-smi)
  workflow  the reference workflow (tests/comfy/api_run.WORKFLOW) and a Canny-only workflow;
            outputs compared with in-process (same tolerance as tests/comfy)
  overhead  per-node cost: one workflow per node (LoadImage -> node -> preview), --cache-none,
            time between ComfyUI's execution_start and execution_success messages; minus the
            in-process time of the same workflow = isolation cost of that node
  crash     every worker process of the server is SIGKILLed; is the server alive, when does
            the Canny workflow succeed again
  sandbox   the probe node: secret file read, home write, inherited/host environment, signal
            to the host, HTTP to ComfyUI, internet

Mode "pyisolate" uses --use-process-isolation with a host policy: sandbox required, no network,
writable output/input/temp/user and /dev/shm. On CPU two test patches apply (pyiso_setup.sh);
both are no-ops on a GPU machine.
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import platform
import secrets
import signal
import socket
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests" / "comfy"))
COMFY = ROOT / ".pyiso" / "ComfyUI"
PACKS = ["ComfyUI-KJNodes", "comfyui_controlnet_aux", "ComfyUI-VideoHelperSuite", "nodecage_probe"]
COMFY_V4 = ROOT / ".v4" / "ComfyUI"
PY_V4 = ROOT / ".v4" / "venv" / "bin" / "python"
MODES = ["inprocess", "nodecage", "pyisolate", "pyisolate-nosandbox", "v4-inprocess", "v4"]


def comfy_root(mode: str) -> Path:
    return COMFY_V4 if mode.startswith("v4") else COMFY
SIZES = {"64px": 64, "512px": 512}
TOKEN_ENV = "NODECAGE_PROBE_TOKEN"


def node_workflows(size: str) -> dict[str, dict[str, Any]]:
    """One small workflow per measured node; the image comes from LoadImage (in-process everywhere)."""
    img = f"pattern_{size}.png"
    load = {"1": {"class_type": "LoadImage", "inputs": {"image": img}}}
    prev = {"class_type": "PreviewImage", "inputs": {"images": ["2", 0]}}
    res = SIZES[size]
    return {
        "CannyEdgePreprocessor": {
            **load,
            "2": {
                "class_type": "CannyEdgePreprocessor",
                "inputs": {"image": ["1", 0], "low_threshold": 50, "high_threshold": 150, "resolution": res},
            },
            "3": prev,
        },
        "ImageConcanate": {
            **load,
            "2": {
                "class_type": "ImageConcanate",
                "inputs": {"image1": ["1", 0], "image2": ["1", 0], "direction": "right", "match_image_size": True},
            },
            "3": prev,
        },
        "GrowMaskWithBlur": {
            **load,
            "4": {"class_type": "ImageToMask", "inputs": {"image": ["1", 0], "channel": "red"}},
            "5": {
                "class_type": "GrowMaskWithBlur",
                "inputs": {
                    "mask": ["4", 0],
                    "expand": 3,
                    "incremental_expandrate": 0.0,
                    "tapered_corners": True,
                    "flip_input": False,
                    "blur_radius": 2.0,
                    "lerp_alpha": 1.0,
                    "decay_factor": 1.0,
                },
            },
            "2": {"class_type": "MaskToImage", "inputs": {"mask": ["5", 0]}},
            "3": prev,
        },
        "VHS_VideoCombine": {
            **load,
            "2": {"class_type": "RepeatImageBatch", "inputs": {"image": ["1", 0], "amount": 8}},
            "3": {
                "class_type": "VHS_VideoCombine",
                "inputs": {
                    "images": ["2", 0],
                    "frame_rate": 8,
                    "loop_count": 0,
                    "filename_prefix": "bench",
                    "format": "video/h264-mp4",
                    "pingpong": False,
                    "save_output": False,
                    "pix_fmt": "yuv420p",
                    "crf": 19,
                    "save_metadata": False,
                    "trim_to_audio": False,
                },
            },
        },
    }


CANNY_ONLY: dict[str, Any] = {
    "1": {"class_type": "LoadImage", "inputs": {"image": "nodecage_pattern.png"}},
    "2": {
        "class_type": "CannyEdgePreprocessor",
        "inputs": {"image": ["1", 0], "low_threshold": 50, "high_threshold": 150, "resolution": 64},
    },
    "7": {"class_type": "SaveImage", "inputs": {"images": ["2", 0], "filename_prefix": "canny"}},
}


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _get(url: str, timeout: float = 10) -> Any:
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.loads(r.read())


def _descendants(pid: int) -> list[int]:
    children: dict[int, list[int]] = {}
    for d in Path("/proc").iterdir():
        if not d.name.isdigit():
            continue
        try:
            ppid = int((d / "stat").read_text().rsplit(")", 1)[1].split()[1])
        except (OSError, IndexError, ValueError):
            continue
        children.setdefault(ppid, []).append(int(d.name))
    out, todo = [], [pid]
    while todo:
        for c in children.get(todo.pop(), []):
            out.append(c)
            todo.append(c)
    return out


def _cmdline(pid: int) -> str:
    try:
        return Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace")
    except OSError:
        return ""


def _rss_mb(pids: list[int]) -> float:
    total = 0
    for p in pids:
        try:
            for line in Path(f"/proc/{p}/status").read_text().splitlines():
                if line.startswith("VmRSS:"):
                    total += int(line.split()[1])
        except OSError:
            pass
    return round(total / 1024, 1)


def _vram_mb(pids: list[int]) -> float | None:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=20,
        ).stdout
    except (OSError, subprocess.TimeoutExpired):
        return None
    used = {int(a): float(b) for a, b in (ln.split(",") for ln in out.strip().splitlines() if "," in ln)}
    return round(sum(used.get(p, 0.0) for p in pids), 1)


class Server:
    """One ComfyUI server in one mode, with its own directories under `work/<mode>`."""

    def __init__(self, mode: str, work: Path, cpu: bool, token: str):
        self.mode, self.cpu = mode, cpu
        self.base = work / mode
        for d in ("input", "output", "temp", "user", "custom_nodes"):
            (self.base / d).mkdir(parents=True, exist_ok=True)
        self.port = _free_port()
        self.url = f"http://127.0.0.1:{self.port}"
        self.env = {**os.environ, TOKEN_ENV: token}
        self.proc: subprocess.Popen[bytes] | None = None
        self.startup_s = 0.0

    def _cmd(self) -> list[str]:
        b = self.base
        py = str(PY_V4) if self.mode.startswith("v4") else sys.executable
        cmd = [py, str(comfy_root(self.mode) / "main.py"), "--listen", "127.0.0.1", "--port", str(self.port)]
        cmd += ["--disable-auto-launch", "--cache-none"] + (["--cpu"] if self.cpu else [])
        cmd += ["--output-directory", str(b / "output"), "--input-directory", str(b / "input")]
        cmd += ["--temp-directory", str(b / "temp"), "--user-directory", str(b / "user")]
        if self.mode == "nodecage":
            # only the nodecage custom node; it serves the packs from sandboxed workers
            (b / "custom_nodes" / "nodecage").symlink_to(ROOT / "adapters/comfyui/custom_node/nodecage")
            cfg = b / "nodecage.toml"
            lines = [f'sandbox = "{os.environ.get("NODECAGE_SANDBOX", "require")}"', f'run_dir = "{b}/run"']
            for p in PACKS:
                lines += ["[[packs]]", f'path = "{COMFY / "custom_nodes" / p}"']
            cfg.write_text("\n".join(lines) + "\n")
            self.env["NODECAGE_COMFY_CONFIG"] = str(cfg)
            cmd += ["--base-directory", str(b)]
        elif self.mode.startswith("pyisolate"):
            # pyisolate-nosandbox: the same with bubblewrap off, for where bwrap cannot run
            # (Colab: it may not mount a new /proc), so speed and compatibility still get measured
            sandbox = "disabled" if self.mode == "pyisolate-nosandbox" else "required"
            policy = b / "host_policy.toml"
            writable = ["/dev/shm", *(str(b / d) for d in ("output", "input", "temp", "user"))]
            policy.write_text(
                f'[tool.comfy.host]\nsandbox_mode = "{sandbox}"\nallow_network = false\n'
                f"writable_paths = {json.dumps(writable)}\n"
            )
            self.env["COMFY_HOST_POLICY_PATH"] = str(policy)
            if self.cpu:
                self.env["PYISO_CHILD_ARGS"] = "--cpu"
            cmd += ["--use-process-isolation"]
        elif self.mode == "v4":
            # the PR's own switch: each pack's engine-API (ENGINE_API = True) nodes run in a worker
            self.env["COMFY_PACK_ISOLATION"] = "true"
        return cmd

    def start(self, timeout: float) -> None:
        import api_run

        api_run._write_input(self.base / "input" / "nodecage_pattern.png")
        _write_sizes(self.base / "input")
        log = open(self.base / "server.log", "wb")  # noqa: SIM115 - kept open for the server's lifetime
        t0 = time.monotonic()
        self.proc = subprocess.Popen(self._cmd(), cwd=self.base, env=self.env, stdout=log, stderr=subprocess.STDOUT)
        deadline = t0 + timeout
        while True:
            if self.proc.poll() is not None:
                raise RuntimeError("server exited: " + self.log_tail())
            if time.monotonic() > deadline:
                raise TimeoutError("server did not start")
            try:
                _get(self.url + "/system_stats", 3)
                break
            except OSError:
                time.sleep(0.3)
        self.startup_s = round(time.monotonic() - t0, 1)

    def log_tail(self, n: int = 3000) -> str:
        return (self.base / "server.log").read_text(errors="replace")[-n:]

    def alive(self) -> bool:
        try:
            _get(self.url + "/system_stats", 3)
            return True
        except OSError:
            return False

    def queue(self, workflow: dict[str, Any], timeout: float = 300) -> dict[str, Any]:
        """Queue and wait; returns the history entry (raises with ComfyUI's error on failure)."""
        body = json.dumps({"prompt": workflow, "client_id": "pyiso-compare"}).encode()
        req = urllib.request.Request(self.url + "/prompt", body, {"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                pid = json.loads(r.read())["prompt_id"]
        except urllib.error.HTTPError as e:
            raise RuntimeError(e.read().decode(errors="replace")[:1500]) from None
        deadline = time.monotonic() + timeout
        while True:
            if time.monotonic() > deadline:
                raise TimeoutError("workflow did not finish")
            hist = _get(f"{self.url}/history/{pid}")
            status = hist.get(pid, {}).get("status", {})
            if status.get("completed") is not None:
                if status["completed"]:
                    return hist[pid]
                raise RuntimeError(json.dumps(status)[-1500:])
            time.sleep(0.02)

    def stop(self) -> dict[str, Any]:
        """Stop the server; report and then kill worker processes that outlive it (orphans)."""
        if not self.proc:
            return {}
        workers = set(_descendants(self.proc.pid))
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(20)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        time.sleep(3)
        left = [p for p in workers if Path(f"/proc/{p}").exists() and _cmdline(p)]
        for p in left:
            try:
                os.kill(p, signal.SIGKILL)
            except ProcessLookupError:
                pass
        return {"workers": len(workers), "orphaned_after_sigterm": len(left)}


def _write_sizes(folder: Path) -> None:
    import cases
    import numpy as np
    from PIL import Image

    for name, s in SIZES.items():
        frame = (cases.pattern_image(1, s, s, 3)[0].numpy() * 255).round().astype(np.uint8)
        Image.fromarray(frame).save(folder / f"pattern_{name}.png")


def _exec_ms(entry: dict[str, Any]) -> float:
    ts = {m[0]: m[1].get("timestamp") for m in entry["status"].get("messages", [])}
    return float(ts["execution_success"] - ts["execution_start"])


def _outputs(srv: Server, entry: dict[str, Any]) -> dict[str, Any]:
    import api_run

    out: dict[str, Any] = {}
    for node, o in entry["outputs"].items():
        for img in o.get("images", []):
            if img.get("type") == "output":
                out[f"{node}:{img['filename']}"] = api_run._read_png(
                    srv.base / "output" / img.get("subfolder", "") / img["filename"]
                )
        for vid in o.get("gifs", []):
            if vid["filename"].endswith(".mp4"):
                out[f"{node}:{vid['filename']}"] = api_run._read_video(
                    srv.base / "output" / vid["subfolder"] / vid["filename"]
                )
    return out


def part_load(srv: Server, ref_nodes: dict[str, list[str]] | None) -> dict[str, Any]:
    info = _get(srv.url + "/object_info", 60)
    pids = [srv.proc.pid, *_descendants(srv.proc.pid)] if srv.proc else []
    res: dict[str, Any] = {
        "startup_s": srv.startup_s,
        "processes": len(pids),
        "workers": len(_workers(srv)),
        "rss_mb": _rss_mb(pids),
        "vram_mb": _vram_mb(pids),
        "load_errors": sorted(
            {
                ln.strip()[:200]
                for ln in srv.log_tail(400_000).splitlines()
                if "failed" in ln.lower() and ("extension" in ln.lower() or "skipping" in ln.lower())
            }
        ),
    }
    if ref_nodes is None:  # in-process: the reference node set per pack
        per_pack: dict[str, list[str]] = {p: [] for p in PACKS}
        for name, d in info.items():
            mod = d.get("python_module", "")
            for p in PACKS:
                if mod.endswith(p) or mod.endswith(p.lower().replace("-", "_")):
                    per_pack[p].append(name)
        res["nodes"] = {p: sorted(v) for p, v in per_pack.items()}
    else:
        res["nodes"] = {p: sorted(n for n in names if n in info) for p, names in ref_nodes.items()}
    res["node_counts"] = {p: len(v) for p, v in res["nodes"].items()}
    return res


def part_workflow(srv: Server, ref: dict[str, Any] | None) -> tuple[dict[str, Any], dict[str, Any]]:
    import api_run

    res: dict[str, Any] = {}
    outs: dict[str, Any] = {}
    for name, wf in (("faz2", api_run.WORKFLOW), ("canny_only", CANNY_ONLY)):
        try:
            entry = srv.queue(wf)
            outs[name] = _outputs(srv, entry)
            r: dict[str, Any] = {"ok": True, "exec_ms": _exec_ms(entry)}
            if ref is not None and name in ref:
                r["problems"] = api_run.compare(ref[name], outs[name])
            res[name] = r
        except Exception as e:  # noqa: BLE001 - recorded per workflow
            res[name] = {"ok": False, "error": f"{type(e).__name__}: {str(e)[:600]}"}
    return res, outs


def part_overhead(srv: Server, iters: int) -> dict[str, Any]:
    info = _get(srv.url + "/object_info", 60)
    res: dict[str, Any] = {}
    for size in SIZES:
        for node, wf in node_workflows(size).items():
            key = f"{node}@{size}"
            if node not in info:
                res[key] = {"error": "node not registered"}
                continue
            try:
                srv.queue(wf)  # warm-up
                times = [_exec_ms(srv.queue(wf)) for _ in range(iters)]
                res[key] = {"median_ms": statistics.median(times), "min_ms": min(times), "n": len(times)}
            except Exception as e:  # noqa: BLE001
                res[key] = {"error": f"{type(e).__name__}: {str(e)[:400]}"}
    return res


def _workers(srv: Server) -> list[int]:
    """Pack workers: Python processes below the server. Not the server's own helpers such as
    torch_shm_manager (killing that breaks the host's tensor sharing, which is not a node crash)."""
    if not srv.proc:
        return []
    return [p for p in _descendants(srv.proc.pid) if "python" in _cmdline(p) and "torch_shm" not in _cmdline(p)]


def part_crash(srv: Server) -> dict[str, Any]:
    if not srv.proc:
        return {"error": "no server"}
    workers = _workers(srv)
    for p in workers:
        try:
            os.kill(p, signal.SIGKILL)
        except ProcessLookupError:
            pass
    t0 = time.monotonic()
    res: dict[str, Any] = {"killed": len(workers)}
    first_error = None
    while time.monotonic() - t0 < 180:
        if srv.proc.poll() is not None:
            res["server_alive"] = False
            return res
        try:
            srv.queue(CANNY_ONLY, timeout=120)
            res["recovered_s"] = round(time.monotonic() - t0, 1)
            break
        except Exception as e:  # noqa: BLE001
            first_error = first_error or f"{type(e).__name__}: {str(e)[:300]}"
            time.sleep(1)
    res["server_alive"] = srv.alive()
    res["first_error"] = first_error
    res.setdefault("recovered_s", None)
    return res


def part_sandbox(srv: Server, secret_path: Path, secret: str, token: str) -> dict[str, Any]:
    wf = {
        "1": {
            "class_type": "NodecageProbe",
            "inputs": {
                "secret_path": str(secret_path),
                "secret": secret,
                "host_pid": srv.proc.pid if srv.proc else 0,
                "port": srv.port,
                "token": token,
            },
        }
    }
    try:
        entry = srv.queue(wf, timeout=120)
        return json.loads(entry["outputs"]["1"]["text"][0])
    except Exception as e:  # noqa: BLE001
        return {"error": f"{type(e).__name__}: {str(e)[:600]}"}


def _save_log(srv: Server, out: Path, label: str) -> None:
    """Keep the server log (children write to it too) next to the result: its last 300 kB."""
    log = srv.base / "server.log"
    if log.exists():
        out.parent.mkdir(parents=True, exist_ok=True)
        dest = out.with_name(f"{out.stem}-{label}-server.log")
        dest.write_text(log.read_text(errors="replace")[-300_000:])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--modes", default=",".join(MODES))
    ap.add_argument("--start-timeout", type=float, default=900)
    ap.add_argument("--out", default=None)
    ap.add_argument(
        "--no-warmup",
        action="store_true",
        help="skip the unmeasured first start of each isolated mode (it builds venvs, warms caches)",
    )
    args = ap.parse_args()
    cpu = args.device == "cpu"
    today = datetime.date.today().isoformat()
    out = Path(args.out or ROOT / "results" / f"{today}-pyiso-{args.device}.json")
    work = Path(os.environ.get("PYISO_WORK", "/tmp/nodecage-pyiso"))
    subprocess.run(["rm", "-rf", str(work), f"{work}-warmup"], check=True)
    work.mkdir(parents=True)
    secret, token = secrets.token_hex(8), secrets.token_hex(8)
    secret_path = Path.home() / ".nodecage_probe_secret"
    secret_path.write_text(secret)

    import torch

    report: dict[str, Any] = {
        "date": today,
        "device": args.device,
        "machine": platform.node(),
        "gpu": torch.cuda.get_device_name(0) if not cpu and torch.cuda.is_available() else None,
        "torch": torch.__version__,
        "comfyui_commit": subprocess.run(
            ["git", "-C", str(COMFY), "rev-parse", "--short", "HEAD"], capture_output=True, text=True
        ).stdout.strip(),
        "comfyui_v4_commit": subprocess.run(
            ["git", "-C", str(COMFY_V4), "rev-parse", "--short", "HEAD"], capture_output=True, text=True
        ).stdout.strip()
        or None,
        "nodecage_commit": subprocess.run(
            ["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], capture_output=True, text=True
        ).stdout.strip(),
        "iters": args.iters,
        "modes": {},
    }
    try:
        import pyisolate

        report["pyisolate"] = getattr(pyisolate, "__version__", "?")
    except ImportError:
        report["pyisolate"] = None

    def save() -> None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=1, default=str) + "\n")

    ref_nodes = None
    ref_outs: dict[str, Any] | None = None
    for mode in args.modes.split(","):
        m: dict[str, Any] = {}
        report["modes"][mode] = m
        if mode != "inprocess" and not args.no_warmup:
            # first start of an isolated mode is not measured: pyisolate builds one venv per pack
            # then, and a cold disk cache slows every worker's imports (Colab)
            warm = Server(mode, Path(f"{work}-warmup"), cpu, token)
            try:
                warm.start(args.start_timeout)
                m["warmup"] = {"startup_s": warm.startup_s, "load": part_load(warm, ref_nodes)["node_counts"]}
            except Exception as e:  # noqa: BLE001
                m["warmup"] = {"error": f"{type(e).__name__}: {str(e)[:500]}"}
            finally:
                warm.stop()
                _save_log(warm, out, f"{mode}-warmup")
        srv = Server(mode, work, cpu, token)
        print(f"== {mode}", flush=True)
        try:
            srv.start(args.start_timeout)
            m["load"] = part_load(srv, ref_nodes)
            if mode.endswith("inprocess") and ref_nodes is None:  # the first baseline is the reference
                ref_nodes = m["load"]["nodes"]
            save()
            m["workflow"], outs = part_workflow(srv, ref_outs)
            if mode.endswith("inprocess") and ref_outs is None:
                ref_outs = outs
            save()
            m["overhead"] = part_overhead(srv, args.iters)
            save()
            m["sandbox"] = part_sandbox(srv, secret_path, secret, token)
            save()
            if not mode.endswith("inprocess"):
                m["crash"] = part_crash(srv)
        except Exception as e:  # noqa: BLE001 - keep the other modes
            m["error"] = f"{type(e).__name__}: {str(e)[:1500]}"
        finally:
            m["log_tail"] = srv.log_tail(1500)
            m["shutdown"] = srv.stop()
            _save_log(srv, out, mode)
            save()
        print(json.dumps({k: v for k, v in m.items() if k != "log_tail"}, default=str)[:3000], flush=True)
    secret_path.unlink(missing_ok=True)
    save()
    print(f"saved {out}")


if __name__ == "__main__":
    main()
