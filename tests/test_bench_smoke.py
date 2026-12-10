# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2026 muskec06
"""Smoke test: the bus benchmark runs all modes on CPU without errors."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="needs AF_UNIX sockets (Linux target)")


ROOT = Path(__file__).resolve().parent.parent
BENCH = ROOT / "bench" / "gpu_bus_bench.py"
MODES = ("inproc", "gpu_ipc", "bus", "shm_copy", "socket_copy")


def test_package_imports() -> None:
    import nodecage

    assert nodecage.__version__


def test_bench_cpu_all_modes(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    out = tmp_path / "bench.json"
    cmd = [
        sys.executable,
        str(BENCH),
        "--device",
        "cpu",
        "--iters",
        "5",
        "--warmup",
        "1",
        "--shape",
        "256,256,4",
        "--modes",
        ",".join(MODES),
        "--out",
        str(out),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300, check=False)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    results = json.loads(out.read_text())["results"]
    for mode in MODES:
        assert mode in results, mode
        r = results[mode]
        assert "failed" not in r, f"{mode}: {r.get('failed')}"
        assert r["errors"] == 0, mode
        assert r["iters"] == 5, mode


@pytest.mark.skipif(sys.platform == "win32", reason="needs AF_UNIX sockets (Linux target)")
def test_shape_bench_runs(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    out = tmp_path / "shape.json"
    cmd = [sys.executable, str(ROOT / "bench" / "shape_bench.py"), "--iters", "20", "--out", str(out)]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300, check=False)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    res = json.loads(out.read_text())["results"]
    assert len(res["grow"]["grow_ms"]) == 2 and res["grow"]["pool_switches"] == 2
