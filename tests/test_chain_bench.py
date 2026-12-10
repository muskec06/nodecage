# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2026 muskec06
"""Smoke test: the model chain bench runs all three modes on CPU with correct results."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="needs AF_UNIX sockets (Linux target)")


def test_chain_bench_cpu(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    out = tmp_path / "chain.json"
    cmd = [
        sys.executable,
        str(ROOT / "bench" / "chain_bench.py"),
        "--device",
        "cpu",
        "--model",
        "tiny",
        "--size",
        "64",
        "--iters",
        "10",
        "--warmup",
        "2",
        "--out",
        str(out),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300, check=False)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    results = json.loads(out.read_text())["results"]
    for mode in ("inproc", "bus", "socket"):
        assert "failed" not in results[mode], results[mode].get("failed")
        assert results[mode]["errors"] == 0
        assert results[mode]["throughput_fps"] > 0
    assert "overhead_pct" in results["bus"]
