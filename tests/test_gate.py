# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2026 muskec06
"""The phase 0 gate passes on CPU (chain, kill + restart, no slot leak)."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="needs AF_UNIX sockets (Linux target)")


def test_gate_cpu(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    out = tmp_path / "gate.json"
    cmd = [
        sys.executable,
        str(ROOT / "scripts" / "gate_faz0.py"),
        "--frames-before",
        "30",
        "--frames-after",
        "30",
        "--shape",
        "3,64,64",
        "--out",
        str(out),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300, check=False)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    report = json.loads(out.read_text())
    assert report["passed"] and all(report["chain"]["checks"].values())


@pytest.mark.skipif(sys.platform != "linux", reason="phase 1 gate includes the Linux sandbox")
def test_gate_faz1_cpu(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    from nodecage.sandbox import landlock_abi

    parts = "chain,vram,sandbox" if landlock_abi() else "chain,vram"
    out = tmp_path / "gate1.json"
    cmd = [sys.executable, str(ROOT / "scripts" / "gate_faz1.py"), "--iters", "20", "--frames", "10"]
    cmd += ["--parts", parts, "--out", str(out)]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=600, check=False)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert json.loads(out.read_text())["passed"]
