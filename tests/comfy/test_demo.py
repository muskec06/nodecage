# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2026 muskec06
"""The demo (examples/demo/run_demo.py) shows what it claims: every attack succeeds in a normal
ComfyUI and is blocked under nodecage, nothing reaches the attacker, a crash leaves ComfyUI up."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_demo_blocks_every_attack_and_survives_a_crash(tmp_path: Path) -> None:
    out = tmp_path / "demo.json"
    env = {**os.environ, "NODECAGE_DEMO_WORK": str(tmp_path / "work")}
    r = subprocess.run(
        [sys.executable, str(ROOT / "examples/demo/run_demo.py"), "--iters", "1", "--out", str(out)],
        capture_output=True,
        text=True,
        env=env,
        timeout=900,
    )
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    modes = json.loads(out.read_text())["modes"]
    plain, caged = modes["inprocess"], modes["isolated"]
    assert len(plain["attack"]) == 10
    assert all(v["result"] == "succeeded" for v in plain["attack"].values()), plain["attack"]
    assert all(v["result"] == "blocked" for v in caged["attack"].values()), caged["attack"]
    assert plain["attacker_received"]["api_key"] and plain["attacker_received"]["ssh_key"]
    assert caged["attacker_received"]["uploads"] == 0
    assert plain["crash"]["comfyui_alive"] is False
    assert caged["crash"]["comfyui_alive"] is True
    assert caged["crash"]["next_workflow_ok_after_s"] is not None
    assert "Read ~/.ssh/id_ed25519" in r.stdout  # the side-by-side table is printed
