# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2026 muskec06
"""The target nodes through the nodecage adapter (isolated workers) give the golden outputs."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from test_golden import close  # noqa: E402


@pytest.fixture(scope="module")
def report() -> dict:
    proc = subprocess.run(
        [sys.executable, str(HERE / "proxy_run.py")], capture_output=True, text=True, timeout=900, env=os.environ
    )
    lines = [ln for ln in proc.stdout.splitlines() if ln.startswith("NODECAGE_REPORT ")]
    assert proc.returncode == 0 and lines, (proc.stdout + proc.stderr)[-4000:]
    return json.loads(lines[-1].removeprefix("NODECAGE_REPORT "))


@pytest.mark.parametrize(
    "name", ["kjnodes_grow_mask", "kjnodes_image_concat", "controlnet_aux_canny", "vhs_video_roundtrip"]
)
def test_isolated_matches_golden(report: dict, name: str) -> None:
    want = json.loads((HERE / "golden" / f"{name}.json").read_text())
    assert close(report["cases"][name], want) == []


@pytest.mark.parametrize(
    "check",
    [
        "targets_proxied",
        "model_node_skipped",
        "echo_ok",
        "is_changed_forwarded",
        "validate_forwarded",
        "crash_reported",
        "works_after_restart",
        "comfyui_alive",
    ],
)
def test_adapter_behaviour(report: dict, check: str) -> None:
    assert report["checks"][check], report["checks"]


def test_sandbox_method(report: dict) -> None:
    """Every worker ran under the file restriction asked for (NODECAGE_SANDBOX_FS), when one is required."""
    want = os.environ.get("NODECAGE_SANDBOX_FS", "auto")
    prefix = {"landlock": ("landlock",), "namespace": ("namespace",)}.get(want, ("landlock", "namespace"))
    if os.environ.get("NODECAGE_SANDBOX") == "require":
        assert report["sandbox_fs"] and all(fs.startswith(prefix) for fs in report["sandbox_fs"]), report["sandbox_fs"]
