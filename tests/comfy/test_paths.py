# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2026 muskec06
"""--base-directory / --extra-model-paths-config reach isolated workers (model folders only)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent


@pytest.fixture(scope="module")
def report() -> dict:
    proc = subprocess.run(
        [sys.executable, str(HERE / "paths_run.py")], capture_output=True, text=True, timeout=600, env=os.environ
    )
    lines = [ln for ln in proc.stdout.splitlines() if ln.startswith("NODECAGE_REPORT ")]
    assert proc.returncode == 0 and lines, (proc.stdout + proc.stderr)[-4000:]
    return json.loads(lines[-1].removeprefix("NODECAGE_REPORT "))


def test_worker_resolves_like_comfyui(report: dict) -> None:
    host, worker = report["host"], report["worker"]
    assert worker["pid"] != host["pid"]
    assert host["models_dir"] == os.path.join(report["base"], "models")
    for key in ("models_dir", "base_path", "loras", "lora_files"):
        assert worker[key] == host[key], key
    assert worker["models_dir_at_import"] == host["models_dir"]  # applied before the pack is imported
    assert worker["lora_files"] == ["base.safetensors", "extra.safetensors"]


def test_worker_reads_model_folders(report: dict) -> None:
    assert report["worker"]["lora_contents"] == {
        "base.safetensors": "lora:base.safetensors",
        "extra.safetensors": "lora:extra.safetensors",
    }


def test_base_directory_user_folder_stays_private(report: dict) -> None:
    if report["sandbox_fs"] == ["off"]:
        pytest.skip("no file sandbox on this machine")
    assert report["worker"]["user_file"].startswith("denied:")
