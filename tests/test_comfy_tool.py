# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2026 muskec06
"""`python -m nodecage_comfy isolate|restore|status` on a fake ComfyUI folder (no ComfyUI needed)."""

import json
import os
import subprocess
import sys
import time
import tomllib
from pathlib import Path

import pytest

ADAPTER = Path(__file__).resolve().parent.parent / "adapters" / "comfyui"
sys.path.insert(0, str(ADAPTER))

from nodecage_comfy import tool  # noqa: E402


@pytest.fixture
def comfy(tmp_path: Path) -> Path:
    c = tmp_path / "ComfyUI"
    (c / "custom_nodes" / "PackA").mkdir(parents=True)
    (c / "custom_nodes" / "PackA" / "__init__.py").write_text("NODE_CLASS_MAPPINGS = {}\n")
    (c / "custom_nodes" / "PackB").mkdir()
    (c / "main.py").write_text("")
    return c


def test_isolate_status_restore(comfy: Path) -> None:
    msg = tool.isolate(comfy, "PackA")
    assert "restart ComfyUI" in msg
    assert not (comfy / "custom_nodes" / "PackA").exists()
    assert (comfy / "custom_nodes_isolated" / "PackA" / "__init__.py").exists()
    assert (comfy / "custom_nodes" / "nodecage" / "__init__.py").read_text().count("nodecage_comfy.entry")
    cfg = tomllib.loads((comfy / "nodecage.toml").read_text())
    assert cfg["packs"] == [{"path": "custom_nodes_isolated/PackA", "network": "none"}]
    assert "already isolated" in tool.isolate(comfy, "PackA")
    tool.isolate(comfy, "custom_nodes/PackB/", network="open")  # a path works too
    s = tool.status(comfy)
    assert [p["path"] for p in s["packs"]] == ["custom_nodes_isolated/PackA", "custom_nodes_isolated/PackB"]
    assert s["packs"][1]["network"] == "open" and s["packs"][0]["worker"] == "not started yet" and s["shim"]

    tool.restore(comfy, "PackA")
    assert (comfy / "custom_nodes" / "PackA" / "__init__.py").exists()
    cfg = tomllib.loads((comfy / "nodecage.toml").read_text())
    assert [p["path"] for p in cfg["packs"]] == ["custom_nodes_isolated/PackB"]


def test_config_keys_are_kept_and_errors_are_clear(comfy: Path) -> None:
    (comfy / "nodecage.toml").write_text('sandbox = "require"\nrun_dir = "/tmp/x y"\n')
    tool.isolate(comfy, "PackA")
    cfg = tomllib.loads((comfy / "nodecage.toml").read_text())
    assert cfg["sandbox"] == "require" and cfg["run_dir"] == "/tmp/x y" and len(cfg["packs"]) == 1
    with pytest.raises(tool.ToolError, match="no pack"):
        tool.isolate(comfy, "Missing")
    with pytest.raises(tool.ToolError, match="network"):
        tool.isolate(comfy, "PackB", network="lan")
    with pytest.raises(tool.ToolError, match="own proxy"):
        tool.isolate(comfy, "nodecage")
    with pytest.raises(tool.ToolError, match="not in custom_nodes_isolated"):
        tool.restore(comfy, "PackB")
    (comfy / "custom_nodes" / "PackA").mkdir()  # a second copy appeared
    with pytest.raises(tool.ToolError, match="already exists"):
        tool.restore(comfy, "PackA")


def test_status_reads_the_last_start(comfy: Path) -> None:
    tool.isolate(comfy, "PackA")
    rd = comfy / ".nodecage" / "run"
    rd.mkdir(parents=True)
    pack = comfy / "custom_nodes_isolated" / "PackA"
    summary = {"names": {str(pack.resolve()): "PackA"}, "packs": {"PackA": {"nodes": 3, "skipped": ["Loader"]}}}
    (rd / tool.SUMMARY).write_text(json.dumps(summary))
    sandbox = {"fs": "landlock-abi7", "net": "seccomp", "signals": "seccomp"}
    st = {"pid": os.getpid(), "time": time.time(), "sandbox": sandbox}
    (rd / "p" / "PackA").mkdir(parents=True)
    (rd / "p" / "PackA" / "status.json").write_text(json.dumps(st))
    row = tool.status(comfy)["packs"][0]
    assert row["nodes"] == 3 and row["skipped"] == ["Loader"]
    assert row["worker"] == "running" and row["sandbox_applied"]["fs"] == "landlock-abi7"


def test_cli(comfy: Path) -> None:
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(ADAPTER), str(ADAPTER.parents[1] / "src")])}

    def run(*args: str) -> subprocess.CompletedProcess[str]:
        cmd = [sys.executable, "-m", "nodecage_comfy", "--comfy", str(comfy), *args]
        return subprocess.run(cmd, capture_output=True, text=True, env=env)

    assert run("isolate", "PackA").returncode == 0
    out = run("status")
    assert out.returncode == 0 and "custom_nodes_isolated/PackA" in out.stdout
    assert json.loads(run("status", "--json").stdout)["packs"][0]["exists"]
    bad = run("restore", "Nope")
    assert bad.returncode == 1 and "error:" in bad.stderr
    assert run("restore", "PackA").returncode == 0
