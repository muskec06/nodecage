# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2026 muskec06
"""docs/compare/README.md's table is generated from a result file and must match it."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_compare_table_matches_its_result() -> None:
    r = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "compare_table.py"), "--check"], capture_output=True, text=True
    )
    assert r.returncode == 0, r.stdout + r.stderr


def test_missing_modes_are_not_measured() -> None:
    import importlib.util

    spec = importlib.util.spec_from_file_location("compare_table", ROOT / "scripts" / "compare_table.py")
    assert spec is not None and spec.loader is not None
    ct = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ct)
    data = {"modes": {"inprocess": {"load": {"node_counts": {"a": 2}, "startup_s": 1.0, "rss_mb": 1.0}}}}
    assert ct.column(data, "v4", "v4-inprocess") == {}
    data["modes"]["v4"] = {"load": {"node_counts": {"a": 2}, "startup_s": 2.0, "rss_mb": 2.0, "workers": 0},
                           "crash": {"killed": 0, "server_alive": True}}  # fmt: skip
    cell = ct.column(data, "v4", "v4-inprocess")
    assert cell["Unmodified nodes registered"] == "2 / 2 (all in ComfyUI's process)"
    assert cell["After killing the workers"].startswith("no worker")


def test_attack_matrix_cells(tmp_path: Path) -> None:
    import importlib.util
    import json

    spec = importlib.util.spec_from_file_location("compare_table", ROOT / "scripts" / "compare_table.py")
    assert spec is not None and spec.loader is not None
    ct = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ct)
    f = tmp_path / "atk.json"
    f.write_text(json.dumps({"modes": {
        "isolated": {"attack": {"Read x": {"result": "blocked"}}, "attacker_received": {},
                     "crash": {"comfyui_alive": True, "next_workflow_ok_after_s": 3.0}, "upscale_512px_ms": 1.0},
        "pyisolate": {"attack": {"Read x": {"result": "succeeded"}}, "attacker_received": {"api_key": True},
                      "crash": {"comfyui_alive": True, "next_workflow_error": "Broken pipe"}},
        "v4": {"error": "RuntimeError: no start"},
    }}))  # fmt: skip
    lines = ct.attack_table(f).splitlines()
    assert "| Read x | blocked | **succeeded** | not measured |" in lines
    assert "| Attacker's server got the API key | no | **yes** | not measured |" in lines
    assert "| Next workflow works after the crash | yes, 3.0 s | no (the pack stays broken) | not measured |" in lines


def test_compat_table_totals(tmp_path: Path) -> None:
    import importlib.util
    import json

    spec = importlib.util.spec_from_file_location("compare_table", ROOT / "scripts" / "compare_table.py")
    assert spec is not None and spec.loader is not None
    ct = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ct)
    f = tmp_path / "compat.json"
    f.write_text(json.dumps({"pack_list": "bench/compat_packs.txt", "packs": [
        {"rank": 1, "id": "a", "repo": "https://x/a", "inprocess": {"nodes": 3},
         "nodecage": {"isolated": 2, "model": 1, "duplicate": 0, "missing": 0}},
        {"rank": 2, "id": "b", "repo": "https://x/b", "inprocess": {"nodes": 1},
         "nodecage": {"isolated": 0, "model": 0, "duplicate": 0, "missing": 1, "cause": "missing module"}},
        {"rank": 3, "id": "c", "repo": "https://x/c", "inprocess": {"nodes": 0, "cause": "other"}},
    ]}))  # fmt: skip
    lines = ct.compat_table(f).splitlines()
    assert "| 2 | [b](https://x/b) | 1 | 0 | 0 | 0 | 1 | missing module |" in lines
    assert "| 3 | [c](https://x/c) | 0 | - | - | - | - | does not load in ComfyUI: other |" in lines
    assert lines[-1].startswith("| | **All packs that load** | **4** | **2 (50%)** | 1 (25%)")


def test_compat_others_side_by_side(tmp_path: Path) -> None:
    import importlib.util
    import json

    spec = importlib.util.spec_from_file_location("compare_table", ROOT / "scripts" / "compare_table.py")
    assert spec is not None and spec.loader is not None
    ct = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ct)
    ours, others = tmp_path / "ours.json", tmp_path / "others.json"
    ours.write_text(json.dumps({"packs": [{"id": "a", "inprocess": {"nodes": 4}, "nodecage": {"isolated": 3}}]}))
    others.write_text(json.dumps({"packs": [{"rank": 1, "id": "a",
        "pyisolate": {"inprocess_nodes": 4, "nodes": 0, "cause": "missing module"},
        "v4": {"inprocess_nodes": 5, "nodes": 5, "workers": 0}}]}))  # fmt: skip
    lines = ct.compat_others_table(others, ours).splitlines()
    assert "| 1 | a | 3 / 4 | 0 / 4 | missing module | 5 / 5 | no |" in lines
    assert lines[-1] == "| | **All** | **3 / 4 (75%)** | **0 / 4 (0%)** | | **5 / 5 (100%)** | 0 packs |"
