# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2026 muskec06
"""The README's measurement table is generated from results/ and must match it."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_readme_table_matches_results() -> None:
    r = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "results_table.py"), "--check"], capture_output=True, text=True
    )
    assert r.returncode == 0, r.stdout + r.stderr


def test_every_row_reads_an_existing_file() -> None:
    import importlib.util

    spec = importlib.util.spec_from_file_location("results_table", ROOT / "scripts" / "results_table.py")
    assert spec is not None and spec.loader is not None
    results_table = importlib.util.module_from_spec(spec)
    sys.modules["results_table"] = results_table  # dataclasses look the module up while it loads
    spec.loader.exec_module(results_table)
    for row in results_table.ROWS:
        if row.file is not None:
            assert (ROOT / "results" / row.file).is_file(), row.file
    assert "not measured" in results_table.table()  # unmeasured rows stay visible
