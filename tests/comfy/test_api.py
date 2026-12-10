# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2026 muskec06
"""A workflow queued through ComfyUI's HTTP API gives the same outputs isolated as in-process.

Tolerance (api_run.compare): PNG outputs are 8-bit, compared exactly up to one
level (1/255); the H.264 video is decoded and compared by mean absolute
difference (<= 1e-3), since the encoder may differ in the last bits between runs.
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import api_run  # noqa: E402


@pytest.fixture(scope="module")
def runs() -> dict[str, dict]:
    work = Path(tempfile.mkdtemp(prefix="nc-api-", dir="/tmp"))
    # "isolated-cached" starts again with the description cache of the "isolated" run
    return {mode: api_run.run_workflow(mode, work) for mode in ("inprocess", "isolated", "isolated-cached")}


def test_same_outputs(runs: dict[str, dict]) -> None:
    a, b = runs["inprocess"]["outputs"], runs["isolated"]["outputs"]
    assert len(a) == 3, sorted(a)
    assert api_run.compare(a, b) == []


def test_packs_ran_isolated(runs: dict[str, dict]) -> None:
    workers = runs["isolated"]["workers"]
    assert set(workers) == set(api_run.PACKS), workers
    assert all(fs.startswith(("landlock", "namespace")) for fs in workers.values()), workers
    assert "isolated (" in runs["isolated"]["log"]


def test_second_start_uses_the_description_cache(runs: dict[str, dict]) -> None:
    """Nodes come from the cache, ComfyUI does not wait for the workers, outputs stay the same."""
    cold, warm = runs["isolated"], runs["isolated-cached"]
    assert "from cache" in warm["log"] and "from cache" not in cold["log"]
    assert api_run.compare(runs["inprocess"]["outputs"], warm["outputs"]) == []
    assert warm["startup_s"] < cold["startup_s"], (warm["startup_s"], cold["startup_s"])
