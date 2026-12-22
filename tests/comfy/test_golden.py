# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2026 muskec06
"""The four target node cases still produce the golden outputs in-process (CPU)."""

from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import cases  # noqa: E402

ATOL = 1e-4  # stats only; video decode may differ in the last bits between ffmpeg builds


def close(got: Any, want: Any, path: str = "") -> list[str]:
    if isinstance(want, dict) and "sha256" in want:  # a tensor
        if got.get("shape") != want["shape"] or got.get("dtype") != want["dtype"]:
            return [f"{path}: {got.get('shape')} {got.get('dtype')} != {want['shape']} {want['dtype']}"]
        stats = ("mean", "std", "min", "max")
        return [f"{path}.{k}: {got[k]} != {want[k]}" for k in stats if abs(got[k] - want[k]) > ATOL]
    if isinstance(want, dict):
        if set(got) != set(want):
            return [f"{path}: keys {sorted(got)} != {sorted(want)}"]
        return [e for k in want for e in close(got[k], want[k], f"{path}.{k}")]
    if isinstance(want, list):
        if len(got) != len(want):
            return [f"{path}: len {len(got)} != {len(want)}"]
        return [e for i, (g, w) in enumerate(zip(got, want, strict=True)) for e in close(g, w, f"{path}[{i}]")]
    if isinstance(want, float):
        return [] if abs(got - want) <= ATOL else [f"{path}: {got} != {want}"]
    return [] if got == want else [f"{path}: {got!r} != {want!r}"]


@pytest.fixture(scope="module")
def run():  # type: ignore[no-untyped-def]
    import harness

    harness.boot(os.environ["COMFYUI_DIR"], tempfile.mkdtemp(prefix="nc-comfy-"))
    return harness.run


@pytest.mark.parametrize("name", sorted(cases.CASES))
def test_in_process_matches_golden(run, name: str) -> None:  # type: ignore[no-untyped-def]
    want = json.loads((HERE / "golden" / f"{name}.json").read_text())
    got = json.loads(json.dumps(cases.summarize(cases.CASES[name](run, ""))))
    assert close(got, want) == []
