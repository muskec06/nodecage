#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2026 muskec06
"""Build the README's measurement table from results/ (no number is typed by hand).

    python3 scripts/results_table.py           # print the table
    python3 scripts/results_table.py --write   # replace it in README.md
    python3 scripts/results_table.py --check   # exit 1 if README.md is out of date

Each row names its result file and the JSON paths it reads. A row without a file is
"not measured". Standard library only.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
README = ROOT / "README.md"
BEGIN, END = "<!-- results:begin -->", "<!-- results:end -->"


def get(data: Any, path: str) -> Any:
    """``a.b.c`` lookup; a key may itself contain dots or spaces, so the longest matching key wins."""
    cur = data
    rest = path
    while rest:
        if not isinstance(cur, dict):
            raise KeyError(path)
        for key in sorted(cur, key=len, reverse=True):
            if rest == key or rest.startswith(key + "."):
                cur, rest = cur[key], rest[len(key) + 1 :]
                break
        else:
            raise KeyError(path)
    return cur


def ms(v: float) -> str:
    return f"{v:.2f} ms" if v < 10 else f"{v:.1f} ms"


def signed_ms(v: float) -> str:
    return ("+" if v >= 0 else "−") + ms(abs(v))


def s(v: float) -> str:
    return f"{v:.1f} s"


@dataclass(frozen=True)
class Row:
    what: str
    file: str | None  # results/<file>; None = not measured yet
    show: Callable[[Callable[[str], Any]], str] = lambda g: ""
    how: str = ""  # one line: what is compared
    machine: str = ""  # only for result files that do not record the GPU themselves


ROWS: list[Row] = [
    Row(
        "Hand a 33 MB 4K frame to the next plugin",
        "2026-12-06-faz0-kapi.json",
        lambda g: " · ".join(
            f"{name} {ms(g(f'results.{key}.median_ms'))}"
            for name, key in [
                ("in-process", "inproc"),
                ("shared GPU pool", "gpu_ipc"),
                ("nodecage bus", "bus"),
                ("host-memory copy", "shm_copy"),
                ("localhost socket", "socket_copy"),
            ]
        ),
        "median per frame",
    ),
    Row(
        "Segmentation chain, DeepLabV3-ResNet50, 3 plugins",
        "2026-12-07-faz1-kapi-gate1.json",
        lambda g: (
            f"{ms(g('chain.models.deeplab-r50.inproc_ms'))} → {ms(g('chain.models.deeplab-r50.bus_ms'))}"
            f" (+{g('chain.models.deeplab-r50.overhead_pct')} %)"
        ),
        "in-process → isolated, per frame",
    ),
    Row(
        "Same chain, DeepLabV3-MobileNetV3 (small model)",
        "2026-12-07-faz1-kapi-gate1.json",
        lambda g: (
            f"{ms(g('chain.models.deeplab-mbv3.inproc_ms'))} → {ms(g('chain.models.deeplab-mbv3.bus_ms'))}"
            f" (+{g('chain.models.deeplab-mbv3.overhead_pct')} %)"
        ),
        "in-process → isolated, per frame",
    ),
    Row(
        "Two models that need more VRAM than the budget",
        "2026-12-07-faz1-kapi-gate1.json",
        lambda g: (
            f"need {g('vram.need_both_mb')} MB, budget {g('vram.budget_mb')} MB, peak {g('vram.peak_reserved_mb')} MB;"
            f" never over budget: {'yes' if g('vram.checks.never_over_budget') else 'NO'}"
        ),
        "VRAM broker takes turns",
    ),
    Row(
        "Service call, empty / 600 KB CUDA tensor",
        "2026-12-08-rpc-t4-rpc.json",
        lambda g: f"{ms(g('results.empty.nodecage.total_ms'))} / {ms(g('results.touch-none.nodecage.total_ms'))}",
        "round trip",
    ),
    Row(
        "Service call that runs a GPU kernel",
        "2026-12-08-rpc-t4-rpc.json",
        lambda g: signed_ms(g("results.gpu-argmax.extra_vs_inprocess_ms")) + " vs in-process",
        "extra time per call",
    ),
    Row(
        "… with NVIDIA MPS",
        "2026-12-08-rpc-t4-rpc-mps.json",
        lambda g: signed_ms(g("results.gpu-argmax.extra_vs_inprocess_ms")) + " vs in-process",
        "extra time per call",
    ),
    Row(
        "RAG pipeline: embed → rerank → 0.5B LLM, each a sandboxed plugin",
        "2026-12-08-llm-t4-llm.json",
        lambda g: (
            f"{ms(g('results.inprocess.pipeline.total.median_ms'))} → "
            f"{ms(g('results.nodecage.pipeline.total.median_ms'))}"
            f"; same answers: {'yes' if g('same_answers_all_modes') else 'NO'}"
        ),
        "in-process → isolated, per question",
    ),
    Row(
        "ComfyUI, 3 unmodified node packs isolated",
        "2026-12-07-faz2-kapi5-gate2.json",
        lambda g: (
            f"outputs match in-process: {'yes' if g('checks.api.same_outputs') else 'NO'};"
            f" survives a crashing node: {'yes' if g('checks.crash.comfyui_alive') else 'NO'};"
            f" every worker sandboxed: {'yes' if g('checks.sandbox.every_worker_restricted') else 'NO'}"
        ),
        "end-to-end gate",
    ),
    Row(
        "Security demo: a malicious-looking node (examples/demo)",
        "2026-12-09-sec06h-demo.json",
        lambda g: (
            f"attacks blocked {sum(v['result'] == 'blocked' for v in g('modes.isolated.attack').values())}"
            f"/{len(g('modes.isolated.attack'))} (as usual: "
            f"{sum(v['result'] == 'blocked' for v in g('modes.inprocess.attack').values())}"
            f"/{len(g('modes.inprocess.attack'))}); after a crash ComfyUI "
            f"{'stays up' if g('modes.isolated.crash.comfyui_alive') else 'DIES'} "
            f"(as usual: {'stays up' if g('modes.inprocess.crash.comfyui_alive') else 'dies'})"
        ),
        "ComfyUI as usual vs with nodecage",
    ),
    *[
        Row(
            "ComfyUI node overhead, 512 px (GrowMask / ImageConcat / Canny)",
            f,
            lambda g: " / ".join(
                signed_ms(g(f"nodes.{n} 512px.overhead_ms"))
                for n in ("GrowMaskWithBlur", "ImageConcanate", "CannyEdgePreprocessor")
            ),
            "isolated − in-process",
        )
        for f in ("2026-12-08-readme-t4-overhead.json", "2026-12-08-faz3-ekyuk-memcpy-cpu.json")
    ],
    *[
        Row(
            "ComfyUI start-up / first workflow: in-process · isolated · isolated with cache",
            f,
            lambda g: " · ".join(
                f"{s(g(f'median.{m}.startup_s'))} / {s(g(f'median.{m}.first_run_s'))}"
                for m in ("inprocess", "isolated", "isolated-cached")
            ),
            "with cache the UI is up at once; the first workflow waits for the workers",
            machine=m,
        )
        for f, m in (("2026-12-08-readme-t4-startup.json", "Tesla T4"), ("2026-12-08-comfy-startup-cpu.json", ""))
    ],
    Row("Recovery after a plugin crash, GPU", None, how="crash → next good result"),
]


def machine(data: dict[str, Any], file: str) -> str:
    gpu = None
    for path in ("env.gpu", "gpu"):
        try:
            gpu = get(data, path)
            break
        except KeyError:
            pass
    if gpu:
        return f"{gpu}"
    for path in ("machine.cpu_count",):
        try:
            return f"CPU ({get(data, path)} cores)"
        except KeyError:
            pass
    return "CPU"


def table() -> str:
    lines = [
        "| Measurement | Result | Compared | Machine | Data |",
        "| --- | --- | --- | --- | --- |",
    ]
    for row in ROWS:
        if row.file is None:
            lines.append(f"| {row.what} | not measured | {row.how} | — | — |")
            continue
        data = json.loads((RESULTS / row.file).read_text(encoding="utf-8"))
        date = row.file[:10]
        result = row.show(lambda p, d=data: get(d, p))
        lines.append(
            f"| {row.what} | {result} | {row.how} | {row.machine or machine(data, row.file)}, {date} "
            f"| [json](results/{row.file}) |"
        )
    return "\n".join(lines)


def render(readme: str) -> str:
    pat = re.compile(re.escape(BEGIN) + r".*?" + re.escape(END), re.S)
    if not pat.search(readme):
        raise SystemExit(f"README.md has no {BEGIN} … {END} block")
    return pat.sub(lambda _: f"{BEGIN}\n{table()}\n{END}", readme)


def main() -> int:
    ap = argparse.ArgumentParser(description="Build the README measurement table from results/")
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    if not (a.write or a.check):
        print(table())
        return 0
    old = README.read_text(encoding="utf-8")
    new = render(old)
    if a.check:
        if new != old:
            print("README.md measurement table is out of date: python3 scripts/results_table.py --write")
            return 1
        return 0
    README.write_text(new, encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
