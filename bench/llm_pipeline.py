# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2026 muskec06
# pyright: reportMissingImports=false
"""LLM document pipeline on one device: in-process vs nodecage plugins vs HTTP microservices.

Part A, pipeline: per question embed -> cosine similarity -> rerank (top 20) -> LLM answer (greedy).
Part B, per-token guard: the host decodes with its own LLM and hands the full logits to a guard
service every step (banned-token mask + argmax); overhead per token versus an in-process guard.

Each mode runs in a fresh subprocess so RAM/VRAM/startup are not mixed between modes.
Models are public Hugging Face models; they are downloaded once by the driver, and the services
get local paths (nodecage plugins run sandboxed: read-only model dirs, no network).

    python bench/llm_pipeline.py --device cuda --out results/<date>-llm-t4.json
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any

BENCH = Path(__file__).resolve().parent
ROOT = BENCH.parent
MODES = ["inprocess", "nodecage", "http"]
EMBED = "BAAI/bge-small-en-v1.5"
RERANK = "BAAI/bge-reranker-base"
LLM = {"cuda": "Qwen/Qwen2.5-1.5B-Instruct", "cpu": "Qwen/Qwen2.5-0.5B-Instruct"}
TOP_K = 20

# ----------------------------------------------------------------------------- fixed data

_TEAMS = [
    "Atlas", "Borealis", "Cobalt", "Dune", "Ember", "Fjord", "Granite", "Harbor", "Iris", "Juniper",
    "Kestrel", "Lumen", "Mistral", "Nimbus", "Onyx", "Prairie", "Quartz", "Raven", "Sierra", "Tundra",
]  # fmt: skip
_CITIES = ["Lisbon", "Oslo", "Izmir", "Quito", "Perth", "Tallinn", "Osaka", "Lyon", "Bergen", "Porto"]
_ITEMS = ["badge printer", "test rig", "3D scanner", "sound booth", "GPU server", "laser cutter", "kiln", "drone"]


def make_data() -> tuple[list[str], list[tuple[str, int]]]:
    """50 chunks (20 answerable facts + 30 distractors) and 20 (question, answer-chunk index) pairs."""
    chunks: list[str] = []
    questions: list[tuple[str, int]] = []
    for i, team in enumerate(_TEAMS):
        city, item = _CITIES[(i * 3) % len(_CITIES)], _ITEMS[(i * 5) % len(_ITEMS)]
        chunks.append(
            f"Team {team} moved its office to {city} in spring; the team also owns the shared {item}, "
            f"which can be booked through room {100 + 7 * i}."
        )
        questions.append((f"Which room is used to book the {item} owned by team {team}?", len(chunks) - 1))
    for j in range(30):
        team, city = _TEAMS[(j * 7) % 20], _CITIES[(j * 3 + 1) % len(_CITIES)]
        chunks.append(
            f"Visitors to the {city} site must sign in at the front desk; team {team} hosts a demo day "
            f"every {['Monday', 'Wednesday', 'Friday'][j % 3]} and serves coffee from {8 + j % 4} am."
        )
    return chunks, questions


# ----------------------------------------------------------------------------- transports


class InProcess:
    def __init__(self, specs: dict[str, tuple[str, dict[str, Any]]]) -> None:
        import llm_services

        self.h = {name: getattr(llm_services, entry)(args) for name, (entry, args) in specs.items()}

    def call(self, name: str, value: Any) -> Any:
        return self.h[name](value)

    def pids(self) -> list[int]:
        return []

    def close(self) -> None:
        pass


class Nodecage:
    def __init__(self, specs: dict[str, tuple[str, dict[str, Any]]], fs_read: list[str]) -> None:
        from nodecage import rpc
        from nodecage.host import Host

        self.host = Host(Path(tempfile.mkdtemp(prefix="llmbench-")), pythonpath=[str(BENCH)])
        perms = {"fs_read": fs_read, "fs_write": [], "network": "none"}
        for name, (entry, args) in specs.items():
            self.host.spawn(name, f"llm_services:{entry}", args=args, service=True, permissions=perms)
        self.clients = {}
        for name in specs:
            self.host.wait_ready(name, timeout=600)
            self.clients[name] = rpc.Client.connect(self.host.service_address(name))

    def call(self, name: str, value: Any) -> Any:
        return self.clients[name].call(value, copy=True, timeout=600).value

    def pids(self) -> list[int]:
        return [p.proc.pid for p in self.host.plugins.values() if p.proc is not None]

    def close(self) -> None:
        for c in self.clients.values():
            c.close()
        self.host.close()


class Http:
    def __init__(self, specs: dict[str, tuple[str, dict[str, Any]]], device: str) -> None:
        import socket

        self.device = device
        self.procs: dict[str, subprocess.Popen[bytes]] = {}
        self.ports: dict[str, int] = {}
        for name, (entry, args) in specs.items():
            with socket.socket() as s:
                s.bind(("127.0.0.1", 0))
                port = s.getsockname()[1]
            cmd = [sys.executable, str(BENCH / "llm_services.py"), "http", entry, json.dumps(args), str(port)]
            self.procs[name] = subprocess.Popen(cmd)
            self.ports[name] = port
        for name, port in self.ports.items():
            deadline = time.monotonic() + 600
            while True:
                if self.procs[name].poll() is not None:
                    raise RuntimeError(f"http service {name} exited")
                try:
                    urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=1).close()
                    break
                except OSError:
                    if time.monotonic() > deadline:
                        raise
                    time.sleep(0.1)

    def call(self, name: str, value: Any) -> Any:
        import llm_services

        req = urllib.request.Request(f"http://127.0.0.1:{self.ports[name]}/", data=llm_services.dumps(value))
        with urllib.request.urlopen(req, timeout=600) as r:
            return llm_services.loads(r.read(), self.device)

    def pids(self) -> list[int]:
        return [p.pid for p in self.procs.values()]

    def close(self) -> None:
        for p in self.procs.values():
            p.terminate()
        for p in self.procs.values():
            try:
                p.wait(10)
            except subprocess.TimeoutExpired:
                p.kill()


# ----------------------------------------------------------------------------- one mode


def _rss_mb(pids: list[int]) -> float:
    """RSS of the given processes and all their descendants."""
    children: dict[int, list[int]] = {}
    for d in Path("/proc").iterdir():
        if d.name.isdigit():
            try:
                ppid = int((d / "stat").read_text().rsplit(")", 1)[1].split()[1])
            except (OSError, IndexError, ValueError):
                continue
            children.setdefault(ppid, []).append(int(d.name))
    seen, todo, kb = set(), list(pids), 0
    while todo:
        pid = todo.pop()
        if pid in seen:
            continue
        seen.add(pid)
        todo += children.get(pid, [])
        try:
            for line in Path(f"/proc/{pid}/status").read_text().splitlines():
                if line.startswith("VmRSS:"):
                    kb += int(line.split()[1])
        except OSError:
            pass
    return round(kb / 1024, 1)


def _model_dirs(paths: Any) -> list[str]:
    """Read-only paths a sandboxed model service needs: the snapshot dirs and where their symlinks point."""
    out: set[str] = set()
    for p in paths:
        out.add(str(Path(p).resolve()))
        for f in Path(p).rglob("*"):
            out.add(str(f.resolve().parent))
    return sorted(out)


def _pct(xs: list[float], q: float) -> float:
    s = sorted(xs)
    return round(s[min(len(s) - 1, int(q * len(s)))], 2)


def run_mode(mode: str, cfg: dict[str, Any]) -> dict[str, Any]:
    import torch

    sys.path.insert(0, str(BENCH))
    import llm_services

    dev = cfg["device"]
    cuda = dev == "cuda"
    if cuda:
        torch.cuda.init()
        free0 = torch.cuda.mem_get_info()[0]
    paths = cfg["paths"]
    banned = cfg["banned"]
    specs = {
        "embed": ("make_embed", {"model": paths["embed"], "device": dev}),
        "rerank": ("make_rerank", {"model": paths["rerank"], "device": dev}),
        "llm": ("make_llm", {"model": paths["llm"], "device": dev}),
        "guard": ("make_guard", {"banned": banned}),
    }
    t0 = time.perf_counter()
    if mode == "inprocess":
        tr: Any = InProcess(specs)
    elif mode == "nodecage":
        tr = Nodecage(specs, fs_read=_model_dirs(paths.values()))
    else:
        tr = Http(specs, dev)
    startup = time.perf_counter() - t0
    res: dict[str, Any] = {"mode": mode, "startup_s": round(startup, 2)}
    try:
        chunks, questions = make_data()
        idx = tr.call("embed", {"texts": chunks})["emb"].to(dev)  # index once
        steps: dict[str, list[float]] = {"embed": [], "search": [], "rerank": [], "llm": [], "total": []}
        answers, hits, new_tokens = [], 0, 0
        for q, gold in questions[: cfg["questions"]]:
            ta = time.perf_counter()
            qe = tr.call("embed", {"texts": [q]})["emb"].to(dev)
            tb = time.perf_counter()
            top = torch.topk((qe @ idx.T)[0], TOP_K).indices.tolist()
            tc = time.perf_counter()
            scores = tr.call("rerank", {"query": q, "docs": [chunks[i] for i in top]})["scores"]
            best = top[int(torch.argmax(scores))]
            td = time.perf_counter()
            prompt = f"Answer in one short sentence using only this note.\nNote: {chunks[best]}\nQuestion: {q}"
            out = tr.call("llm", {"prompt": prompt, "max_new": cfg["max_new"]})
            te = time.perf_counter()
            for k, v in zip(steps, [tb - ta, tc - tb, td - tc, te - td, te - ta], strict=True):
                steps[k].append(v * 1000)
            hits += best == gold
            new_tokens += len(out["ids"])
            answers.append(out["ids"])
        res["pipeline"] = {
            k: {"median_ms": round(statistics.median(v), 2), "p90_ms": _pct(v, 0.9)} for k, v in steps.items()
        }
        res["retrieval_top1"] = f"{hits}/{len(answers)}"
        res["llm_tokens"] = new_tokens
        res["answer_ids"] = answers
        res["sample_answer"] = llm_services_decode(paths["llm"], answers[0])
        res["rss_mb"] = _rss_mb([os.getpid(), *tr.pids()])
        if cuda:
            torch.cuda.synchronize()
            res["vram_used_mb"] = round((free0 - torch.cuda.mem_get_info()[0]) / 2**20)
        res["guard"] = guard_part(tr, cfg, llm_services)
    finally:
        tr.close()
    return res


def llm_services_decode(path: str, ids: list[int]) -> str:
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(path).decode(ids, skip_special_tokens=True)


def guard_part(tr: Any, cfg: dict[str, Any], llm_services: Any) -> dict[str, Any]:
    """Host decodes greedily; every step the guard picks the next token from the full logits."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dev = cfg["device"]
    path = cfg["paths"]["llm"]
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float16 if dev == "cuda" else torch.float32)
    model.to(dev).eval()
    local = llm_services.make_guard({"banned": cfg["banned"]})
    msgs = [{"role": "user", "content": "Write two sentences about keeping a shared lab tidy."}]
    ids = tok(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True), return_tensors="pt")

    @torch.inference_mode()
    def decode(pick: Any) -> tuple[list[int], float]:
        x, past, out, tg = ids["input_ids"].to(dev), None, [], 0.0
        for _ in range(cfg["guard_tokens"]):
            o = model(input_ids=x, past_key_values=past, use_cache=True)
            past = o.past_key_values
            logits = o.logits[0, -1].float()
            t = time.perf_counter()
            nxt = pick(logits)
            tg += time.perf_counter() - t
            out.append(nxt)
            x = torch.tensor([[nxt]], device=dev)
        return out, tg

    decode(lambda lg: local({"logits": lg})["next"])  # warm-up
    t = time.perf_counter()
    ref, tg_local = decode(lambda lg: local({"logits": lg})["next"])
    t_local = time.perf_counter() - t
    t = time.perf_counter()
    got, tg_remote = decode(lambda lg: tr.call("guard", {"logits": lg})["next"])
    t_remote = time.perf_counter() - t
    n = len(ref)
    return {
        "tokens": n,
        "vocab": int(model.config.vocab_size),
        "local_ms_per_token": round(t_local / n * 1000, 3),
        "remote_ms_per_token": round(t_remote / n * 1000, 3),
        "guard_call_local_ms": round(tg_local / n * 1000, 3),
        "guard_call_remote_ms": round(tg_remote / n * 1000, 3),
        "overhead_pct": round((t_remote / t_local - 1) * 100, 1),
        "same_tokens": got == ref,
    }


# ----------------------------------------------------------------------------- driver


def prepare(cfg: dict[str, Any]) -> None:
    """Download the models once (driver has network) and pick banned ids for the guard."""
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer

    names = {"embed": EMBED, "rerank": RERANK, "llm": cfg["llm"]}
    cfg["models"] = names
    cfg["paths"] = {
        k: snapshot_download(n, allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model"])
        for k, n in names.items()
    }
    tok = AutoTokenizer.from_pretrained(cfg["paths"]["llm"])
    cfg["banned"] = sorted({i for w in [" messy", " dirty", " clutter"] for i in tok.encode(w)})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    ap.add_argument("--modes", default=",".join(MODES))
    ap.add_argument("--llm", default=None, help="LLM repo id (default: 1.5B on cuda, 0.5B on cpu)")
    ap.add_argument("--questions", type=int, default=20)
    ap.add_argument("--max-new", type=int, default=64)
    ap.add_argument("--guard-tokens", type=int, default=64)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--one", default=None, help=argparse.SUPPRESS)  # internal: run one mode, cfg on stdin
    a = ap.parse_args()

    if a.one:
        cfg = json.loads(sys.stdin.read())
        print("RESULT " + json.dumps(run_mode(a.one, cfg)), flush=True)
        return

    cfg: dict[str, Any] = {
        "device": a.device,
        "llm": a.llm or LLM[a.device],
        "questions": a.questions,
        "max_new": a.max_new,
        "guard_tokens": a.guard_tokens,
    }
    prepare(cfg)
    env = {**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "TOKENIZERS_PARALLELISM": "false"}
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(ROOT / "src"), env.get("PYTHONPATH")]))
    results: dict[str, Any] = {}
    for mode in a.modes.split(","):
        print(f"== {mode}", flush=True)
        p = subprocess.run(
            [sys.executable, __file__, "--one", mode, "--device", a.device],
            input=json.dumps(cfg), capture_output=True, text=True, env=env, timeout=3600,
        )  # fmt: skip
        line = next((x for x in p.stdout.splitlines() if x.startswith("RESULT ")), None)
        if line is None:
            results[mode] = {"mode": mode, "error": (p.stderr or p.stdout)[-3000:]}
            print(results[mode]["error"], flush=True)
            continue
        results[mode] = json.loads(line[7:])
        r = results[mode]
        print(
            f"   startup {r['startup_s']} s · total median {r['pipeline']['total']['median_ms']} ms · "
            f"rss {r['rss_mb']} MB · vram {r.get('vram_used_mb', '-')} MB · top1 {r['retrieval_top1']} · "
            f"guard +{r['guard']['overhead_pct']}% ({r['guard']['guard_call_remote_ms']} ms/call)",
            flush=True,
        )
    ok = [r for r in results.values() if "answer_ids" in r]
    same = all(r["answer_ids"] == ok[0]["answer_ids"] for r in ok) if ok else False
    for r in ok:
        r.pop("answer_ids")
    summary: dict[str, Any] = {"same_answers_all_modes": same, "results": results}
    gpu = None
    if a.device == "cuda":
        import torch

        gpu = torch.cuda.get_device_name(0)
    summary["env"] = {
        "device": a.device,
        "gpu": gpu,
        "cpu": platform.processor() or platform.machine(),
        "python": platform.python_version(),
        "models": cfg["models"],
        "questions": a.questions,
        "max_new": a.max_new,
        "guard_tokens": a.guard_tokens,
    }
    print(f"same answers in all modes: {same}")
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(summary, indent=2) + "\n")
        print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
