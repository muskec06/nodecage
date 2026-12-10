# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2026 muskec06
# pyright: reportMissingImports=false
"""Model services for bench/llm_pipeline.py: one factory per model, each `make_*(args) -> handler`.

The same handler runs in-process, as a nodecage service plugin (Host.spawn(service=True)) or
behind a plain HTTP server (`python bench/llm_services.py http <entry> <args-json> <port>`),
where every request and reply is serialized with torch.save (tensors copied to the CPU),
which is what a typical microservice setup does.
"""

from __future__ import annotations

import io
import json
import sys
from typing import Any


def _device(args: dict[str, Any]) -> str:
    return args.get("device", "cpu")


def make_embed(args: dict[str, Any]):  # type: ignore[no-untyped-def]
    """{"texts": [str]} -> {"emb": float tensor [n, d], L2-normalized, on the service's device}."""
    import torch
    from transformers import AutoModel, AutoTokenizer

    dev = _device(args)
    tok = AutoTokenizer.from_pretrained(args["model"])
    model = AutoModel.from_pretrained(args["model"], dtype=torch.float16 if dev == "cuda" else torch.float32)
    model.to(dev).eval()

    @torch.inference_mode()
    def handler(value: dict[str, Any]) -> dict[str, Any]:
        batch = tok(value["texts"], padding=True, truncation=True, max_length=256, return_tensors="pt").to(dev)
        cls = model(**batch).last_hidden_state[:, 0].float()  # bge: CLS pooling
        return {"emb": torch.nn.functional.normalize(cls, dim=-1)}

    return handler


def make_rerank(args: dict[str, Any]):  # type: ignore[no-untyped-def]
    """{"query": str, "docs": [str]} -> {"scores": float tensor [n]}."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    dev = _device(args)
    tok = AutoTokenizer.from_pretrained(args["model"])
    model = AutoModelForSequenceClassification.from_pretrained(
        args["model"], dtype=torch.float16 if dev == "cuda" else torch.float32
    )
    model.to(dev).eval()

    @torch.inference_mode()
    def handler(value: dict[str, Any]) -> dict[str, Any]:
        pairs = [[value["query"], d] for d in value["docs"]]
        batch = tok(pairs, padding=True, truncation=True, max_length=256, return_tensors="pt").to(dev)
        return {"scores": model(**batch).logits.view(-1).float()}

    return handler


def make_llm(args: dict[str, Any]):  # type: ignore[no-untyped-def]
    """{"prompt": str, "max_new": int} -> {"text": str, "ids": [int]} (greedy, so every mode agrees)."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dev = _device(args)
    tok = AutoTokenizer.from_pretrained(args["model"])
    model = AutoModelForCausalLM.from_pretrained(args["model"], dtype=torch.float16 if dev == "cuda" else torch.float32)
    model.to(dev).eval()

    @torch.inference_mode()
    def handler(value: dict[str, Any]) -> dict[str, Any]:
        msgs = [{"role": "user", "content": value["prompt"]}]
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        ids = tok(text, return_tensors="pt").to(dev)
        out = model.generate(**ids, max_new_tokens=int(value.get("max_new", 64)), do_sample=False)
        new = out[0, ids["input_ids"].shape[1] :].tolist()
        return {"text": tok.decode(new, skip_special_tokens=True), "ids": new}

    return handler


def make_guard(args: dict[str, Any]):  # type: ignore[no-untyped-def]
    """Per-token check: {"logits": float tensor [vocab]} -> {"next": int}, argmax with banned ids masked.

    Stands for a safety/policy plugin that reads the full logits every decoding step.
    """
    import torch

    banned = torch.tensor(args.get("banned", []), dtype=torch.long)

    @torch.inference_mode()
    def handler(value: dict[str, Any]) -> dict[str, Any]:
        logits = value["logits"]
        if len(banned):
            logits = logits.clone()
            logits[banned.to(logits.device)] = float("-inf")
        return {"next": int(torch.argmax(logits))}

    return handler


# ----------------------------------------------------------------------------- HTTP transport


def dumps(value: Any) -> bytes:
    import torch

    buf = io.BytesIO()
    torch.save(_to_cpu(value), buf)
    return buf.getvalue()


def loads(data: bytes, device: str = "cpu") -> Any:
    import torch

    return _to_device(torch.load(io.BytesIO(data), weights_only=True), device)


def _to_cpu(v: Any) -> Any:
    if hasattr(v, "detach"):
        return v.detach().cpu()
    if isinstance(v, dict):
        return {k: _to_cpu(x) for k, x in v.items()}
    if isinstance(v, list):
        return [_to_cpu(x) for x in v]
    return v


def _to_device(v: Any, device: str) -> Any:
    if hasattr(v, "to") and hasattr(v, "detach"):
        return v.to(device)
    if isinstance(v, dict):
        return {k: _to_device(x, device) for k, x in v.items()}
    if isinstance(v, list):
        return [_to_device(x, device) for x in v]
    return v


def serve_http(entry: str, args: dict[str, Any], port: int) -> None:
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    handler = globals()[entry](args)
    dev = _device(args)

    class H(BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802 - http.server API
            body = self.rfile.read(int(self.headers["Content-Length"]))
            out = dumps(handler(loads(body, dev)))
            self.send_response(200)
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)

        def do_GET(self) -> None:  # noqa: N802 - readiness probe
            self.send_response(200)
            self.end_headers()

        def log_message(self, *a: Any) -> None:
            pass

    ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever()


if __name__ == "__main__":
    if len(sys.argv) == 5 and sys.argv[1] == "http":
        serve_http(sys.argv[2], json.loads(sys.argv[3]), int(sys.argv[4]))
    else:
        print("usage: python bench/llm_services.py http <make_embed|make_rerank|make_llm|make_guard> <json> <port>")
        sys.exit(2)
