# Nodecage

Run AI workflow plugins — ComfyUI custom nodes, model services, your own processing steps — each in
its own sandboxed process, and pass tensors between them without copying them off the GPU. A plugin
that crashes, leaks memory, reads your SSH keys or phones home is contained; the price is a fraction
of a millisecond per hand-off, not a copy of every frame.

Status: **0.1.0, early**. Linux only (x86_64, aarch64); Python 3.11+; PyTorch optional.
macOS and Windows run plugins in separate processes without a sandbox and are only tested for the
portable parts. Plan and decisions live in `docs/` (Turkish).

## Demo

A custom node pack that looks like an upscaler but reads your SSH key and API keys and sends them out
(fake keys, local server): in an unmodified ComfyUI every attempt succeeds, under Nodecage every one is
blocked, and a crashing node no longer takes ComfyUI down. Run it on Colab:
[examples/demo/demo.ipynb](examples/demo/demo.ipynb), or locally after `bash scripts/comfy_setup.sh`:

```bash
COMFYUI_DIR=.comfy/ComfyUI .comfy/venv/bin/python examples/demo/run_demo.py
```

## How it works

```
             host process (your app, e.g. ComfyUI)
        ┌──────────────────────────────────────────────┐
        │  Host: start / watch / restart plugins       │
        │  VRAM broker · status files · CLI            │
        └───────┬──────────────────────────┬───────────┘
   small        │ descriptors / JSON       │                 Unix sockets
   messages     ▼                          ▼
        ┌──────────────┐  descriptor  ┌──────────────┐
        │ plugin A     │ ───────────▶ │ plugin B     │   one process each,
        │ Landlock/ns  │              │ Landlock/ns  │   sandboxed (files, network,
        │ + seccomp    │              │ + seccomp    │   env, signals, ptrace)
        └──────┬───────┘              └──────┬───────┘
               │ writes                      │ reads (zero copy)
        ┌──────▼─────────────────────────────▼───────┐
        │  buffer pool: GPU memory (CUDA IPC) or      │   allocated once, shared;
        │  sealed memfd — slots, generations, checks  │   receivers validate every slot
        └─────────────────────────────────────────────┘
```

Tensors are written once into a pool that is shared when a plugin starts. Each message is a
52-byte descriptor (pool, slot, shape, dtype, sequence) or, for service calls, JSON with tensor
references; the receiver checks every reference before it touches memory. Two styles: a **bus**
(publish/subscribe streams of frames) and **RPC** (request/response with nested values — what the
ComfyUI adapter uses).

## Quick start

Core (a three-plugin chain from `plugin.toml` manifests):

```bash
git clone https://github.com/muskec06/nodecage && cd nodecage
bash scripts/setup.sh                                # uv environment with CPU PyTorch
uv run nodecage check examples/chain                 # validate manifests and wiring
uv run nodecage run examples/chain --duration 10     # start, watch, restart on crash
```

ComfyUI (install into ComfyUI's Python environment; not on PyPI yet):

```bash
pip install -e <nodecage> -e <nodecage>/adapters/comfyui
cd <ComfyUI>
python -m nodecage_comfy isolate ComfyUI-KJNodes     # --network open if the pack downloads models
python -m nodecage_comfy status                      # workers, sandbox, nodes left in-process
```

Restart ComfyUI: the pack's nodes appear as before, but run in a sandboxed worker. Nodes that hand
model objects between each other stay in-process (they are listed by `status`). Details:
[adapters/comfyui/README.md](adapters/comfyui/README.md).

## Measurements

Generated from `results/` by `python3 scripts/results_table.py --write`; a test keeps the table
and the files in step. GPU numbers come from a Tesla T4 on Google Colab (`scripts/colab_run.sh`),
CPU numbers from a cloud VM. Nothing is estimated: a missing run reads "not measured".

<!-- results:begin -->
| Measurement | Result | Compared | Machine | Data |
| --- | --- | --- | --- | --- |
| Hand a 33 MB 4K frame to the next plugin | in-process 0.18 ms · shared GPU pool 0.31 ms · nodecage bus 0.48 ms · host-memory copy 14.9 ms · localhost socket 72.5 ms | median per frame | Tesla T4, 2026-12-06 | [json](results/2026-12-06-faz0-kapi.json) |
| Segmentation chain, DeepLabV3-ResNet50, 3 plugins | 122.7 ms → 131.0 ms (+6.7 %) | in-process → isolated, per frame | Tesla T4, 2026-12-07 | [json](results/2026-12-07-faz1-kapi-gate1.json) |
| Same chain, DeepLabV3-MobileNetV3 (small model) | 14.9 ms → 17.7 ms (+18.4 %) | in-process → isolated, per frame | Tesla T4, 2026-12-07 | [json](results/2026-12-07-faz1-kapi-gate1.json) |
| Two models that need more VRAM than the budget | need 7600 MB, budget 6000 MB, peak 4100 MB; never over budget: yes | VRAM broker takes turns | Tesla T4, 2026-12-07 | [json](results/2026-12-07-faz1-kapi-gate1.json) |
| Service call, empty / 600 KB CUDA tensor | 0.24 ms / 0.53 ms | round trip | Tesla T4, 2026-12-08 | [json](results/2026-12-08-rpc-t4-rpc.json) |
| Service call that runs a GPU kernel | +0.97 ms vs in-process | extra time per call | Tesla T4, 2026-12-08 | [json](results/2026-12-08-rpc-t4-rpc.json) |
| … with NVIDIA MPS | +0.57 ms vs in-process | extra time per call | Tesla T4, 2026-12-08 | [json](results/2026-12-08-rpc-t4-rpc-mps.json) |
| RAG pipeline: embed → rerank → 0.5B LLM, each a sandboxed plugin | 619.9 ms → 658.1 ms; same answers: yes | in-process → isolated, per question | Tesla T4, 2026-12-08 | [json](results/2026-12-08-llm-t4-llm.json) |
| ComfyUI, 3 unmodified node packs isolated | outputs match in-process: yes; survives a crashing node: yes; every worker sandboxed: yes | end-to-end gate | Tesla T4, 2026-12-07 | [json](results/2026-12-07-faz2-kapi5-gate2.json) |
| Security demo: a malicious-looking node (examples/demo) | attacks blocked 10/10 (as usual: 0/10); after a crash ComfyUI stays up (as usual: dies) | ComfyUI as usual vs with nodecage | Tesla T4, 2026-12-09 | [json](results/2026-12-09-sec06h-demo.json) |
| ComfyUI node overhead, 512 px (GrowMask / ImageConcat / Canny) | +3.98 ms / +9.49 ms / +5.64 ms | isolated − in-process | Tesla T4, 2026-12-08 | [json](results/2026-12-08-readme-t4-overhead.json) |
| ComfyUI node overhead, 512 px (GrowMask / ImageConcat / Canny) | +4.06 ms / +5.32 ms / +3.12 ms | isolated − in-process | CPU (4 cores), 2026-12-08 | [json](results/2026-12-08-faz3-ekyuk-memcpy-cpu.json) |
| ComfyUI start-up / first workflow: in-process · isolated · isolated with cache | 9.6 s / 0.5 s · 28.9 s / 0.7 s · 9.3 s / 19.8 s | with cache the UI is up at once; the first workflow waits for the workers | Tesla T4, 2026-12-08 | [json](results/2026-12-08-readme-t4-startup.json) |
| ComfyUI start-up / first workflow: in-process · isolated · isolated with cache | 5.1 s / 0.3 s · 9.3 s / 0.5 s · 4.5 s / 5.1 s | with cache the UI is up at once; the first workflow waits for the workers | CPU, 2026-12-08 | [json](results/2026-12-08-comfy-startup-cpu.json) |
| Recovery after a plugin crash, GPU | not measured | crash → next good result | — | — |
<!-- results:end -->

Side by side with Comfy-Org's pyisolate and ComfyUI's V4 pack isolation, on the same packs and
GPU: [docs/compare/README.md](docs/compare/README.md).

What the numbers say: moving data between plugins costs about as much as in-process code once the
work per call is more than a few milliseconds (models, video). Very small, very fast nodes pay a
visible relative price (the MobileNet chain, 64 px ComfyUI nodes), and a plugin's own start-up
(CUDA, imports) is not faster than before.

## Writing a plugin

A plugin is a folder with a `plugin.toml` and a function. The SDK hands it
tensors that live in the shared pool (no copies), and checks shapes and dtypes
against the manifest:

```python
# brighten/plugin.py
import torch
from nodecage.sdk import plugin


@plugin.on("frames", out="bright")
def brighten(x, out):  # x: input frame, out: the output slot
    torch.mul(x, 1.2, out=out)  # write in place: zero copy
```

```toml
# brighten/plugin.toml
[plugin]
name = "brighten"
version = "0.1.0"
entry = "plugin.py:brighten"

[[inputs]]
topic = "frames"
shape = [3, 256, 256]
dtype = "float32"

[[outputs]]
topic = "bright"
shape = [3, 256, 256]
dtype = "float32"
```

Returning a tensor instead of writing to `out` also works (one device copy).
`@plugin.source(topic)` makes a source, `@plugin.on(topic)` without `out` a sink,
`framework="numpy"` or `"cupy"` gives DLPack views of the same memory. Full
example: `examples/chain/`.

Permissions are declared in the manifest and enforced by the kernel:

```toml
[permissions]
fs_read = ["."]      # own folder (plus Python and system libraries)
fs_write = []        # run dir and a private TMPDIR are always writable
network = "none"     # none | local | open
env = []             # extra environment variables to pass (secrets never pass by default)
unix_sockets = false # true only if the plugin must talk to a local daemon itself (MPS: see SECURITY.md)
```

## Limitations

- Linux only for the sandbox and for GPU sharing (PyTorch has no cross-process CUDA sharing on
  Windows). WSL2 is not supported yet.
- Every plugin process has its own CUDA context (extra VRAM, and the GPU switches between
  processes); NVIDIA MPS reduces the switching cost (see the table).
- Values that are not tensors or plain data (model objects, open files) cannot cross a process
  boundary; such ComfyUI nodes stay in-process.
- The sandbox cannot stop kernel or GPU driver exploits, and `network = "local"` is enforced like
  `"none"`. See [SECURITY.md](SECURITY.md) for what is and is not blocked.
- 0.x: the API may change between minor versions ([CHANGELOG.md](CHANGELOG.md)).

## License

Copyright 2026 muskec06 and the Nodecage contributors. Licensed under the
**Apache License 2.0** ([LICENSE](LICENSE), [NOTICE](NOTICE)); the name "Nodecage" is
not licensed (see [LICENSING.md](LICENSING.md)). Provided without any warranty.
Contributions are signed off under the DCO ([CONTRIBUTING.md](CONTRIBUTING.md)).
