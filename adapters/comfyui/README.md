# nodecage-comfyui

Run **unmodified** ComfyUI custom node packs in separate, sandboxed processes with
[nodecage](../../README.md). A crash in an isolated pack fails that node with a clear
error and restarts its worker; ComfyUI keeps running.

## Setup

1. Install into ComfyUI's Python environment: `pip install nodecage-comfyui` (not on PyPI yet: from a
   checkout, `pip install -e <nodecage> -e <nodecage>/adapters/comfyui`)
2. From the ComfyUI folder, isolate a pack and restart ComfyUI:

```bash
python -m nodecage_comfy isolate ComfyUI-KJNodes      # --network open if the pack downloads models
python -m nodecage_comfy status                       # workers, sandbox, nodes left in-process
python -m nodecage_comfy restore ComfyUI-KJNodes      # undo
```

`isolate` moves the pack from `custom_nodes/` to `custom_nodes_isolated/`, lists it in
`nodecage.toml` and installs the proxy node `custom_nodes/nodecage`. The config can also be edited
by hand:

```toml
sandbox = "auto"       # auto | require | off
sandbox_fs = "auto"    # auto (Landlock, else mount namespace) | landlock | namespace

call_timeout = 0       # s; > 0: a longer node call kills the worker, which restarts

[[packs]]
path = "custom_nodes_isolated/ComfyUI-KJNodes"
network = "none"
fs_read = []           # extra readable paths (e.g. models outside ComfyUI)
fs_write = []
```

A worker reads ComfyUI's code and models, its own pack and the input folder; not `user/`,
`custom_nodes/` or other packs. It writes the output folder and a private temp folder. ComfyUI's
cancel button reaches it; a worker that does not stop within 10 s is restarted.

Startup: from the second start on, a pack's nodes are registered from a cached description, so
ComfyUI starts as fast as without isolation while the workers boot; the first workflow waits for them.

## Limits (current)

- Nodes that take or return model objects (MODEL, CLIP, VAE, ...) are not isolated (skipped with a warning).
- Output values that are Python objects (e.g. lazy audio) come back as `None`.
- Tensors are copied once into shared memory on each side of a call.
- HTTP routes a pack registers live in its worker and are not reachable from ComfyUI's server.

License: Apache-2.0 (see LICENSE, NOTICE and LICENSING.md).
