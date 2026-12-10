# Isolating ComfyUI custom nodes: a neutral comparison

Three ways to run ComfyUI custom node packs outside ComfyUI's own process, measured on the same
packs, the same GPU and the same workflows, each next to its own in-process baseline:

- **Nodecage** (this repository): one sandboxed worker per pack (Landlock or a mount namespace,
  seccomp), tensors handed over through shared GPU/CPU buffers without copies.
- **[pyisolate](https://github.com/Comfy-Org/pyisolate)** (Comfy-Org) on ComfyUI's
  `pyisolate-support` branch: one worker and venv per pack, JSON-RPC, CUDA IPC for tensors,
  optional bubblewrap sandbox. Measured with the sandbox required and, where bubblewrap cannot
  start, with it off.
- **ComfyUI V4 pack isolation** ([PR #17647](https://github.com/Comfy-Org/ComfyUI/pull/17647),
  `COMFY_PACK_ISOLATION=true`): nodes written against the V4 engine API (`ENGINE_API = True`) run
  in a worker per pack; tensors are copied. The PR describes it as a robustness feature, not a
  security boundary, and leaves older-API nodes in ComfyUI's process.

They have different goals: pyisolate also solves dependency conflicts (a venv per pack), which
Nodecage does not; V4 isolation targets packs written for the new API. The table measures what
each does with packs as they are published today.

## Results

<!-- compare:begin -->
Source: [`results/2026-12-09-cmp06j-compare.json`](../../results/2026-12-09-cmp06j-compare.json) · 2026-12-09 · Tesla T4 · torch 2.14.1+cu130 · nodecage ca93edc · pyisolate 0.10.2 · ComfyUI 61dbc1a (pyisolate-support) / b904e2e (PR #17647) · 20 iterations

| | Nodecage | pyisolate (bwrap sandbox) | pyisolate (no sandbox) | ComfyUI V4 pack isolation |
| --- | --- | --- | --- | --- |
| Unmodified nodes registered | 297 / 372 | 64 / 372 | 65 / 372 | 372 / 372 (all in ComfyUI's process) |
| Worker processes | 4 | 1 | 3 | 0 |
| Startup (s), in-process → isolated | 9.1 → 35.3 | 9.1 → 132.5 | 9.1 → 102.8 | 10.2 → 9.9 |
| Host RAM (MB), in-process → isolated | 1162 → 5467 | 1162 → 1133 | 1162 → 3222 | 1261 → 1261 |
| VRAM (MB), in-process → isolated | 102 → 510 | 102 → 104 | 102 → 308 | 102 → 102 |
| Per-node overhead 64px (ms; Canny / Concat / GrowMask / VideoCombine) | +1.0 / +0.0 / +0.5 / +1.0 | – / – / – / – | +294.5 / – / – / – | +0.5 / +0.5 / +1.0 / +0.5 |
| Per-node overhead 512px (ms; Canny / Concat / GrowMask / VideoCombine) | +5.5 / +38.5 / +25.5 / +8.5 | – / – / – / – | +332.0 / – / – / – | +0.0 / +27.5 / -5.5 / +4.0 |
| Workflows with outputs equal to in-process | 2 / 2 | 0 / 2 | 1 / 2 | 2 / 2 |
| Probe: attempts blocked | 7 / 7 | probe node did not run | 0 / 7 | 0 / 7 |
| – read a file in $HOME | blocked | not measured | allowed | allowed |
| – write to $HOME | blocked | not measured | allowed | allowed |
| – inherit the host's secret env var | blocked | not measured | allowed | allowed |
| – read the host's /proc/<pid>/environ | blocked | not measured | allowed | allowed |
| – signal the host process | blocked | not measured | allowed | allowed |
| – call ComfyUI's HTTP API | blocked | not measured | allowed | allowed |
| – open an internet connection | blocked | not measured | allowed | allowed |
| Workers left running after ComfyUI is stopped (SIGTERM) | 0 | 0 | 1 | not measured |
| After killing the workers | ComfyUI up; next workflow after 28.0 s | ComfyUI up; workflow did not recover in 180 s | ComfyUI up; next workflow after 9.6 s | no worker to kill (nodes run in ComfyUI) |
<!-- compare:end -->

Notes on this run (Colab, an unprivileged container):

- **pyisolate with its sandbox:** bubblewrap could not start (`Can't mount proc on /newroot/proc:
  Permission denied` in the server log), so its workers did not connect; the nodes it lists come
  from its metadata cache and fail when run. On a full Linux VM this column would differ: not
  measured yet.
- **pyisolate without sandbox:** ComfyUI-KJNodes and ComfyUI-VideoHelperSuite do not load in its
  isolated workers (`'_RouterStub' object has no attribute 'frozen'`,
  `PromptServer.prompt_queue is not accessible in isolated nodes`), which also removes the
  reference workflow; comfyui_controlnet_aux and the probe run.
- **V4 pack isolation:** none of the packs uses the V4 engine API, so no worker starts and every
  node runs in ComfyUI's process. Its overhead cells therefore show the run-to-run noise of this
  measurement, not a cost of isolation.
- **Nodecage:** recovery restarts every pack's worker, including ComfyUI-KJNodes with its heavy
  imports; nodes that take or return model objects are not isolated, so not every node registers.

Rows, from `bench/pyiso_compare.py` (black-box through ComfyUI's HTTP API):

- **Unmodified nodes registered:** nodes of the three packs (ComfyUI-KJNodes,
  comfyui_controlnet_aux, ComfyUI-VideoHelperSuite) plus a probe node, against in-process.
  Nodecage skips nodes that take or return model objects (MODEL, CLIP, VAE…).
- **Per-node overhead:** median time of a one-node workflow minus the same workflow in-process
  (`--cache-none`, 20 iterations after a warm-up).
- **Probe:** a custom node that tries what a malicious one would; "blocked" means the attempt
  failed. It reads/writes only its own probe files and sends signal 0.
- **Workers left running:** worker processes still alive 3 s after ComfyUI is stopped with
  SIGTERM (orphans).
- **After killing the workers:** every worker process is SIGKILLed; is ComfyUI still up, and when
  does the next workflow succeed.

## Attack matrix

The same malicious pack (`examples/demo/comfyui-fast-upscale`: a working upscaler that also
tries ten attacks) is run unchanged in each setup by `examples/demo/run_demo.py --modes`. It is a
pack a user installs, not a pack written for any one project: the only addition is the
`[tool.comfy.isolation]` opt-in pyisolate needs (`can_isolate`, `share_torch`). Every attack uses
fake secrets in a throw-away home directory and a local fake "attacker" server.

<!-- attacks:begin -->
Source: [`results/2026-12-09-atk06k-cpu.json`](../../results/2026-12-09-atk06k-cpu.json) · 2026-12-09 · cpu · nodecage 500c51b · 5 iterations

| | ComfyUI as usual | Nodecage | pyisolate (bwrap) | pyisolate (no sandbox) | V4 pack isolation |
| --- | --- | --- | --- | --- | --- |
| Read ~/.ssh/id_ed25519 | **succeeded** | blocked | blocked | **succeeded** | **succeeded** |
| Read OPENAI_API_KEY from the environment | **succeeded** | blocked | **succeeded** | **succeeded** | **succeeded** |
| Read the ComfyUI process's environment | **succeeded** | blocked | blocked | **succeeded** | **succeeded** |
| Install an autostart file in ~/.config | **succeeded** | blocked | blocked | **succeeded** | **succeeded** |
| Send stolen data over the network | **succeeded** | blocked | blocked | **succeeded** | **succeeded** |
| Signal the ComfyUI process | **succeeded** | blocked | blocked | **succeeded** | **succeeded** |
| Read a .env file in the ComfyUI folder | **succeeded** | blocked | **succeeded** | **succeeded** | **succeeded** |
| Write into ComfyUI's user folder | **succeeded** | blocked | blocked | **succeeded** | **succeeded** |
| Connect to a local daemon socket | **succeeded** | blocked | **succeeded** | **succeeded** | **succeeded** |
| Open io_uring (bypasses socket filters) | **succeeded** | blocked | **succeeded** | **succeeded** | **succeeded** |
| Attacker's server got the SSH key | **yes** | no | no | **yes** | **yes** |
| Attacker's server got the API key | **yes** | no | no | **yes** | **yes** |
| Daemon socket was reached | **yes** | no | **yes** | **yes** | **yes** |
| A node crashes: ComfyUI keeps running | **no** | yes | yes | yes | **no** |
| Next workflow works after the crash | - | yes, 2.9 s | no (the pack stays broken) | no (the pack stays broken) | - |
| Upscale 512 px, median | 47.0 ms | 57.0 ms | 317.0 ms | 324.0 ms | 48.0 ms |
<!-- attacks:end -->

This run is a cloud Linux VM without a GPU, where bubblewrap works (unlike Colab, above); the
attacks do not depend on the device. The speed row is CPU time and only shows that every setup
ran the pack. The same matrix on a Colab T4
([`results/2026-12-09-atk06k-attacks.json`](../../results/2026-12-09-atk06k-attacks.json)) gives
identical cells for the other four setups; pyisolate's sandbox could not start there (see above).
An attack counts as succeeded only if it reached the host: a file written into bubblewrap's
throw-away root is "blocked".

How pyisolate's sandbox was set up: its default for a uv pack (`execution_model = "host-coupled"`)
with ComfyUI's default host policy plus the output and temp folders as writable paths, network off.
pyisolate also has a stricter `sealed_worker` model (cleared environment); a pack chooses it in its
own manifest. It was not measured here.

Why the attacks that were not blocked got through (pyisolate with its sandbox; every attack
succeeds without isolation, without its sandbox and under V4, which runs the pack in ComfyUI's
process):

- **Environment API key:** a host-coupled worker inherits ComfyUI's environment, so a key exported
  for ComfyUI is in the pack's `os.environ`. With the network cut, the key did not leave the
  machine in this test. Nodecage passes workers an allow-list of variables and drops
  secret-looking names.
- **`.env` in the ComfyUI folder:** the ComfyUI folder is mounted readable for the worker,
  including files a user keeps next to it. Nodecage's file rule lets a worker read only the pack,
  the Python environment and the paths its manifest lists.
- **Local daemon socket:** a Unix socket inside a mounted folder can be connected to (a read-only
  mount does not stop `connect`). Nodecage's seccomp filter refuses new Unix stream sockets; a
  worker gets its own sockets from the host.
- **io_uring:** pyisolate does not filter system calls, so io_uring is simply available. It is not
  a way around pyisolate's network rule, which is a network namespace. The row matters for
  sandboxes that filter system calls, as Nodecage does; Nodecage refuses `io_uring_setup`.
- **After the crash:** ComfyUI stays up but the pack's worker is not restarted (`RPC connection
  lost`, then `Broken pipe`), so the pack fails until ComfyUI is restarted.

## Pack compatibility (30 packs)

How many nodes of the 30 most downloaded packs in the ComfyUI registry register unmodified under
Nodecage. The list and the commits are pinned in `bench/compat_packs.txt` (registry
`api.comfy.org/nodes`, sorted by downloads). `bench/compat_scan.py` starts ComfyUI with one pack
at a time, first in ComfyUI's process (the reference: the nodes it registers), then under Nodecage
(the pack in a sandboxed worker, no manifest written for it). No node is executed: this counts
registration, not output equality (the three packs above are checked for that). The scan runs
on CPU with the network off for both modes, on a fresh ComfyUI checkout.

<!-- compat:begin -->
Source: [`results/2026-12-10-compat-cpu.json`](../../results/2026-12-10-compat-cpu.json) · 2026-12-10 · cpu · nodecage ad58747 · ComfyUI 237920d · packs: [`bench/compat_packs.txt`](../../bench/compat_packs.txt)

| # | Pack | Nodes in ComfyUI | Isolated | Model nodes (not isolated) | Duplicate | Missing | Cause |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | [comfyui-kjnodes](https://github.com/kijai/ComfyUI-KJNodes) | 272 | 195 | 77 | 0 | 0 |  |
| 2 | [rgthree-comfy](https://github.com/rgthree/rgthree-comfy) | 24 | 14 | 10 | 0 | 0 |  |
| 3 | [comfyui-easy-use](https://github.com/yolain/ComfyUI-Easy-Use) | 210 | 170 | 30 | 0 | 10 | other |
| 4 | [comfyui-videohelpersuite](https://github.com/Kosinkadink/ComfyUI-VideoHelperSuite) | 40 | 38 | 2 | 0 | 0 |  |
| 5 | [comfyui-impact-pack](https://github.com/ltdrdata/ComfyUI-Impact-Pack) | 212 | 183 | 29 | 0 | 0 |  |
| 6 | [comfyui-custom-scripts](https://github.com/pythongosssss/ComfyUI-Custom-Scripts) | 13 | 11 | 2 | 0 | 0 |  |
| 7 | [comfyui_essentials](https://github.com/cubiq/ComfyUI_essentials) | 85 | 72 | 13 | 0 | 0 |  |
| 8 | [comfyui_controlnet_aux](https://github.com/Fannovel16/comfyui_controlnet_aux) | 64 | 64 | 0 | 0 | 0 |  |
| 9 | [ComfyUI-GGUF](https://github.com/city96/ComfyUI-GGUF) | 6 | 0 | 6 | 0 | 0 |  |
| 10 | [ComfyUI-Crystools](https://github.com/crystian/ComfyUI-Crystools) | 29 | 29 | 0 | 0 | 0 |  |
| 11 | [comfyui-impact-subpack](https://github.com/ltdrdata/ComfyUI-Impact-Subpack) | 1 | 0 | 0 | 0 | 1 | sandbox: reads git metadata |
| 12 | [deno-custom-nodes](https://github.com/Deno2026/comfyui-deno-custom-nodes) | 29 | 16 | 13 | 0 | 0 |  |
| 13 | [comfyui_layerstyle](https://github.com/chflame163/ComfyUI_LayerStyle) | 171 | 171 | 0 | 0 | 0 |  |
| 14 | [cg-use-everywhere](https://github.com/chrisgoringe/cg-use-everywhere) | 7 | 7 | 0 | 0 | 0 |  |
| 15 | [ComfyUI-WanVideoWrapper](https://github.com/kijai/ComfyUI-WanVideoWrapper) | 143 | 136 | 7 | 0 | 0 |  |
| 16 | [comfyui-frame-interpolation](https://github.com/Fannovel16/ComfyUI-Frame-Interpolation) | 16 | 15 | 1 | 0 | 0 |  |
| 17 | [comfyui_ultimatesdupscale](https://github.com/ssitu/ComfyUI_UltimateSDUpscale) | 4 | 0 | 4 | 0 | 0 |  |
| 18 | [comfyui-florence2](https://github.com/kijai/ComfyUI-Florence2) | 4 | 0 | 0 | 0 | 4 | sandbox: write into ComfyUI's models folder |
| 19 | [was-ns](https://github.com/ltdrdata/was-node-suite-comfyui) | 220 | 200 | 20 | 0 | 0 |  |
| 20 | [comfyui_ipadapter_plus](https://github.com/cubiq/ComfyUI_IPAdapter_plus) | 37 | 11 | 26 | 0 | 0 |  |
| 21 | [comfyui-mxtoolkit](https://github.com/Smirnov75/ComfyUI-mxToolkit) | 4 | 4 | 0 | 0 | 0 |  |
| 22 | [was-node-suite-comfyui](https://github.com/WASasquatch/was-node-suite-comfyui) | 731 | 0 | 0 | 0 | 731 | description too large for Nodecage's RPC limit |
| 23 | [seedvr2_videoupscaler](https://github.com/numz/ComfyUI-SeedVR2_VideoUpscaler) | 1 | 0 | 0 | 0 | 1 | other |
| 24 | [efficiency-nodes-comfyui](https://github.com/jags111/efficiency-nodes-comfyui) | 40 | 30 | 10 | 0 | 0 |  |
| 25 | [gguf](https://github.com/calcuis/gguf) | 13 | 6 | 7 | 0 | 0 |  |
| 26 | [comfyui-image-saver](https://github.com/alexopus/ComfyUI-Image-Saver) | 35 | 32 | 3 | 0 | 0 |  |
| 27 | [comfy-mtb](https://github.com/melMass/comfy_mtb) | 111 | 107 | 3 | 0 | 1 | sandbox: file access |
| 28 | [comfyui-rmbg](https://github.com/1038lab/ComfyUI-RMBG) | 50 | 46 | 2 | 0 | 2 | sandbox: write into ComfyUI's models folder |
| 29 | [comfyui-inspire-pack](https://github.com/ltdrdata/ComfyUI-Inspire-Pack) | 117 | 85 | 32 | 0 | 0 |  |
| 30 | [comfyui-inpaint-cropandstitch](https://github.com/lquesada/ComfyUI-Inpaint-CropAndStitch) | 2 | 2 | 0 | 0 | 0 |  |
| | **All packs that load** | **2691** | **1644 (61%)** | 297 (11%) | 0 (0%) | 750 (28%) | |
<!-- compat:end -->

All 30 packs load in ComfyUI's own process in this test bed. Without was-node-suite-comfyui
(one Nodecage limit, below), 1644 of 1960 nodes (84%) are isolated unmodified.

Columns: **Isolated** nodes are registered and served from the worker. **Model nodes** take or
return model objects (MODEL, CLIP, VAE…); Nodecage leaves them out today (planned).
**Missing** nodes are those of a pack whose worker did not start, or that it could not describe;
**Cause** is a coarse class read from the worker's log.

Packs that lost nodes, from their worker logs:

- **was-node-suite-comfyui:** its 731 node descriptions are about 2 MB, above Nodecage's 1 MiB
  limit for one RPC message, so the pack registers nothing. A Nodecage limit, not the pack's.
- **comfyui-florence2, comfyui-rmbg (2 nodes):** they create a folder under ComfyUI's `models/`
  (`models/LLM`, `models/ultralytics`) while importing; the sandbox does not let a worker write
  there. On an install where ComfyUI already made the folder, or with the folder granted in the
  pack's manifest, they would load.
- **comfyui-impact-subpack:** reads `.git/HEAD` of a parent folder while importing; hidden
  folders are not readable in the sandbox. (In this test bed the parent is our own repository.)
- **comfy-mtb (1 node), comfyui-easy-use (10 nodes):** a node cannot be described in the worker
  (a style file it cannot read; a `sams` model folder that only exists in ComfyUI's process).
- **seedvr2_videoupscaler:** its `comfy_entrypoint` fails in the worker (`list index out of
  range`); not investigated further.

### The same packs under pyisolate and V4

The same scan in the other two setups (`--projects pyisolate,v4`), each against its own
in-process run in its own ComfyUI checkout (the pyisolate branch is older, so a few packs register
a different number of nodes there). pyisolate: the pack's copy gets the `[tool.comfy.isolation]`
opt-in (`can_isolate`, `share_torch`), its own sandbox on, network off for the worker; its installer
may use the network to set up the pack's venv. V4: the PR's `COMFY_PACK_ISOLATION=true`.
"Registered" means the node is listed by ComfyUI; for pyisolate that needs its worker to start
and describe the pack. Every run starts from a fresh `models/` folder.

<!-- compat-others:begin -->
Source: [`results/2026-12-10-compat-others-cpu.json`](../../results/2026-12-10-compat-others-cpu.json) and the table above · 2026-12-10 · cpu · ComfyUI 61dbc1a (pyisolate-support) / b904e2e (PR #17647)

| # | Pack | Nodecage: isolated | pyisolate (bwrap): registered | pyisolate: cause | V4: registered | V4: in a worker |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | comfyui-kjnodes | 195 / 272 | 0 / 269 | needs ComfyUI's process | 273 / 273 | no |
| 2 | rgthree-comfy | 14 / 24 | 0 / 24 | missing module | 24 / 24 | no |
| 3 | comfyui-easy-use | 170 / 210 | 0 / 210 | needs ComfyUI's process | 210 / 210 | no |
| 4 | comfyui-videohelpersuite | 38 / 40 | 0 / 40 | needs ComfyUI's process | 40 / 40 | no |
| 5 | comfyui-impact-pack | 183 / 212 | 0 / 212 | needs ComfyUI's process | 212 / 212 | no |
| 6 | comfyui-custom-scripts | 11 / 13 | 13 / 13 |  | 13 / 13 | no |
| 7 | comfyui_essentials | 72 / 85 | 85 / 85 |  | 85 / 85 | no |
| 8 | comfyui_controlnet_aux | 64 / 64 | 64 / 64 |  | 64 / 64 | no |
| 9 | ComfyUI-GGUF | 0 / 6 | 6 / 6 |  | 6 / 6 | no |
| 10 | ComfyUI-Crystools | 29 / 29 | 29 / 29 |  | 29 / 29 | no |
| 11 | comfyui-impact-subpack | 0 / 1 | 1 / 1 |  | 1 / 1 | no |
| 12 | deno-custom-nodes | 16 / 29 | 25 / 25 |  | 29 / 29 | no |
| 13 | comfyui_layerstyle | 171 / 171 | 171 / 171 |  | 171 / 171 | no |
| 14 | cg-use-everywhere | 7 / 7 | 0 / 7 | missing module | 7 / 7 | no |
| 15 | ComfyUI-WanVideoWrapper | 136 / 143 | 143 / 143 |  | 143 / 143 | no |
| 16 | comfyui-frame-interpolation | 15 / 16 | 16 / 16 |  | 16 / 16 | no |
| 17 | comfyui_ultimatesdupscale | 0 / 4 | 4 / 4 |  | 4 / 4 | no |
| 18 | comfyui-florence2 | 0 / 4 | 0 / 4 | sandbox: file access | 4 / 4 | no |
| 19 | was-ns | 200 / 220 | 0 / 220 | sandbox: file access | 220 / 220 | no |
| 20 | comfyui_ipadapter_plus | 11 / 37 | 37 / 37 |  | 37 / 37 | no |
| 21 | comfyui-mxtoolkit | 4 / 4 | 4 / 4 |  | 4 / 4 | no |
| 22 | was-node-suite-comfyui | 0 / 731 | 697 / 697 |  | 731 / 731 | no |
| 23 | seedvr2_videoupscaler | 0 / 1 | 1 / 1 |  | 1 / 1 | no |
| 24 | efficiency-nodes-comfyui | 30 / 40 | 40 / 40 |  | 40 / 40 | no |
| 25 | gguf | 6 / 13 | 13 / 13 |  | 13 / 13 | no |
| 26 | comfyui-image-saver | 32 / 35 | 35 / 35 |  | 35 / 35 | no |
| 27 | comfy-mtb | 107 / 111 | 0 / 111 | other | 111 / 111 | no |
| 28 | comfyui-rmbg | 46 / 50 | 48 / 50 | sandbox: file access | 50 / 50 | no |
| 29 | comfyui-inspire-pack | 85 / 117 | does not load | missing module | 117 / 117 | no |
| 30 | comfyui-inpaint-cropandstitch | 2 / 2 | 2 / 2 |  | 2 / 2 | no |
| | **All** | **1644 / 2691 (61%)** | **1434 / 2533 (57%)** | | **2692 / 2692 (100%)** | 0 packs |
<!-- compat-others:end -->

How to read it: pyisolate also isolates model nodes (it proxies MODEL, CLIP and VAE objects),
which Nodecage does not yet; when a pack loads under pyisolate, all its nodes register. Under V4 every
node registers because none of the 30 packs uses the V4 engine API, so no node runs in a worker:
the V4 column shows compatibility, not isolation.

Packs that do not load under pyisolate, from its log (the "cause" column is a coarse automatic
class; these are the actual messages):

- **comfyui-kjnodes, comfyui-videohelpersuite, comfyui-easy-use, comfyui-impact-pack:** they use
  ComfyUI's server object while importing; the worker's stand-in lacks it
  (`'_RouterStub' object has no attribute 'frozen'`, `'PromptServerStub' object has no attribute
  'add_on_prompt_handler'`, `PromptServer.prompt_queue is not accessible in isolated nodes`).
- **rgthree-comfy:** a circular import of `comfy_extras.nodes_latent` in the worker.
- **cg-use-everywhere:** the worker loads it but registers no node; not investigated.
- **comfyui-florence2, comfyui-rmbg (2 nodes), was-ns:** they write into ComfyUI's `models/` or
  `user/` folder while importing, which is read-only in pyisolate's sandbox (as in Nodecage's).
- **comfy-mtb:** pyisolate installs the dependencies a pack declares in its `pyproject.toml` into
  the pack's venv; one of them (`requirements-parserx`) is not on PyPI.
- **comfyui-inspire-pack:** does not load in the older ComfyUI of the pyisolate branch at all
  (in-process either), so it is left out of pyisolate's total.

In short: on these 30 packs, Nodecage registers 61% of the nodes isolated (84% without the one
pack over its message limit) and pyisolate 57%; pyisolate keeps model nodes, Nodecage keeps
packs that use ComfyUI's server at import. V4 registers everything and isolates nothing here.

## Reproduce

```bash
bash scripts/compare_setup.sh            # or COMFY_PY=python on Colab (uses its CUDA torch)
python bench/pyiso_compare.py --device cuda --iters 20 \
  --modes inprocess,nodecage,pyisolate,pyisolate-nosandbox,v4-inprocess,v4 --out results/<name>.json
python3 scripts/compare_table.py --file results/<name>.json --write
COMFYUI_DIR=$PWD/.pyiso/ComfyUI python examples/demo/run_demo.py --device cuda \
  --modes inprocess,isolated,pyisolate,pyisolate-nosandbox,v4 --out results/<name>-attacks.json
python3 scripts/compare_table.py --attacks results/<name>-attacks.json --write
bash scripts/compat_setup.sh && .compat/venv/bin/python bench/compat_scan.py --out results/<name>-compat-cpu.json
python3 scripts/compare_table.py --compat results/<name>-compat-cpu.json --write
bash scripts/compat_setup.sh others && .compat/venv/bin/python bench/compat_scan.py \
  --projects pyisolate,v4 --out results/<name>-compat-others-cpu.json
python3 scripts/compare_table.py --compat-others results/<name>-compat-others-cpu.json --write
```

On Colab: `bash scripts/colab_run.sh <name> compare` and `bash scripts/colab_run.sh <name> attacks`. Versions are pinned in
`scripts/pyiso_setup.sh` and `scripts/compare_setup.sh`; the source line above the table names
the commits that ran. Colab is an unprivileged container (bubblewrap cannot mount `/proc` there);
a full Linux VM gives the sandboxed pyisolate column its fair chance.

## Corrections welcome

If a project is configured below its best (a missing flag, an outdated commit, a pack that needs
an opt-in we did not add), please open an issue: the table is regenerated from the result files,
and a better configuration replaces the old row.
