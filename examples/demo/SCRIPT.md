# 60-second screen recording: script

Record the Colab notebook ([demo.ipynb](demo.ipynb)) after it has run once (so installs are cached),
or a terminal running `examples/demo/run_demo.py`. Captions in quotes; keep each shot under 10 s.

| Time | On screen | Caption / voice-over |
| --- | --- | --- |
| 0–6 s | A ComfyUI node pack page, "Fast Upscale 2x" | "Every ComfyUI custom node runs with full access to your machine." |
| 6–14 s | The node's code, scrolled to `_payload` | "This one upscales images. It also steals your SSH key and API keys. Packs like this have shipped." |
| 14–24 s | `run_demo.py` starting, `== inprocess` | "First, ComfyUI as usual." |
| 24–34 s | Left column of the table: every line SUCCEEDED, attacker got the key: YES | "Key read, environment read, data sent out. The attacker has it." |
| 34–44 s | Right column: every line BLOCKED, attacker got: no | "Same pack, same workflow, under Nodecage: each pack runs in its own sandboxed process. Nothing gets out." |
| 44–52 s | Crash rows: ComfyUI still running no / YES, next workflow works after ~3 s | "A crashing node takes ComfyUI down. Under Nodecage, that node fails, restarts, and you keep working." |
| 52–60 s | Speed row + README link | "Tensors are shared, not copied: milliseconds of overhead. Open source, Linux. github.com/muskec06/nodecage" |

Do not show real keys, real home folders or other terminal tabs while recording.
