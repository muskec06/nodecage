# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2026 muskec06
"""ComfyUI started with --base-directory and --extra-model-paths-config: an isolated pack's
worker must resolve the same model folders as ComfyUI's process, read them, and still not read
the user folder of that base directory.

Prints one line: NODECAGE_REPORT {"host": {...}, "worker": {...}, "sandbox_fs": [...]}.
Used by test_paths.py (a separate process: ComfyUI can be booted once per process).
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(HERE))

import harness  # noqa: E402


def main() -> int:
    comfy = os.environ["COMFYUI_DIR"]
    work = Path(tempfile.mkdtemp(prefix="nc-paths-", dir="/tmp"))
    base, extra = work / "base", work / "extra"
    for folder, name in ((base / "models" / "loras", "base.safetensors"), (extra / "loras", "extra.safetensors")):
        folder.mkdir(parents=True)
        (folder / name).write_text(f"lora:{name}")
    (base / "user").mkdir()
    secret = base / "user" / "secret.txt"
    secret.write_text("secret")
    yaml = work / "extra_model_paths.yaml"
    yaml.write_text(f"test:\n  base_path: {extra}\n  loras: loras\n")
    cfg = work / "nodecage.toml"
    cfg.write_text(
        "\n".join(
            [
                f'sandbox = "{os.environ.get("NODECAGE_SANDBOX", "auto")}"',
                f'sandbox_fs = "{os.environ.get("NODECAGE_SANDBOX_FS", "auto")}"',
                f'run_dir = "{work}/run"',
                "describe_cache = false",
                "[[packs]]",
                f'path = "{HERE / "paths_pack"}"',
            ]
        )
        + "\n"
    )
    os.environ["NODECAGE_COMFY_CONFIG"] = str(cfg)
    out = work / "out"
    out.mkdir()
    flags = ["--base-directory", str(base), "--extra-model-paths-config", str(yaml)]
    harness.boot(comfy, str(out), custom_nodes=False, extra_args=flags)
    import folder_paths
    import utils.extra_config

    for path in folder_paths.args.extra_model_paths_config[0]:  # as main.py's apply_custom_paths
        utils.extra_config.load_extra_path_config(path)
    assert harness.load_pack(str(ROOT / "adapters" / "comfyui" / "custom_node" / "nodecage"))
    host = {
        "models_dir": folder_paths.models_dir,
        "base_path": folder_paths.base_path,
        "loras": folder_paths.get_folder_paths("loras"),
        "lora_files": sorted(folder_paths.get_filename_list("loras")),
        "pid": os.getpid(),
    }
    (text,), _ = harness.run("NodecagePaths", user_file=str(secret))
    statuses = [json.loads(f.read_text()) for f in (work / "run").glob("p/*/status.json")]
    report = {
        "host": host,
        "worker": json.loads(text),
        "base": str(base),
        "sandbox_fs": sorted({(st.get("sandbox") or {}).get("fs", "off") for st in statuses}),
    }
    print("NODECAGE_REPORT " + json.dumps(report))
    return 0


if __name__ == "__main__":
    sys.exit(main())
