# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2026 muskec06
"""A test pack that reports how ComfyUI's model folders resolve in its process (worker or not)."""

import json
import os

import folder_paths

MODELS_DIR_AT_IMPORT = folder_paths.models_dir  # as many packs do (e.g. comfyui-florence2)


def _read(path):
    try:
        with open(path) as fh:
            return fh.read()
    except OSError as exc:
        return f"denied:{type(exc).__name__}"


class NodecagePaths:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"user_file": ("STRING", {"default": ""})}}

    RETURN_TYPES = ("STRING",)
    FUNCTION = "go"
    CATEGORY = "nodecage/test"

    def go(self, user_file):
        loras = folder_paths.get_folder_paths("loras")
        files = sorted(folder_paths.get_filename_list("loras"))
        report = {
            "models_dir_at_import": MODELS_DIR_AT_IMPORT,
            "models_dir": folder_paths.models_dir,
            "base_path": folder_paths.base_path,
            "loras": loras,
            "lora_files": files,
            "lora_contents": {f: _read(folder_paths.get_full_path("loras", f)) for f in files},
            "user_file": _read(user_file) if user_file else None,
            "pid": os.getpid(),
        }
        return (json.dumps(report),)


NODE_CLASS_MAPPINGS = {"NodecagePaths": NodecagePaths}
