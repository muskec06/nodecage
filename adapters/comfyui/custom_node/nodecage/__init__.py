# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2026 muskec06
"""ComfyUI custom node: copy or link this folder into ComfyUI/custom_nodes/nodecage.

Needs the nodecage and nodecage-comfyui packages in ComfyUI's environment.
Isolated packs are listed in ComfyUI/nodecage.toml (see nodecage_comfy.entry).
"""

from nodecage_comfy.entry import load

NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS = load()
