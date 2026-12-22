# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2026 muskec06
"""ComfyUI adapter for nodecage: unmodified custom node packs in isolated processes.

ComfyUI side: ``custom_node/nodecage`` (copy or link into ComfyUI's custom_nodes)
imports ``nodecage_comfy.entry``, which starts one worker per configured pack and
registers a proxy class for each of its nodes. Worker side: ``nodecage_comfy.worker``
boots ComfyUI's modules without the HTTP server, loads only that pack and runs
its nodes through ComfyUI's own executor helper. nodecage's core does not depend
on this package.
"""

__version__ = "0.1.0"
