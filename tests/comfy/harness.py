# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2026 muskec06
"""Run ComfyUI nodes in-process without the HTTP server (test bed only, .comfy venv).

`boot(comfy_dir, output_dir)` loads ComfyUI's built-in and custom nodes the way
main.py does; `run(class_type, **inputs)` calls one node through ComfyUI's own
executor helper (V1 and V3 nodes, lists, `ui` outputs) and returns (outputs, ui).
"""

from __future__ import annotations

import asyncio
import os
import sys
from typing import Any

_loop: asyncio.AbstractEventLoop | None = None


def boot(
    comfy_dir: str, output_dir: str, custom_nodes: bool = True, cpu: bool = True, extra_args: list[str] | None = None
) -> None:
    global _loop
    if _loop is not None:
        return
    comfy_dir = os.path.abspath(comfy_dir)
    sys.path.insert(0, comfy_dir)
    sys.argv = [sys.argv[0], *(["--cpu"] if cpu else []), "--disable-assets", "--disable-partner-nodes"]
    sys.argv += ["--output-directory", output_dir, *(extra_args or [])]
    import comfy.options

    comfy.options.enable_args_parsing()
    import folder_paths  # noqa: F401  (after argument parsing, like main.py)
    import nodes
    import server

    folder_paths.set_output_directory(output_dir)
    folder_paths.set_temp_directory(os.path.join(output_dir, "temp"))
    folder_paths.set_input_directory(os.path.join(output_dir, "input"))
    _loop = asyncio.new_event_loop()
    asyncio.set_event_loop(_loop)
    from app.assets.manager import default_asset_manager

    server.PromptServer(_loop, default_asset_manager())  # nodes register routes on PromptServer.instance at import
    _loop.run_until_complete(nodes.init_extra_nodes(init_custom_nodes=custom_nodes, init_api_nodes=False))


def load_pack(path: str) -> bool:
    """Load one custom node folder the way ComfyUI does (used for the nodecage adapter)."""
    import nodes

    assert _loop is not None, "boot() first"
    return _loop.run_until_complete(nodes.load_custom_node(path))


def node_class(class_type: str) -> Any:
    import nodes

    return nodes.NODE_CLASS_MAPPINGS[class_type]


def run(class_type: str, **inputs: Any) -> tuple[list[Any], dict[str, Any]]:
    import execution
    from comfy_api.internal import _ComfyNodeInternal

    assert _loop is not None, "boot() first"
    cls = node_class(class_type)
    obj = cls if issubclass(cls, _ComfyNodeInternal) else cls()
    input_data_all = {k: [v] for k, v in inputs.items()}
    output, ui, _, pending = _loop.run_until_complete(execution.get_output_data("golden", "1", obj, input_data_all))
    assert not pending
    return [o[0] if isinstance(o, list) and len(o) == 1 else o for o in output], ui
