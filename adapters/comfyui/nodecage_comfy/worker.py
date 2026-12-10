# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2026 muskec06
# pyright: reportMissingImports=false
"""Worker process: ComfyUI's modules without the HTTP server, one custom node pack.

``make(args)`` is a nodecage service entry (Host.spawn(..., service=True)). args:
  comfy_dir   ComfyUI checkout (its modules are imported from there)
  pack        path of the custom node pack (folder or .py file)
  output_dir, input_dir, temp_dir   the main ComfyUI's folders
  comfy_args  extra ComfyUI command line flags (e.g. ["--cpu"])
  model_paths the main ComfyUI's model folders (entry.model_paths): --base-directory,
              --models-directory and extra model path configs as resolved there
Requests (nodecage.rpc values): {"op": "describe"} | {"op": "run" | "is_changed" |
"validate", "class_type": ..., "inputs": {name: [values]}}.
"""

from __future__ import annotations

import asyncio
import inspect
import logging
import os
import signal
import sys
from typing import Any

from nodecage import rpc

log = logging.getLogger("nodecage.comfy")


def apply_model_paths(folder_paths: Any, paths: dict[str, Any]) -> None:
    """Make this process's folder_paths resolve models as the main ComfyUI does (entry.model_paths).
    Before any node is imported: packs read folder_paths.models_dir at import time."""
    folder_paths.base_path = paths["base_path"]
    folder_paths.models_dir = paths["models_dir"]
    for key, (folders, exts) in paths["folders"].items():
        folder_paths.folder_names_and_paths[key] = (list(folders), set(exts))
    getattr(folder_paths, "filename_list_cache", {}).clear()


def boot(
    comfy_dir: str,
    output_dir: str,
    input_dir: str,
    temp_dir: str,
    comfy_args: list[str],
    model_paths: dict[str, Any] | None = None,
) -> Any:
    """Import ComfyUI the way main.py does (argument parsing, folders, PromptServer, built-in nodes)."""
    comfy_dir = os.path.abspath(comfy_dir)
    # the host starts plugins in a private temp dir; node packs expect ComfyUI's folder as cwd
    # (relative paths). Only after the sandbox: cwd no longer widens what may be read.
    os.chdir(comfy_dir)
    if comfy_dir not in sys.path:
        sys.path.insert(0, comfy_dir)
    # newer ComfyUI flags; older versions (e.g. the pyisolate branch) reject unknown arguments
    with open(os.path.join(comfy_dir, "comfy", "cli_args.py")) as f:
        known = f.read()
    flags = [a for a in ("--disable-assets", "--disable-partner-nodes") if f'"{a}"' in known]
    import tempfile

    private = tempfile.gettempdir()
    sys.argv = [sys.argv[0], *flags, *comfy_args]
    # torch exports its cache dirs into os.environ, so a worker inherits the parent's (outside the
    # sandbox); keep the worker's caches in its private temp dir instead
    os.environ["TORCHINDUCTOR_CACHE_DIR"] = os.path.join(private, "torchinductor")
    os.environ["TRITON_CACHE_DIR"] = os.path.join(private, "triton")
    import comfy.options

    comfy.options.enable_args_parsing()
    import folder_paths

    if model_paths:
        apply_model_paths(folder_paths, model_paths)
    if os.path.isdir(os.path.join(comfy_dir, "utils")):
        # as main.py does early: bind ComfyUI's utils package before nodes puts ComfyUI/comfy first
        # on sys.path (its utils.py would shadow the package for later imports)
        import utils  # noqa: F401
    import nodes
    import server

    folder_paths.set_output_directory(output_dir)
    folder_paths.set_input_directory(input_dir)
    folder_paths.set_temp_directory(temp_dir)
    if hasattr(folder_paths, "set_user_directory"):  # some versions create it at PromptServer start
        user = os.path.join(private, "comfy_user")
        os.makedirs(user, exist_ok=True)
        folder_paths.set_user_directory(user)
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    try:  # packs register routes on PromptServer.instance
        from app.assets.manager import default_asset_manager
    except ImportError:  # ComfyUI before the assets system
        server.PromptServer(loop)
    else:
        server.PromptServer(loop, default_asset_manager())
    loop.run_until_complete(nodes.init_extra_nodes(init_custom_nodes=False, init_api_nodes=False))
    return loop


def _jsonable(v: Any, where: str) -> Any:
    """INPUT_TYPES can hold odd values (str subclasses, objects in options): keep what JSON can carry."""
    if v is None or isinstance(v, bool | int | float):
        return v
    if isinstance(v, str):
        return str(v)
    if isinstance(v, list | tuple):
        return [_jsonable(x, where) for x in v]
    if isinstance(v, dict):
        return {str(k): _jsonable(x, where) for k, x in v.items()}
    log.warning("nodecage: %s: %s value replaced by its repr", where, type(v).__name__)
    return repr(v)


class Worker:
    def __init__(self, args: dict[str, Any]) -> None:
        self.loop = boot(
            args["comfy_dir"],
            args["output_dir"],
            args["input_dir"],
            args["temp_dir"],
            list(args.get("comfy_args", [])),
            args.get("model_paths"),
        )
        import nodes

        before = set(nodes.NODE_CLASS_MAPPINGS)
        self.pack = os.path.abspath(args["pack"])
        ok = self.loop.run_until_complete(nodes.load_custom_node(self.pack))
        if not ok:
            raise RuntimeError(f"ComfyUI could not load {self.pack} (see the log above)")
        self.classes = {k: nodes.NODE_CLASS_MAPPINGS[k] for k in nodes.NODE_CLASS_MAPPINGS if k not in before}
        self.display = {k: nodes.NODE_DISPLAY_NAME_MAPPINGS.get(k, k) for k in self.classes}
        self._instances: dict[str, Any] = {}

    # ------------------------------------------------------------ describe

    def _is_v3(self, cls: Any) -> bool:
        from comfy_api.internal import _ComfyNodeInternal

        return issubclass(cls, _ComfyNodeInternal)

    def _hooks(self, cls: Any) -> tuple[str | None, str | None]:
        """(is-changed method, validate method) names as execution.py looks them up."""
        if self._is_v3(cls):
            from comfy_api.internal import first_real_override

            changed = "fingerprint_inputs" if first_real_override(cls, "fingerprint_inputs") else None
            validate = "validate_inputs" if first_real_override(cls, "validate_inputs") else None
            return changed, validate
        return (
            "IS_CHANGED" if hasattr(cls, "IS_CHANGED") else None,
            "VALIDATE_INPUTS" if hasattr(cls, "VALIDATE_INPUTS") else None,
        )

    def describe(self) -> list[dict[str, Any]]:
        out = []
        for name, cls in self.classes.items():
            try:
                changed, validate = self._hooks(cls)
                vspec = None
                if validate:
                    fn = getattr(cls, validate)
                    spec = inspect.getfullargspec(fn)
                    vspec = {"args": list(spec.args), "kwargs": spec.varkw is not None}
                out.append(
                    {
                        "class_type": name,
                        "display_name": self.display[name],
                        "pack": os.path.basename(self.pack),
                        "v3": self._is_v3(cls),
                        "input_types": _jsonable(cls.INPUT_TYPES(), f"{name}.INPUT_TYPES"),
                        "return_types": [str(t) for t in cls.RETURN_TYPES],
                        "return_names": list(getattr(cls, "RETURN_NAMES", None) or []),
                        "output_tooltips": _jsonable(list(getattr(cls, "OUTPUT_TOOLTIPS", None) or []), name),
                        "category": getattr(cls, "CATEGORY", ""),
                        "output_node": bool(getattr(cls, "OUTPUT_NODE", False)),
                        "description": str(getattr(cls, "DESCRIPTION", "") or ""),
                        "deprecated": bool(getattr(cls, "DEPRECATED", False)),
                        "experimental": bool(getattr(cls, "EXPERIMENTAL", False)),
                        "is_changed": changed is not None,
                        "validate": vspec,
                    }
                )
            except Exception as exc:  # one odd node must not hide the others
                log.warning("nodecage: cannot describe %s: %r", name, exc)
        return out

    # ----------------------------------------------------------------- run

    def _obj(self, class_type: str) -> Any:
        cls = self.classes[class_type]
        if self._is_v3(cls):
            return cls
        if class_type not in self._instances:  # ComfyUI keeps one instance per node; one per class here
            self._instances[class_type] = cls()
        return self._instances[class_type]

    def _map(self, class_type: str, inputs: dict[str, list[Any]], func: str) -> list[Any]:
        import execution

        obj = self._obj(class_type) if func == "FUNCTION" else self.classes[class_type]
        name = obj.FUNCTION if func == "FUNCTION" else func

        async def go() -> list[Any]:
            res = await execution._async_map_node_over_list("nodecage", "nodecage", obj, inputs, name)
            return await execution.resolve_map_node_over_list_results(res)

        return self.loop.run_until_complete(go())

    def run(self, class_type: str, inputs: dict[str, list[Any]]) -> dict[str, Any]:
        import execution

        obj = self._obj(class_type)

        async def go() -> Any:
            return await execution.get_output_data("nodecage", "nodecage", obj, inputs)

        output, ui, has_subgraph, pending = self.loop.run_until_complete(go())
        if has_subgraph or pending:
            raise RuntimeError(f"{class_type}: subgraph expansion / pending tasks are not supported in isolation")
        return {"output": [[_portable(v, class_type) for v in out] for out in output], "ui": ui}

    def handle(self, value: dict[str, Any]) -> Any:
        op = value.get("op")
        if op == "describe":
            return self.describe()
        _set_interrupt(False)  # a cancel meant for an earlier call
        class_type = value["class_type"]
        if class_type not in self.classes:
            raise KeyError(f"{class_type} is not a node of {self.pack}")
        if op == "run":
            return self.run(class_type, value["inputs"])
        changed, validate = self._hooks(self.classes[class_type])
        if op == "is_changed" and changed:
            return [_portable(v, class_type) for v in self._map(class_type, value["inputs"], changed)]
        if op == "validate" and validate:
            return [_portable(v, class_type) for v in self._map(class_type, value["inputs"], validate)]
        raise ValueError(f"unknown op {op!r} for {class_type}")


def _portable(v: Any, where: str) -> Any:
    """A value nodecage.rpc can carry, else None (logged): e.g. VHS's lazy audio object."""
    try:
        rpc.flatten(v)
        return v
    except rpc.RpcError as exc:
        log.warning("nodecage: %s returned a value that cannot leave the worker (%s); sent as None", where, exc)
        return None


def _set_interrupt(value: bool) -> None:
    try:
        import comfy.model_management as mm
    except ImportError:
        return
    mm.interrupt_current_processing(value)


def make(args: dict[str, Any]) -> Any:
    worker = Worker(args)
    # ComfyUI's cancel button, passed on by the main process (entry.IsolatedPack): nodes that check
    # the interrupt flag (samplers, progress bars) stop with InterruptProcessingException
    signal.signal(signal.SIGUSR1, lambda *_: _set_interrupt(True))
    return worker.handle
