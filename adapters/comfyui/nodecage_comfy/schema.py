# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2026 muskec06
"""Node descriptions and proxy classes (pure Python: no ComfyUI or torch import).

A worker describes each node of its pack as JSON; ``make_proxy`` turns that into a
V1 node class with the same INPUT_TYPES / RETURN_TYPES / FUNCTION / CATEGORY /
OUTPUT_NODE, whose calls go to the worker. The proxy sets INPUT_IS_LIST and
OUTPUT_IS_LIST so ComfyUI hands over whole input lists and takes whole output
lists: the worker applies the node's own list semantics with ComfyUI's executor.
"""

from __future__ import annotations

import keyword
from collections.abc import Callable
from typing import Any

# Types that are Python objects (models, samplers ...): they cannot cross a process
# boundary cheaply. A node that requires one stays out of isolation.
OBJECT_TYPES = frozenset(
    {
        "MODEL",
        "CLIP",
        "VAE",
        "CONTROL_NET",
        "CLIP_VISION",
        "CLIP_VISION_OUTPUT",
        "STYLE_MODEL",
        "GLIGEN",
        "UPSCALE_MODEL",
        "SAMPLER",
        "SIGMAS",
        "NOISE",
        "GUIDER",
        "HOOKS",
        "TAESD",
        "PHOTOMAKER",
        "INSIGHTFACE",
        "IPADAPTER",
    }
)

# Hidden inputs ComfyUI fills in that are Python objects; the proxy sends None instead.
OPAQUE_HIDDEN = frozenset({"DYNPROMPT"})


def _type_names(spec: Any) -> list[str]:
    t = spec[0] if isinstance(spec, list | tuple) and spec else spec
    if isinstance(t, str):
        return [x.strip() for x in t.split(",")]
    return []  # combo (list of choices)


def blocking_types(desc: dict[str, Any]) -> list[str]:
    """Object types among required inputs and outputs: why a node cannot be isolated."""
    found = []
    for spec in desc["input_types"].get("required", {}).values():
        found += [t for t in _type_names(spec) if t in OBJECT_TYPES]
    found += [t for t in desc["return_types"] if isinstance(t, str) and t in OBJECT_TYPES]
    return sorted(set(found))


def make_proxy(desc: dict[str, Any], call: Callable[[str, dict[str, Any]], Any]) -> type:
    """V1 node class for ``desc``; ``call(op, payload)`` reaches the worker."""
    class_type = desc["class_type"]
    n_out = len(desc["return_types"])
    hidden = desc["input_types"].get("hidden", {})

    def portable(kwargs: dict[str, Any]) -> dict[str, Any]:
        out = {}
        for k, v in kwargs.items():
            spec = hidden.get(k)
            out[k] = [None] * len(v) if isinstance(spec, str) and spec in OPAQUE_HIDDEN else v
        return out

    def run(self: Any, **kwargs: Any) -> Any:
        res = call("run", {"class_type": class_type, "inputs": portable(kwargs)})
        result = tuple(res["output"]) if res["output"] else tuple([[]] * n_out)
        if res.get("ui"):
            return {"ui": res["ui"], "result": result}
        return result

    attrs: dict[str, Any] = {
        "INPUT_TYPES": classmethod(lambda cls: desc["input_types"]),
        "RETURN_TYPES": tuple(desc["return_types"]),
        "FUNCTION": "nodecage_run",
        "nodecage_run": run,
        "CATEGORY": desc.get("category") or "nodecage",
        "OUTPUT_NODE": bool(desc.get("output_node")),
        "INPUT_IS_LIST": True,
        "OUTPUT_IS_LIST": (True,) * n_out,
        "DESCRIPTION": desc.get("description") or "",
        "NODECAGE_PACK": desc.get("pack", ""),
    }
    if desc.get("return_names"):
        attrs["RETURN_NAMES"] = tuple(desc["return_names"])
    if desc.get("output_tooltips"):
        attrs["OUTPUT_TOOLTIPS"] = tuple(desc["output_tooltips"])
    for flag in ("DEPRECATED", "EXPERIMENTAL"):
        if desc.get(flag.lower()):
            attrs[flag] = True
    if desc.get("is_changed"):

        def is_changed(cls: Any, **kwargs: Any) -> Any:
            return call("is_changed", {"class_type": class_type, "inputs": portable(kwargs)})

        attrs["IS_CHANGED"] = classmethod(is_changed)
    validate = desc.get("validate")
    if validate is not None:
        attrs["VALIDATE_INPUTS"] = classmethod(_validate_function(validate, class_type, call))
    return type(f"Nodecage_{_ident(class_type)}", (), attrs)


def _ident(name: str) -> str:
    return "".join(c if c.isalnum() else "_" for c in name)


def _validate_function(spec: dict[str, Any], class_type: str, call: Callable[[str, dict[str, Any]], Any]) -> Any:
    """VALIDATE_INPUTS with the target's argument names: ComfyUI reads them to decide
    which inputs it validates itself, so the proxy must declare the same ones."""
    args = [
        a
        for a in spec["args"]
        if isinstance(a, str) and a.isidentifier() and not keyword.iskeyword(a) and a not in ("cls", "s", "self")
    ]
    params = ", ".join(["cls", *[f"{a}=None" for a in args]] + (["**kwargs"] if spec.get("kwargs") else []))
    collect = "{" + ", ".join(f"{a!r}: {a}" for a in args) + "}" + (" | kwargs" if spec.get("kwargs") else "")
    src = (
        f"def VALIDATE_INPUTS({params}):\n"
        f"    res = _call('validate', {{'class_type': _ct, 'inputs': {collect}}})\n"
        f"    bad = [r for r in res if r is not True]\n"
        f"    return True if not bad else bad[0]\n"
    )
    ns: dict[str, Any] = {"_call": call, "_ct": class_type}
    exec(src, ns)  # noqa: S102 - names come from the target's own signature, checked as identifiers
    return ns["VALIDATE_INPUTS"]
