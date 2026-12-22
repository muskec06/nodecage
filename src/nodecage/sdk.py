# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2026 muskec06
"""Plugin SDK: write a plugin as a plain function on tensors.

    from nodecage.sdk import plugin

    @plugin.on("frames", out="processed")
    def brighten(x):
        return x * 1.2              # copied into the output slot (one device copy)

    @plugin.on("frames", out="processed")
    def brighten_in_place(x, out):  # zero copy: write straight into the slot
        torch.mul(x, 1.2, out=out)

    @plugin.source("frames")
    def make(out, ctx):             # sources fill the slot they are given
        out.fill_(ctx.seq)

    @plugin.on("processed")
    def show(x):                    # sinks return nothing
        print(x.mean())

    @show.on_load                   # optional: the VRAM broker loads lazily and may unload
    def load(ctx): ...
    @show.on_unload
    def unload(ctx): ...

The manifest's ``entry`` names the decorated function. Parameters are matched by
name: the first one receives the input (``on``) or the output slot (``source``);
``out`` receives the output slot, ``ctx`` the :class:`~nodecage.plugin.Context`.
Return ``plugin.SKIP`` to publish nothing for this frame.

``framework="numpy"`` or ``"cupy"`` hands over DLPack views of the same memory
(no copy) instead of torch tensors. Shapes and dtypes are checked against the
manifest, and a mismatch raises an error that says what was expected.
"""

from __future__ import annotations

import inspect
from collections.abc import Callable
from typing import Any

from .plugin import Context, PluginDataError

FRAMEWORKS = ("torch", "numpy", "cupy")


class _Skip:
    def __repr__(self) -> str:
        return "plugin.SKIP"


SKIP = _Skip()


def _to_framework(t: Any, framework: str) -> Any:
    if framework == "torch":
        return t
    if framework == "numpy":
        import numpy as np

        if t.device.type != "cpu":
            raise PluginDataError(f"framework='numpy' needs CPU memory, the frame is on {t.device}; use 'cupy'")
        return np.from_dlpack(t)
    import cupy  # type: ignore[import-not-found]

    return cupy.from_dlpack(t)


def _to_torch(x: Any) -> Any:
    import torch

    if isinstance(x, torch.Tensor):
        return x
    if hasattr(x, "__dlpack__"):
        return torch.from_dlpack(x)
    return torch.as_tensor(x)


def _dtype_name(t: Any) -> str:
    return str(t.dtype).removeprefix("torch.")


class Handler:
    """A decorated plugin function; the runtime calls it once per frame with a Context."""

    def __init__(
        self,
        fn: Callable[..., Any],
        *,
        input_topic: str | None,
        output_topic: str | None,
        framework: str,
    ) -> None:
        if framework not in FRAMEWORKS:
            raise ValueError(f"framework must be one of {FRAMEWORKS}, got {framework!r}")
        self.fn = fn
        self.input_topic = input_topic
        self.output_topic = output_topic
        self.framework = framework
        params = list(inspect.signature(fn).parameters)
        self._wants_ctx = "ctx" in params
        self._wants_out = "out" in params
        positional = [p for p in params if p not in ("ctx", "out")]
        if input_topic is not None and not positional:
            raise TypeError(f"{fn.__name__}: needs a parameter for the input tensor")
        if input_topic is None and output_topic is not None and not (self._wants_out or positional):
            raise TypeError(f"{fn.__name__}: a source needs a parameter for the output slot")
        self._first = positional[0] if positional else None
        self.load_hook: Callable[[Context], Any] | None = None
        self.unload_hook: Callable[[Context], Any] | None = None
        self._checked = False
        self.__name__ = getattr(fn, "__name__", "handler")
        self.__doc__ = fn.__doc__

    def on_load(self, fn: Callable[[Context], Any]) -> Callable[[Context], Any]:
        """Register a hook that loads the model (called before the first frame and after evictions)."""
        self.load_hook = fn
        return fn

    def on_unload(self, fn: Callable[[Context], Any]) -> Callable[[Context], Any]:
        """Register a hook that frees the model (the VRAM broker needs the memory back)."""
        self.unload_hook = fn
        return fn

    def _check_wiring(self, ctx: Context) -> None:
        name = self.__name__
        if ctx.input_topic != self.input_topic:
            raise PluginDataError(
                f"{name} handles input {self.input_topic!r}, but the manifest gives {ctx.input_topic!r}"
            )
        outs = set(ctx.output_specs)
        want = {self.output_topic} if self.output_topic else set()
        if outs != want:
            raise PluginDataError(
                f"{name} writes {sorted(want) or 'nothing'}, but the manifest declares outputs {sorted(outs) or 'none'}"
            )
        self._checked = True

    def __call__(self, ctx: Context) -> bool:
        if not self._checked:
            self._check_wiring(ctx)
        kwargs: dict[str, Any] = {}
        slot = ctx.output(self.output_topic) if self.output_topic else None
        if self.input_topic is not None:
            assert self._first is not None
            kwargs[self._first] = _to_framework(ctx.input, self.framework)
        elif slot is not None and self._first is not None and not self._wants_out:
            kwargs[self._first] = _to_framework(slot, self.framework)
        if self._wants_out and slot is not None:
            kwargs["out"] = _to_framework(slot, self.framework)
        if self._wants_ctx:
            kwargs["ctx"] = ctx
        result = self.fn(**kwargs)
        if result is SKIP:
            return False
        if slot is None:
            return True
        if result is None:
            return True  # written in place
        self._store(result, slot)
        return True

    def _store(self, result: Any, slot: Any) -> None:
        r = _to_torch(result)
        topic = self.output_topic
        if tuple(r.shape) != tuple(slot.shape) or r.dtype != slot.dtype:
            raise PluginDataError(
                f"{self.__name__} returned {list(r.shape)} {_dtype_name(r)} for output {topic!r}, "
                f"but the manifest declares {list(slot.shape)} {_dtype_name(slot)}"
            )
        if r.data_ptr() != slot.data_ptr():
            slot.copy_(r)


class _Plugin:
    SKIP = SKIP

    def on(
        self, topic: str, *, out: str | None = None, framework: str = "torch"
    ) -> Callable[[Callable[..., Any]], Handler]:
        """Handle frames from ``topic``; publish the result on ``out`` (if given)."""
        return lambda fn: Handler(fn, input_topic=topic, output_topic=out, framework=framework)

    def source(self, topic: str, *, framework: str = "torch") -> Callable[[Callable[..., Any]], Handler]:
        """Produce frames on ``topic``; called in a loop until the plugin is stopped."""
        return lambda fn: Handler(fn, input_topic=None, output_topic=topic, framework=framework)


plugin = _Plugin()

__all__ = ["SKIP", "FRAMEWORKS", "Handler", "PluginDataError", "plugin"]
