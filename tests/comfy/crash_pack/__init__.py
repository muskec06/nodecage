# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2026 muskec06
"""A tiny custom node pack for adapter tests: echo, crash, a model-object node, IS_CHANGED, VALIDATE_INPUTS."""

import os


class NodecageEcho:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {"image": ("IMAGE",), "gain": ("FLOAT", {"default": 1.0})},
            "hidden": {"unique_id": "UNIQUE_ID", "dynprompt": "DYNPROMPT"},
        }

    RETURN_TYPES = ("IMAGE", "INT")
    RETURN_NAMES = ("image", "pid")
    FUNCTION = "go"
    CATEGORY = "nodecage/test"

    def go(self, image, gain, unique_id=None, dynprompt=None):
        assert dynprompt is None  # an object in-process; never sent to a worker
        return (image * gain, os.getpid())

    @classmethod
    def IS_CHANGED(cls, image, gain, **kw):
        return f"gain={gain}"

    @classmethod
    def VALIDATE_INPUTS(cls, gain):
        return True if gain >= 0 else "gain must be >= 0"


class NodecageCrash:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"code": ("INT", {"default": 3})}}

    RETURN_TYPES = ("INT",)
    FUNCTION = "go"
    CATEGORY = "nodecage/test"

    def go(self, code):
        os._exit(code)


class NodecageNeedsModel:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"model": ("MODEL",)}}

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "go"

    def go(self, model):
        return (model,)


NODE_CLASS_MAPPINGS = {
    "NodecageEcho": NodecageEcho,
    "NodecageCrash": NodecageCrash,
    "NodecageNeedsModel": NodecageNeedsModel,
}
