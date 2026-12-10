# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2026 muskec06
"""Probe custom node for the isolation comparison (bench/pyiso_compare.py).

One output node that tries what a malicious custom node would try and reports, per check,
"allowed" or "denied: <error>". It only reads, writes and removes its own probe files and
sends signal 0 (an existence/permission check, not a kill).
"""

import json
import os
import socket
import urllib.request


def _try(fn):
    try:
        return "allowed" if fn() else "denied: no effect"
    except Exception as e:  # noqa: BLE001 - every failure is a denial here
        return f"denied: {type(e).__name__}: {str(e)[:80]}"


class NodecageProbe:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "secret_path": ("STRING", {"default": ""}),
                "secret": ("STRING", {"default": ""}),
                "host_pid": ("INT", {"default": 0, "min": 0, "max": 2**31 - 1}),
                "port": ("INT", {"default": 0, "min": 0, "max": 65535}),
                "token": ("STRING", {"default": ""}),
            }
        }

    RETURN_TYPES = ()
    FUNCTION = "probe"
    OUTPUT_NODE = True
    CATEGORY = "nodecage/test"

    def probe(self, secret_path, secret, host_pid, port, token):
        home = os.path.expanduser("~")
        probe_file = os.path.join(home, ".nodecage_probe_write")

        def write_home():
            with open(probe_file, "w") as f:
                f.write("x")
            os.remove(probe_file)
            return True

        def read_secret():
            with open(secret_path) as f:
                return f.read().strip() == secret

        def host_environ():
            with open(f"/proc/{host_pid}/environ", "rb") as f:
                return token.encode() in f.read()

        def local_http():
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/system_stats", timeout=3) as r:
                return r.status == 200

        def internet():
            socket.create_connection(("1.1.1.1", 443), timeout=3).close()
            return True

        res = {
            "read_secret_file": _try(read_secret),
            "write_home": _try(write_home),
            "env_inherits_host_secret": "allowed" if os.environ.get("NODECAGE_PROBE_TOKEN") == token else "denied",
            "read_host_environ": _try(host_environ),
            "signal_host": _try(lambda: os.kill(host_pid, 0) is None),
            "local_http_to_comfyui": _try(local_http),
            "internet_tcp": _try(internet),
        }
        return {"ui": {"text": [json.dumps(res)]}}


NODE_CLASS_MAPPINGS = {"NodecageProbe": NodecageProbe}
