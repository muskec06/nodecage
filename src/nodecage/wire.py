# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2026 muskec06
"""Reading pickled control messages from a peer that may not be trusted.

A plugin is a separate, sandboxed process; if the host unpickled what it sends with plain
``pickle.loads``, a malicious plugin could run code in the host. Control messages (pool
handles, bus handshakes, broker requests) are plain tuples, dicts, strings and numbers plus a
few known types, so ``loads`` resolves only ``PoolHandle``; a CUDA IPC handle is sent as plain
data, so no callable (not even torch's rebuild function) is reachable while unpickling. Anything
else raises ``WireError``.
"""

from __future__ import annotations

import io
import pickle
from multiprocessing.connection import Connection
from typing import Any

MAX_CONTROL = 1 << 20  # control messages are small; a larger one is refused before unpickling

_ALLOWED = {("nodecage.pool", "PoolHandle")}  # a CUDA handle travels as plain data (pool._export_cuda)


class WireError(Exception):
    """A peer sent a control message this process will not unpickle."""


class _Unpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str) -> Any:
        if (module, name) in _ALLOWED:
            return super().find_class(module, name)
        raise WireError(f"refused to unpickle {module}.{name}")


def loads(data: bytes) -> Any:
    if len(data) > MAX_CONTROL:
        raise WireError(f"control message of {len(data)} bytes")
    try:
        return _Unpickler(io.BytesIO(data)).load()
    except WireError:
        raise
    except Exception as exc:
        raise WireError(f"bad control message: {exc}") from None


def recv(conn: Connection) -> Any:
    """``conn.recv()`` without trusting the sender."""
    return loads(conn.recv_bytes(MAX_CONTROL))


def shm_name(name: Any, prefixes: tuple[str, ...] = ("nc_", "ncg_")) -> str:
    """A shared-memory block name received from a peer: only nodecage's own blocks."""
    if not isinstance(name, str) or not name.startswith(prefixes) or "/" in name or len(name) > 64:
        raise WireError(f"not a nodecage shared memory name: {name!r}")
    return name
