# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2026 muskec06
"""Control messages from a plugin are unpickled without running anything else."""

from __future__ import annotations

import os
import pickle

import pytest

from nodecage import wire
from nodecage.pool import BufferPool, PoolHandle


class _Exploit:
    def __reduce__(self):  # what a malicious plugin would send
        return (os.system, ("echo pwned",))


def test_refuses_arbitrary_callables() -> None:
    with pytest.raises(wire.WireError):
        wire.loads(pickle.dumps(_Exploit()))
    with pytest.raises(wire.WireError):
        wire.loads(pickle.dumps({"pool": PoolHandle(1, (4,), "uint8", 2, "cuda", (eval, ("1",)))}))
    with pytest.raises(wire.WireError):
        wire.loads(b"\x80\x05garbage")
    with pytest.raises(wire.WireError):
        wire.loads(b"x" * (wire.MAX_CONTROL + 1))


def test_accepts_what_nodecage_sends() -> None:
    pool = BufferPool((16,), "float32", slots=2)
    try:
        msg = {"topic": "t", "pool": pool.export(), "gen": "ncg_0000_ab"}
        assert wire.loads(pickle.dumps(msg)) == msg
        assert wire.loads(pickle.dumps(("hello", "plugin", 512))) == ("hello", "plugin", 512)
    finally:
        pool.close()


def test_cuda_ipc_handle_is_plain_data() -> None:
    fields = ([2, 3], [3, 1], 0, "float16", 0, b"h", 12, 0, b"r", 0, b"e", True)
    handle = PoolHandle(7, (2, 3), "float16", 2, "cuda", ("cuda", fields))
    assert wire.loads(pickle.dumps(handle)) == handle
    torch = pytest.importorskip("torch")
    from torch.multiprocessing.reductions import rebuild_cuda_tensor

    for obj in (rebuild_cuda_tensor, torch.device("cuda", 0), torch.float16, torch.Size([2])):
        with pytest.raises(wire.WireError):  # nothing torch-side is callable while unpickling
            wire.loads(pickle.dumps(obj))


def test_shm_names_are_nodecage_blocks_only() -> None:
    assert wire.shm_name("nc_1234abcd_00ff00") == "nc_1234abcd_00ff00"
    for bad in ("psm_1234", "../etc", "nc_/x", 5):
        with pytest.raises(wire.WireError):
            wire.shm_name(bad)
