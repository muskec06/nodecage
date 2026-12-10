# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2026 muskec06
"""Request/response with structured values: nesting, errors, crashes, pool growth."""

import math
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import pytest

from nodecage import rpc

torch = pytest.importorskip("torch")
pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="needs AF_UNIX sockets (Linux target)")


def test_flatten_roundtrip_keeps_structure() -> None:
    t1, t2 = torch.ones(2), torch.zeros(3)
    value = {
        "samples": t1,
        "cond": [[t2, {"pooled_output": t1, "strength": 0.5}]],
        "pair": (1, "a", None, True),
        "nan": math.nan,
        "$weird": {"$t": 7},  # user keys that look like our markers
    }
    skel, tensors = rpc.flatten(value)
    assert len(tensors) == 3
    back = rpc.unflatten(skel, tensors)
    assert back["pair"] == (1, "a", None, True) and isinstance(back["pair"], tuple)
    assert back["cond"][0][1]["pooled_output"] is t1 and back["cond"][0][0] is t2
    assert math.isnan(back["nan"])
    assert back["$weird"] == {"$t": 7}


@pytest.mark.parametrize("bad", [object(), {1: "x"}, b"bytes", {1, 2}])
def test_flatten_rejects_unsupported(bad) -> None:  # type: ignore[no-untyped-def]
    with pytest.raises(rpc.RpcError):
        rpc.flatten(bad)


# ---------------------------------------------------------------- server process


def handler(value):  # type: ignore[no-untyped-def]
    op = value["op"]
    if op == "echo":
        return value["x"]
    if op == "latent":  # ComfyUI LATENT in, LATENT + extra out
        s = value["latent"]["samples"]
        return ({"samples": s * 2, "batch_index": [0, 1]}, s.shape[0])
    if op == "big":
        return torch.full(tuple(value["shape"]), 3.0)
    if op == "fail":
        raise ValueError("bad input")
    if op == "crash":
        os._exit(7)
    if op == "sleep":
        time.sleep(value["s"])
        return None
    raise KeyError(op)


def serve(address: str) -> None:
    from multiprocessing.connection import Listener

    rpc.Server(Listener(address, family="AF_UNIX"), handler).serve_forever()


@pytest.fixture
def server(tmp_path: Path):  # type: ignore[no-untyped-def]
    address = str(tmp_path / "rpc.sock")
    proc = mp.get_context("spawn").Process(target=serve, args=(address,), daemon=True)
    proc.start()
    client = rpc.Client.connect(address, timeout=30)
    yield client, proc
    client.close()
    proc.kill()
    proc.join(10)


def test_call_with_nested_tensors(server) -> None:  # type: ignore[no-untyped-def]
    client, _ = server
    lat = {"samples": torch.arange(2 * 4 * 8 * 8, dtype=torch.float32).reshape(2, 4, 8, 8)}
    with client.call({"op": "latent", "latent": lat}) as reply:
        out, n = reply.value
        assert n == 2 and out["batch_index"] == [0, 1]
        assert torch.equal(out["samples"], lat["samples"] * 2)
    v = client.call({"op": "echo", "x": {"s": "ü", "f": 1.5, "t": (torch.ones(3, dtype=torch.float16),)}}, copy=True)
    assert v.value["s"] == "ü" and v.value["f"] == 1.5 and v.value["t"][0].dtype == torch.float16


def test_empty_and_odd_tensors(server) -> None:  # type: ignore[no-untyped-def]
    client, _ = server
    x = [torch.empty(0, 3), torch.tensor(5), torch.arange(10)[::2], torch.ones(3, dtype=torch.bool)]
    with client.call({"op": "echo", "x": x}) as reply:
        e, scalar, strided, b = reply.value
        assert e.shape == (0, 3) and scalar.item() == 5 and strided.tolist() == [0, 2, 4, 6, 8] and b.all()


def test_remote_exception_is_reported(server) -> None:  # type: ignore[no-untyped-def]
    client, _ = server
    with pytest.raises(rpc.RemoteError, match="ValueError: bad input") as info:
        client.call({"op": "fail"})
    assert "handler" in info.value.remote_traceback
    assert client.call({"op": "echo", "x": 1}).value == 1  # the server keeps going


def test_server_crash_fails_the_pending_call_fast(server) -> None:  # type: ignore[no-untyped-def]
    client, proc = server
    t0 = time.monotonic()
    with pytest.raises(rpc.RpcClosed):
        client.call({"op": "crash"}, timeout=30)
    assert time.monotonic() - t0 < 5
    proc.join(10)
    assert proc.exitcode == 7
    with pytest.raises(rpc.RpcClosed):
        client.call({"op": "echo", "x": 1})


def test_call_to_a_server_killed_between_calls_is_rpc_closed(server) -> None:  # type: ignore[no-untyped-def]
    """The peer died while idle: sending fails with EPIPE. That must read as RpcClosed (so callers
    reconnect) and must not keep the call's slot busy (a reused client used to leak one per call,
    doubling the pool each time until ENOMEM)."""
    client, proc = server
    assert client.call({"op": "echo", "x": torch.ones(1000)}, copy=True).value.sum() == 1000
    proc.kill()
    proc.join(10)
    for _ in range(3):
        with pytest.raises(rpc.RpcClosed):
            client.call({"op": "echo", "x": torch.ones(1000)})
    assert client._ep.outbox.in_use() == 0
    assert client.pools_added == 1


def test_timeout(server) -> None:  # type: ignore[no-untyped-def]
    client, _ = server
    with pytest.raises(rpc.RpcTimeout):
        client.call({"op": "sleep", "s": 2}, timeout=0.3)


def test_late_reply_after_timeout_is_skipped(server) -> None:  # type: ignore[no-untyped-def]
    client, _ = server
    with pytest.raises(rpc.RpcTimeout):
        client.call({"op": "sleep", "s": 0.5}, timeout=0.1)
    with client.call({"op": "echo", "x": torch.ones(8)}, timeout=10) as r:  # the late reply comes first
        assert float(r.value.sum()) == 8
    assert client.call({"op": "echo", "x": 3}).value == 3


def test_inbox_refuses_reused_pool_ids_and_too_many_pools() -> None:
    from nodecage.pool import BufferPool, PoolError, local_fds

    inbox = rpc._Inbox()
    pools = [BufferPool.flexible(256, 1) for _ in range(rpc._Inbox.MAX_POOLS + 2)]
    try:
        inbox.add(pools[0].export(), local_fds(pools[0]))
        inbox.retire(pools[0].id)
        with pytest.raises(PoolError, match="reused"):
            inbox.add(pools[0].export(), local_fds(pools[0]))
        for p in pools[1:-1]:
            inbox.add(p.export(), local_fds(p))
        n = len(os.listdir("/proc/self/fd")) if sys.platform == "linux" else 0
        with pytest.raises(PoolError, match="too many"):
            inbox.add(pools[-1].export(), local_fds(pools[-1]))
        if sys.platform == "linux":
            assert len(os.listdir("/proc/self/fd")) <= n  # refused descriptors are closed
    finally:
        inbox.close()
        for p in pools:
            p.close()


def test_kept_results_add_pools_released_ones_retire(server) -> None:  # type: ignore[no-untyped-def]
    client, _ = server
    kept = [client.call({"op": "big", "shape": [64, 64]}) for _ in range(6)]  # more than one pool's slots
    assert all(float(r.value.sum()) == 3.0 * 64 * 64 for r in kept)
    for r in kept:
        r.release()
    big = client.call({"op": "big", "shape": [512, 512]}, copy=True)  # needs a larger pool
    assert big.value.shape == (512, 512) and float(big.value[0, 0]) == 3.0
    # request side: growing inputs add pools on the client too
    for n in (100, 100_000, 1_000_000):
        with client.call({"op": "echo", "x": torch.ones(n)}) as r:
            assert float(r.value.sum()) == n
    assert client.pools_added >= 2


def test_metadata_limit(server) -> None:  # type: ignore[no-untyped-def]
    client, _ = server
    with pytest.raises(rpc.RpcError, match="metadata"):
        client.call({"op": "echo", "x": "x" * (rpc.MAX_META + 10)})
    assert client.call({"op": "echo", "x": 2}).value == 2


def test_bad_reference_is_rejected() -> None:
    inbox = rpc._Inbox()
    with pytest.raises(rpc.RpcError, match="unknown pool"):
        inbox.resolve([{"pool": 1, "slot": 0, "offset": 0, "shape": [1], "dtype": "float32"}])
    from nodecage.pool import BufferPool, local_fds

    with BufferPool.flexible(1024, 1) as pool:
        inbox.add(pool.export(), local_fds(pool))
        for bad in (
            {"offset": 1024},  # past the end
            {"offset": 8},  # unaligned
            {"shape": [-1]},
            {"dtype": "complex64"},
            {"slot": 3},
        ):
            ref = {"pool": pool.id, "slot": 0, "offset": 0, "shape": [4], "dtype": "float32", **bad}
            with pytest.raises(rpc.RpcError):
                inbox.resolve([ref])
        inbox.close()


def test_cpu_copies_bypass_the_thread_pool_and_stay_exact() -> None:
    """rpc._memcpy: contiguous CPU tensors are copied with one memcpy; the rest falls back to torch."""
    src = torch.arange(1 << 16, dtype=torch.float32).reshape(256, 256)
    dst = torch.empty_like(src)
    assert rpc._memcpy(dst, src) and torch.equal(dst, src)
    assert not rpc._memcpy(torch.empty(128, 256), src[::2])  # strided: torch copy instead
    assert not rpc._memcpy(torch.empty(256, 256, dtype=torch.float64), src)  # dtype change
    v = rpc._clone_tensors({"a": src, "b": src.t(), "c": torch.ones(3, dtype=torch.bool)})
    assert torch.equal(v["a"], src) and torch.equal(v["b"], src.t()) and v["c"].all()
    assert v["a"].data_ptr() != src.data_ptr()
