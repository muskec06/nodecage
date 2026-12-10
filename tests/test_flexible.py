# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2026 muskec06
"""Variable shapes and dtypes: flexible pools, and growing them over the bus."""

import multiprocessing as mp
import sys
from pathlib import Path

import pytest

from nodecage.bus import Bus, BusError
from nodecage.pool import ALIGN, BufferPool, PoolError, local_fds

torch = pytest.importorskip("torch")
needs_unix = pytest.mark.skipif(sys.platform == "win32", reason="needs AF_UNIX sockets (Linux target)")


def test_flexible_pool_any_shape_and_dtype() -> None:
    with BufferPool.flexible(1000, slots=2) as pool:
        assert pool.capacity == 1024 and pool.capacity % ALIGN == 0
        reader = BufferPool.attach(pool.export(), local_fds(pool))
        cases = [((2, 4, 6, 3), "float32"), ((5, 7), "float16"), ((1000,), "uint8"), ((3,), "int64")]
        for i, (shape, dtype) in enumerate(cases):
            slot = pool.acquire()
            t = pool.tensor(slot, shape, dtype)
            t.copy_(torch.arange(t.numel()).reshape(shape).to(t.dtype) + 1)
            desc = pool.publish(slot, shape, dtype)
            got = reader.view(desc)
            assert tuple(got.shape) == shape and str(got.dtype) == f"torch.{dtype}"
            assert torch.equal(got, t), i
            pool.release(slot)
        reader.close()


def test_flexible_pool_rejects_what_does_not_fit() -> None:
    with BufferPool.flexible(256, slots=1) as pool:
        assert pool.fits((64,), "float32") and not pool.fits((65,), "float32")
        slot = pool.acquire()
        with pytest.raises(PoolError, match="does not fit"):
            pool.tensor(slot, (65,), "float32")
        with pytest.raises(PoolError, match="needs 260 bytes"):
            pool.publish(slot, (65,), "float32")


def test_typed_pool_keeps_its_dtype() -> None:
    with BufferPool((4, 4), "float32", slots=1) as pool:
        slot = pool.acquire()
        assert not pool.fits((4,), "float16")
        with pytest.raises(PoolError, match="flexible"):
            pool.publish(slot, (4,), "float16")
        pool.publish(slot, (2, 4))  # smaller shape, same dtype: fine


def _reader(address: str, n: int, q) -> None:  # type: ignore[no-untyped-def]
    from nodecage.bus import Subscription

    with Subscription.connect(address) as sub:
        q.put("ready")
        for _ in range(n):
            f = sub.recv(timeout=30)
            assert f is not None
            t = f.tensor()
            ok = bool((t == f.seq % 200 + 1).all()) and f.valid()
            q.put((tuple(t.shape), str(t.dtype), ok, sub.pool.capacity))
            f.ack()
        q.put(("switches", sub.pool_switches))


@needs_unix
def test_publisher_grows_pool_for_subscribers(tmp_path: Path) -> None:
    bus = Bus(tmp_path)
    pool = BufferPool.flexible(256, slots=2)
    pub = bus.publisher("t", pool)
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    shapes = [
        ((8, 8), "float32"),
        ((4,), "float16"),
        ((64, 64), "float32"),
        ((2, 3, 5), "int32"),
        ((256, 256), "uint8"),
    ]
    proc = ctx.Process(target=_reader, args=(pub.address, len(shapes), q))
    proc.start()
    try:
        assert q.get(timeout=30) == "ready"
        pub.wait_subscribers(1)
        for shape, dtype in shapes:
            nbytes = int(torch.empty(shape, dtype=getattr(torch, dtype)).nbytes)
            pub.ensure_capacity(nbytes)
            slot = pub.acquire()
            seq = pub.pool._seq + 1
            pub.pool.tensor(slot, shape, dtype).fill_(seq % 200 + 1)
            pub.publish(slot, shape, dtype)
        got = [q.get(timeout=30) for _ in shapes]
        assert [(s, d.removeprefix("torch.")) for s, d, _, _ in got] == [(s, d) for s, d in shapes]
        assert all(ok for _, _, ok, _ in got)
        assert got[-1][3] >= 256 * 256
        assert pub.grows == 2  # 256 -> 16384 (64x64 f32), then -> 65536 (256x256 u8)
        assert q.get(timeout=30) == ("switches", 2)
    finally:
        proc.join(30)
        pub.close()
        pub.pool.close()
    assert proc.exitcode == 0


@needs_unix
def test_grow_refuses_typed_pool_and_held_slots(tmp_path: Path) -> None:
    bus = Bus(tmp_path)
    with BufferPool((4,), "float32", slots=1) as typed:
        pub = bus.publisher("typed", typed)
        with pytest.raises(BusError, match="flexible"):
            pub.ensure_capacity(10_000)
        pub.close()
    flex = BufferPool.flexible(256, slots=1)
    pub = bus.publisher("flex", flex)
    pub.acquire()
    with pytest.raises(BusError, match="acquired"):
        pub.grow(1024)
    pub.close()
    flex.close()
