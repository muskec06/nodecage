# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2026 muskec06
import dataclasses
import multiprocessing as mp
import os
from multiprocessing.connection import Connection
from pathlib import Path
from typing import Any

import pytest

from nodecage.descriptor import Descriptor
from nodecage.pool import (
    MEMFD,
    BufferPool,
    PoolError,
    PoolHandle,
    SlotState,
    SlotStateError,
    local_fds,
    recv_pool,
    send_pool,
)


def test_state_machine() -> None:
    with BufferPool((8,), "uint8", slots=2) as pool:
        a = pool.acquire()
        assert pool.state(a) is SlotState.WRITING
        with pytest.raises(SlotStateError):
            pool.acquire(a)  # double write
        with pytest.raises(SlotStateError):
            pool.release(a)  # not published yet
        d = pool.publish(a)
        assert pool.state(a) is SlotState.PUBLISHED and d.seq == 1
        with pytest.raises(SlotStateError):
            pool.acquire(a)  # in flight
        with pytest.raises(SlotStateError):
            pool.publish(a)
        b = pool.acquire()
        assert b != a
        with pytest.raises(SlotStateError):
            pool.acquire()  # no free slot
        pool.release(a)
        assert pool.state(a) is SlotState.FREE
        assert pool.acquire() == a
        assert pool.publish(a).seq == 2


def test_publish_shape_must_fit() -> None:
    with BufferPool((4, 4), "float32", slots=1) as pool:
        s = pool.acquire()
        with pytest.raises(PoolError):
            pool.publish(s, (5, 4))
        assert pool.publish(s, (2, 4)).shape == (2, 4)


def test_validate_rejects_foreign_descriptor() -> None:
    with BufferPool((4,), "uint8", slots=1) as pool:
        with pytest.raises(PoolError):
            pool.read(Descriptor(pool=pool.id ^ 1, slot=0, shape=(4,), dtype="uint8", seq=1))
        with pytest.raises(PoolError):
            pool.read(Descriptor(pool=pool.id, slot=1, shape=(4,), dtype="uint8", seq=1))
        with pytest.raises(PoolError):
            pool.read(Descriptor(pool=pool.id, slot=0, shape=(5,), dtype="uint8", seq=1))


def _reader(conn: Connection) -> None:
    pool = recv_pool(conn)
    try:
        with pytest.raises(PoolError):
            pool.acquire()
        conn.send("ready")
        while (raw := conn.recv()) is not None:
            d = Descriptor.decode(raw)
            data = pool.read(d)
            conn.send((d.seq, data[0], data[-1], len(data)))
            del data
    finally:
        pool.close()


def test_two_processes_stdlib() -> None:
    ctx = mp.get_context("spawn")
    parent, child = ctx.Pipe()
    proc = ctx.Process(target=_reader, args=(child,), daemon=True)
    proc.start()
    try:
        with BufferPool((1024,), "uint8", slots=3) as pool:
            send_pool(parent, pool)
            assert parent.poll(60) and parent.recv() == "ready"
            for i in range(10):
                value = i % 250 + 1  # never zero: an all-zero buffer must fail
                s = pool.acquire()
                buf = pool.buffer(s)
                buf[:] = bytes([value]) * len(buf)
                del buf
                d = pool.publish(s)
                parent.send(d.encode())
                assert parent.poll(30)
                assert parent.recv() == (d.seq, value, value, 1024)
                pool.release(s)
            parent.send(None)
        proc.join(30)
        assert proc.exitcode == 0
    finally:
        if proc.is_alive():
            proc.kill()


def _torch_reader(conn: Connection) -> None:
    pool = recv_pool(conn)
    try:
        while (raw := conn.recv()) is not None:
            t = pool.view(Descriptor.decode(raw))
            conn.send((tuple(t.shape), float(t.sum()), float(t.min())))
            del t
    finally:
        pool.close()


def _roundtrip_torch(backend: str) -> None:
    torch = pytest.importorskip("torch")
    ctx = mp.get_context("spawn")
    parent, child = ctx.Pipe()
    proc = ctx.Process(target=_torch_reader, args=(child,), daemon=True)
    proc.start()
    try:
        with BufferPool((3, 16, 16), "float32", slots=2, backend=backend) as pool:
            handle = pool.export()
            assert isinstance(handle, PoolHandle)
            send_pool(parent, pool)
            for i in range(6):
                v = float(i + 1)
                s = pool.acquire()
                pool.tensor(s).fill_(v)
                if backend == "cuda":
                    torch.cuda.synchronize()
                parent.send(pool.publish(s).encode())
                assert parent.poll(60)
                assert parent.recv() == ((3, 16, 16), v * 3 * 16 * 16, v)
                pool.release(s)
            parent.send(None)
            proc.join(60)
            assert proc.exitcode == 0
    finally:
        if proc.is_alive():
            proc.kill()


def test_two_processes_torch_shm() -> None:
    _roundtrip_torch("shm")


@pytest.mark.gpu
def test_two_processes_torch_cuda() -> None:
    _roundtrip_torch("cuda")


@pytest.mark.skipif(not MEMFD, reason="memfd pools are Linux-only")
def test_memfd_pool_is_sealed_and_nameless() -> None:
    """Pools are not in /dev/shm (no name to open them by) and cannot be resized: a peer that
    truncated a pool the host reads would kill the host with SIGBUS."""
    before = set(os.listdir("/dev/shm"))
    with BufferPool((1024,), "uint8", slots=2) as pool:
        assert set(os.listdir("/dev/shm")) == before
        (fd,) = pool.export_fds()
        for size in (0, 4096 * 1024):
            with pytest.raises(PermissionError):
                os.ftruncate(fd, size)


@pytest.mark.skipif(not MEMFD, reason="memfd pools are Linux-only")
def test_attach_refuses_unsealed_or_foreign_descriptors(tmp_path: Path) -> None:
    with BufferPool((1024,), "uint8", slots=2) as pool:
        handle = pool.export()
        unsealed = os.memfd_create("x")
        os.ftruncate(unsealed, 4096)
        plain = os.open(tmp_path / "f", os.O_RDWR | os.O_CREAT)
        os.ftruncate(plain, 4096)
        for fd in (unsealed, plain):
            with pytest.raises(PoolError):
                BufferPool.attach(handle, [fd])
            with pytest.raises(OSError):
                os.fstat(fd)  # the descriptor was taken over and closed
        small = BufferPool((16,), "uint8", slots=1)
        with pytest.raises(PoolError, match="smaller"):
            BufferPool.attach(handle, local_fds(small))
        small.close()
        with pytest.raises(PoolError, match="missing"):
            BufferPool.attach(handle, [])


@pytest.mark.skipif(not MEMFD, reason="memfd pools are Linux-only")
def test_named_shm_handle_is_refused_where_memfd_exists() -> None:
    # a plugin could truncate a /dev/shm file it named and SIGBUS the reader; only sealed memfds
    with BufferPool((1024,), "uint8", slots=2) as pool:
        named = dataclasses.replace(pool.export(), ref="nc_1234abcd_00ff00")
        with pytest.raises(PoolError, match="memfd"):
            BufferPool.attach(named, [])


def test_cuda_handle_is_checked_before_rebuild() -> None:
    torch = pytest.importorskip("torch")

    from nodecage.pool import _attach_cuda

    with pytest.raises(PoolError, match="bad cuda"):
        _attach_cuda((print, ("x",)), (2, 4), torch.float32)
    f: list[Any] = [[2, 4], [4, 1], 0, "float32", 0, b"h", 16, 0, b"r", 0, None, False]
    with pytest.raises(PoolError, match="does not match"):  # 16 bytes claimed, 32 needed
        _attach_cuda(("cuda", tuple(f)), (2, 4), torch.float32)
    f[6], f[1] = 32, [1, 2]
    with pytest.raises(PoolError, match="does not match"):  # not contiguous
        _attach_cuda(("cuda", tuple(f)), (2, 4), torch.float32)
    f[1], f[3] = [4, 1], "float16"
    with pytest.raises(PoolError, match="does not match"):  # wrong dtype
        _attach_cuda(("cuda", tuple(f)), (2, 4), torch.float32)
    f[3], f[5] = "float32", "h"
    with pytest.raises(PoolError, match="does not match"):  # handle is not bytes
        _attach_cuda(("cuda", tuple(f)), (2, 4), torch.float32)


def _forged_cuda_reader(conn: Connection) -> None:
    import dataclasses

    handle = conn.recv()
    kind, f = handle.ref
    f = list(f)
    big = f[6] + (64 << 20)  # claims 64 MB more than the allocation holds
    f[0], f[1], f[6] = [1, big], [big, 1], big
    forged = dataclasses.replace(handle, shape=(big,), slots=1, ref=(kind, tuple(f)))
    try:
        BufferPool.attach(forged)
        conn.send("attached")
    except PoolError as exc:
        conn.send(f"refused: {exc}")
    try:
        ok = BufferPool.attach(handle)  # the genuine handle still works
        conn.send("genuine ok" if ok.slots == handle.slots else "genuine wrong")
        ok.close()
    except Exception as exc:  # noqa: BLE001
        conn.send(f"genuine failed: {exc!r}")


@pytest.mark.gpu
def test_forged_cuda_handle_larger_than_its_allocation_is_refused() -> None:
    pytest.importorskip("torch")
    ctx = mp.get_context("spawn")
    parent, child = ctx.Pipe()
    proc = ctx.Process(target=_forged_cuda_reader, args=(child,), daemon=True)
    proc.start()
    try:
        with BufferPool.flexible(32 << 20, 1, backend="cuda") as pool:  # 32 MB: its own allocation
            parent.send(pool.export())
            assert parent.poll(120)
            first = parent.recv()
            assert first.startswith("refused") and "more memory" in first, first
            assert parent.poll(60)
            assert parent.recv() == "genuine ok"
            proc.join(60)
    finally:
        if proc.is_alive():
            proc.kill()
