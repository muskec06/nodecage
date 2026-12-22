# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2026 muskec06
import multiprocessing as mp
import sys
import time
from multiprocessing.connection import Connection
from pathlib import Path

import pytest

from nodecage.bus import Bus, BusTimeout
from nodecage.pool import BufferPool, SlotState

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="needs AF_UNIX sockets (Linux target)")


N = 64


def _value(seq: int) -> int:
    return seq % 250 + 1  # never zero


def _write(pool: BufferPool, slot: int, seq: int) -> None:
    buf = pool.buffer(slot)
    buf[:] = bytes([_value(seq)]) * len(buf)
    del buf


def _counting_subscriber(run_dir: str, topic: str, out: Connection) -> None:
    errors = received = 0
    with Bus(run_dir).subscribe(topic) as sub:
        while (frame := sub.recv(timeout=30)) is not None:
            with frame:
                data = frame.bytes()
                if data[0] != _value(frame.seq) or data[-1] != _value(frame.seq):
                    errors += 1
                del data
                received += 1
    out.send((received, errors))


def test_one_to_three(tmp_path: Path) -> None:
    ctx = mp.get_context("spawn")
    bus = Bus(tmp_path)
    pipes, procs = [], []
    with BufferPool((4096,), "uint8", slots=3) as pool, bus.publisher("frames", pool) as pub:
        for _ in range(3):
            a, b = ctx.Pipe()
            p = ctx.Process(target=_counting_subscriber, args=(str(tmp_path), "frames", b), daemon=True)
            p.start()
            pipes.append(a)
            procs.append(p)
        pub.wait_subscribers(3)
        for _ in range(N):
            s = pub.acquire()
            _write(pool, s, pool._seq + 1)
            pub.publish(s)
        pub.flush()
        assert all(pool.state(i) in (SlotState.EMPTY, SlotState.FREE) for i in range(pool.slots))
    for a, p in zip(pipes, procs, strict=True):
        assert a.poll(30)
        assert a.recv() == (N, 0)
        p.join(10)


def test_slow_subscriber_blocks(tmp_path: Path) -> None:
    bus = Bus(tmp_path)
    with BufferPool((16,), "uint8", slots=2) as pool, bus.publisher("t", pool) as pub:
        with bus.subscribe("t") as sub:
            pub.wait_subscribers(1)
            for _ in range(2):
                pub.publish(pub.acquire())
            t0 = time.monotonic()
            with pytest.raises(BusTimeout):
                pub.acquire(timeout=0.2)
            assert time.monotonic() - t0 >= 0.2
            frame = sub.recv(timeout=5)
            assert frame is not None
            frame.ack()
            assert pub.acquire(timeout=5) == frame.desc.slot


def test_slow_subscriber_drop_oldest(tmp_path: Path) -> None:
    bus = Bus(tmp_path)
    with BufferPool((16,), "uint8", slots=2) as pool, bus.publisher("t", pool, policy="drop_oldest") as pub:
        with bus.subscribe("t") as sub:
            pub.wait_subscribers(1)
            for _ in range(6):
                s = pub.acquire(timeout=1)
                _write(pool, s, pool._seq + 1)
                pub.publish(s)
            assert pub.dropped == 4
            seqs = []
            for _ in range(2):
                frame = sub.recv(timeout=5)
                assert frame is not None and frame.valid()
                assert frame.bytes()[0] == _value(frame.seq)
                seqs.append(frame.seq)
                frame.ack()
            assert seqs == [5, 6]
            assert sub.skipped == 4
            pub.flush(timeout=5)


def test_frame_overwritten_while_held_is_invalid(tmp_path: Path) -> None:
    bus = Bus(tmp_path)
    with BufferPool((16,), "uint8", slots=1) as pool, bus.publisher("t", pool, policy="drop_oldest") as pub:
        with bus.subscribe("t") as sub:
            pub.wait_subscribers(1)
            pub.publish(pub.acquire())
            frame = sub.recv(timeout=5)
            assert frame is not None and frame.valid()
            pub.publish(pub.acquire())  # reclaims the slot the subscriber still holds
            assert not frame.valid()


def _dying_subscriber(run_dir: str, ready: Connection) -> None:
    sub = Bus(run_dir).subscribe("t")
    ready.send("ok")
    time.sleep(60)  # never acknowledges; gets killed
    sub.close()


def test_dead_subscriber_frees_slots(tmp_path: Path) -> None:
    ctx = mp.get_context("spawn")
    bus = Bus(tmp_path)
    a, b = ctx.Pipe()
    proc = ctx.Process(target=_dying_subscriber, args=(str(tmp_path), b), daemon=True)
    proc.start()
    try:
        with BufferPool((16,), "uint8", slots=2) as pool, bus.publisher("t", pool) as pub:
            assert a.poll(60) and a.recv() == "ok"
            pub.wait_subscribers(1)
            pub.publish(pub.acquire())
            pub.publish(pub.acquire())
            assert pool.state(0) is SlotState.PUBLISHED and pool.state(1) is SlotState.PUBLISHED
            proc.kill()
            proc.join(10)
            pub.flush(timeout=10)
            assert pub.subscribers == 0
            assert all(pool.state(i) is SlotState.FREE for i in range(2))
            pub.publish(pub.acquire(timeout=1))  # no subscriber: released at once
    finally:
        if proc.is_alive():
            proc.kill()


def test_publisher_close_ends_subscription(tmp_path: Path) -> None:
    bus = Bus(tmp_path)
    with BufferPool((16,), "uint8", slots=1) as pool:
        pub = bus.publisher("t", pool)
        sub = bus.subscribe("t")
        pub.wait_subscribers(1)
        pub.close()
        assert sub.recv(timeout=5) is None
        sub.close()
    assert not (tmp_path / "t" / "t.sock").exists()


def test_late_subscriber_gets_only_new_frames(tmp_path: Path) -> None:
    bus = Bus(tmp_path)
    with BufferPool((16,), "uint8", slots=2) as pool, bus.publisher("t", pool) as pub:
        pub.publish(pub.acquire())
        with bus.subscribe("t") as sub:
            pub.wait_subscribers(1)
            pub.publish(pub.acquire())
            frame = sub.recv(timeout=5)
            assert frame is not None and frame.seq == 2
            frame.ack()
            pub.flush(timeout=5)


def test_bad_topic(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        Bus(tmp_path).address("../etc")


@pytest.mark.parametrize("bad", [b"x", b"y" * 4096])
def test_malformed_ack_drops_only_that_subscriber(tmp_path: Path, bad: bytes) -> None:
    """A subscriber that sends anything but a 10-byte ack is dropped; the publisher keeps going."""
    from multiprocessing.connection import Client

    bus = Bus(tmp_path)
    pool = BufferPool((4,), "int64", 2, "shm")
    pub = bus.publisher("t", pool)
    try:
        good = bus.subscribe("t")
        evil = Client(bus.address("t"), family="AF_UNIX")
        deadline = time.monotonic() + 5
        while pub.subscribers < 2:
            assert time.monotonic() < deadline
            time.sleep(0.01)
        evil.recv()  # hello
        evil.send_bytes(bad)
        pub.poll_acks(1.0)
        assert pub.subscribers == 1
        slot = pub.acquire(timeout=5)
        _write(pool, slot, 1)
        pub.publish(slot, (4,), "int64")
        frame = good.recv(timeout=5)
        assert frame is not None
        frame.ack()
        good.close()
        evil.close()
    finally:
        pub.close()
        pool.close()
