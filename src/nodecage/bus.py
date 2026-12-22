# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2026 muskec06
"""Topic based publish/subscribe for frames held in a BufferPool.

Plugins do not know each other: they share only a run directory and a topic
name. A topic has one publisher (the pool owner) and any number of
subscribers. Per frame, only the descriptor bytes travel over a Unix socket
(``multiprocessing.connection``); the pool itself is handed over once, when a
subscriber connects.

A slot becomes writable again when every subscriber that received it has
acknowledged it, or when its subscriber disconnects (no slot leaks when a
subscriber dies). When all slots are in flight the publisher either blocks
(``policy="block"``) or reclaims the oldest in-flight frame
(``policy="drop_oldest"``). A per-slot generation counter in shared memory lets
subscribers skip frames that were reclaimed before they read them and check
afterwards whether a frame was overwritten while they read it.

A flexible pool can grow (``Publisher.ensure_capacity``): once nothing is in
flight the publisher makes a larger pool and sends its handle to every
subscriber, which switches to it before the next descriptor. Growing costs one
allocation and one attach per subscriber; frames themselves stay copy-free.
"""

from __future__ import annotations

import os
import re
import struct
import tempfile
import threading
import time
from multiprocessing.connection import Connection, wait
from pathlib import Path
from typing import Any

from . import connector, wire
from .descriptor import MAGIC as DESCRIPTOR_MAGIC
from .descriptor import SIZE as DESCRIPTOR_SIZE
from .descriptor import Descriptor
from .pool import (
    BufferPool,
    PoolError,
    SlotState,
    block_fds,
    block_ref,
    handle_fds,
    new_block,
    open_block,
    recv_fds,
    ref_fds,
    send_fds,
)

POLICIES = ("block", "drop_oldest")
_TOPIC = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")
_ACK = struct.Struct("<HQ")  # slot, seq
MAX_ACKS_PER_POLL = 4096
_GEN = struct.Struct("<Q")


class BusError(RuntimeError):
    pass


class BusTimeout(BusError, TimeoutError):
    pass


def _deadline(timeout: float | None) -> float | None:
    return None if timeout is None else time.monotonic() + timeout


def _remaining(deadline: float | None) -> float | None:
    return None if deadline is None else max(0.0, deadline - time.monotonic())


class Bus:
    """A run directory in which topics live as Unix sockets."""

    def __init__(self, run_dir: str | os.PathLike[str] | None = None) -> None:
        if run_dir is None:
            run_dir = tempfile.mkdtemp(prefix="nodecage-")
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(mode=0o700, parents=True, exist_ok=True)

    def address(self, topic: str) -> str:
        if not _TOPIC.match(topic):
            raise ValueError(f"bad topic name {topic!r} (letters, digits, _ . -; at most 64)")
        # in their own folder: a topic named "x.rpc" or "broker" must not be another plugin's
        # service socket or the VRAM broker (the host would hand that address to the publisher)
        topics = self.run_dir / "t"
        try:
            topics.mkdir(mode=0o700, exist_ok=True)
        except OSError:
            pass  # a sandboxed plugin: the host made it
        path = str(topics / f"{topic}.sock")
        if len(path.encode()) > 100:  # sun_path limit: 108 on Linux, 104 on macOS
            raise ValueError(f"socket path too long ({len(path)} bytes): use a shorter run_dir")
        return path

    def publisher(self, topic: str, pool: BufferPool, *, policy: str = "block") -> Publisher:
        return Publisher(self.address(topic), topic, pool, policy=policy)

    def subscribe(self, topic: str, *, timeout: float | None = 30.0) -> Subscription:
        return Subscription.connect(self.address(topic), timeout=timeout)


class _Sub:
    __slots__ = ("conn", "sid")

    def __init__(self, sid: int, conn: Connection) -> None:
        self.sid = sid
        self.conn = conn


class Publisher:
    def __init__(self, address: str, topic: str, pool: BufferPool, *, policy: str = "block") -> None:
        if policy not in POLICIES:
            raise ValueError(f"policy must be one of {POLICIES}, got {policy!r}")
        if not pool.owner:
            raise BusError("only the pool owner can publish")
        self.topic = topic
        self.pool = pool
        self.policy = policy
        self.dropped = 0
        self.grows = 0
        self._handle = pool.export()
        self._gen = new_block(_GEN.size * pool.slots, f"ncg_{pool.id:08x}_")
        gen_buf = self._gen.buf
        assert gen_buf is not None
        self._gen_buf: memoryview = gen_buf
        self._gen_buf[:] = bytes(len(self._gen_buf))
        self._subs: dict[int, _Sub] = {}
        self._pending: dict[int, tuple[int, set[int]]] = {}  # slot -> (seq, subscriber ids)
        self._lock = threading.Lock()
        self._joined = threading.Condition(self._lock)
        self._next_sid = 0
        self._closed = False
        self._listener = connector.listen(address)  # by the host for a sandboxed plugin
        self.address = address
        self._accept_thread = threading.Thread(target=self._accept_loop, name=f"nodecage-accept-{topic}", daemon=True)
        self._accept_thread.start()

    # ---------------------------------------------------------------- joining

    def _accept_loop(self) -> None:
        while True:
            try:
                conn = self._listener.accept()
            except OSError:
                return
            if self._closed:
                conn.close()
                return
            with self._lock:  # under the lock: a pool swap cannot slip between hello and registration
                try:
                    conn.send({"topic": self.topic, "pool": self._handle, "gen": block_ref(self._gen)})
                    send_fds(conn, self.pool.export_fds() + block_fds(self._gen))
                except OSError:
                    conn.close()
                    continue
                sid = self._next_sid
                self._next_sid += 1
                self._subs[sid] = _Sub(sid, conn)
                self._joined.notify_all()

    @property
    def subscribers(self) -> int:
        with self._lock:
            return len(self._subs)

    @property
    def in_flight(self) -> int:
        """Published frames still waiting for acknowledgements."""
        return len(self._pending)

    def wait_subscribers(self, n: int, timeout: float | None = 30.0) -> None:
        with self._joined:
            if not self._joined.wait_for(lambda: len(self._subs) >= n, timeout):
                raise BusTimeout(f"{self.topic}: {len(self._subs)}/{n} subscribers after {timeout} s")

    # -------------------------------------------------------------- frames

    def acquire(self, timeout: float | None = 30.0) -> int:
        """Return a slot to write into, applying the topic's back-pressure policy."""
        deadline = _deadline(timeout)
        self.poll_acks(0)
        while True:
            slot = self._free_slot()
            if slot is not None:
                break
            if self.policy == "drop_oldest":
                self._drop_oldest()
                continue
            if not self._pending:
                raise BusError("no free slot and nothing in flight (slots held by the caller?)")
            rem = _remaining(deadline)
            if rem == 0:
                raise BusTimeout(f"{self.topic}: no slot released within {timeout} s")
            self.poll_acks(rem)
        self.pool.acquire(slot)
        _GEN.pack_into(self._gen_buf, slot * _GEN.size, 0)  # readers of the old frame can see it is gone
        return slot

    def publish(self, slot: int, shape: tuple[int, ...] | None = None, dtype: str | None = None) -> Descriptor:
        """Make a written slot visible to all current subscribers."""
        if self.pool.backend == "cuda":
            import torch

            torch.cuda.synchronize(self.pool.tensor(slot).device)  # data complete before the descriptor leaves
        desc = self.pool.publish(slot, shape, dtype)
        _GEN.pack_into(self._gen_buf, slot * _GEN.size, desc.seq)
        raw = desc.encode()
        with self._lock:
            subs = list(self._subs.values())
        sent: set[int] = set()
        for sub in subs:
            try:
                sub.conn.send_bytes(raw)
                sent.add(sub.sid)
            except OSError:
                self._drop_sub(sub.sid)
        if sent:
            self._pending[slot] = (desc.seq, sent)
        else:
            self.pool.release(slot)
        return desc

    def abandon(self, slot: int) -> None:
        """Return an acquired slot without publishing it."""
        self.pool.abandon(slot)

    # ---------------------------------------------------------------- growing

    def ensure_capacity(self, nbytes: int, timeout: float | None = 30.0) -> bool:
        """Make slots hold at least ``nbytes`` (flexible pools). Call with no slot acquired.

        Grows to max(nbytes, 2 x current) so a slowly growing size costs few swaps.
        Returns True if the pool was replaced (``self.pool`` is the new one).
        """
        if nbytes <= self.pool.capacity:
            return False
        self.grow(max(nbytes, 2 * self.pool.capacity), timeout)
        return True

    def grow(self, capacity: int, timeout: float | None = 30.0) -> BufferPool:
        """Replace the pool by a larger flexible one once every frame is acknowledged."""
        old = self.pool
        if not old.is_flexible:
            raise BusError(f"{self.topic}: only a flexible pool can grow (BufferPool.flexible)")
        if any(old.state(i) is SlotState.WRITING for i in range(old.slots)):
            raise BusError(f"{self.topic}: abandon or publish acquired slots before growing")
        self.flush(timeout)
        device = str(old.tensor(0).device) if old.backend == "cuda" else "cuda"
        new = BufferPool.flexible(capacity, old.slots, old.backend, device=device)
        new._seq = old._seq  # sequence numbers stay monotonic across pools (generation check)
        handle = new.export()
        with self._lock:
            self.pool, self._handle = new, handle
            subs = list(self._subs.values())
            for sub in subs:
                try:
                    sub.conn.send({"pool": handle})
                    send_fds(sub.conn, new.export_fds())
                except OSError:  # nothing is pending after flush(): just forget it
                    self._subs.pop(sub.sid, None)
                    sub.conn.close()
        self._gen_buf[:] = bytes(len(self._gen_buf))
        self.grows += 1
        old.close()
        return new

    def poll_acks(self, timeout: float | None = 0) -> int:
        """Process acknowledgements; wait up to ``timeout`` for the first one. Returns slots freed."""
        with self._lock:
            conns = {sub.conn: sub.sid for sub in self._subs.values()}
        if not conns:
            return 0
        freed = 0
        for conn in wait(list(conns), timeout):
            sid = conns[conn]  # type: ignore[index]
            try:
                for _ in range(MAX_ACKS_PER_POLL):  # a flooding subscriber cannot hold us here
                    # anything but a 10-byte ack (too long: OSError, too short: struct.error)
                    # means a broken or hostile subscriber: drop it
                    slot, seq = _ACK.unpack(conn.recv_bytes(_ACK.size))  # type: ignore[union-attr]
                    freed += self._ack(sid, slot, seq)
                    if not conn.poll():  # type: ignore[union-attr]
                        break
            except (EOFError, OSError, struct.error):
                freed += self._drop_sub(sid)
        return freed

    def flush(self, timeout: float | None = 30.0) -> None:
        """Wait until every published frame has been acknowledged (or its subscriber left)."""
        deadline = _deadline(timeout)
        self.poll_acks(0)
        while self._pending:
            rem = _remaining(deadline)
            if rem == 0:
                raise BusTimeout(f"{self.topic}: {len(self._pending)} frames unacknowledged after {timeout} s")
            self.poll_acks(rem)

    def _ack(self, sid: int, slot: int, seq: int) -> int:
        entry = self._pending.get(slot)
        if entry is None or entry[0] != seq:
            return 0  # late ack for a reclaimed frame
        entry[1].discard(sid)
        if entry[1]:
            return 0
        del self._pending[slot]
        self.pool.release(slot)
        return 1

    def _drop_sub(self, sid: int) -> int:
        with self._lock:
            sub = self._subs.pop(sid, None)
        if sub is not None:
            sub.conn.close()
        freed = 0
        for slot, (seq, _) in list(self._pending.items()):
            freed += self._ack(sid, slot, seq)
        return freed

    def _free_slot(self) -> int | None:
        for i in range(self.pool.slots):
            if self.pool.state(i) in (SlotState.EMPTY, SlotState.FREE):
                return i
        return None

    def _drop_oldest(self) -> None:
        if not self._pending:
            raise BusError("no free slot and nothing in flight (slots held by the caller?)")
        slot = min(self._pending, key=lambda s: self._pending[s][0])
        del self._pending[slot]
        self.pool.release(slot)
        self.dropped += 1

    # ------------------------------------------------------------- lifetime

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            connector.connect(self.address).close()  # wake the accept thread
        except OSError:
            pass
        self._listener.close()
        self._accept_thread.join(5)
        with self._lock:
            subs = list(self._subs.values())
            self._subs.clear()
        for sub in subs:
            sub.conn.close()
        self._pending.clear()
        del self._gen_buf
        self._gen.close()
        self._gen.unlink()

    def __enter__(self) -> Publisher:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


class Frame:
    """A received frame. Acknowledge it (``ack()`` or ``with``) when done reading."""

    __slots__ = ("desc", "_sub", "_acked")

    def __init__(self, sub: Subscription, desc: Descriptor) -> None:
        self.desc = desc
        self._sub = sub
        self._acked = False

    @property
    def seq(self) -> int:
        return self.desc.seq

    def tensor(self) -> Any:
        return self._sub.pool.view(self.desc)

    def bytes(self) -> memoryview:
        return self._sub.pool.read(self.desc)

    def valid(self) -> bool:
        """False if the publisher reclaimed this slot (drop_oldest) since it was published."""
        return self._sub._generation(self.desc.slot) == self.desc.seq

    def ack(self) -> None:
        if not self._acked:
            self._acked = True
            self._sub._ack(self.desc)

    def __enter__(self) -> Frame:
        return self

    def __exit__(self, *exc: object) -> None:
        self.ack()


class Subscription:
    def __init__(self, conn: Connection, hello: dict[str, Any], fds: list[int] | None = None) -> None:
        """``fds``: the descriptors that followed the hello (pool block, then generation block)."""
        self._conn = conn
        fds = list(fds or [])
        n_pool = handle_fds(hello["pool"])
        self.topic: str = hello["topic"]
        try:
            self.pool = BufferPool.attach(hello["pool"], fds[:n_pool])
        except BaseException:
            for fd in fds[n_pool:]:
                os.close(fd)
            raise
        try:
            self._gen = open_block(hello["gen"], fds[n_pool:], _GEN.size * self.pool.slots)
        except BaseException:
            self.pool.close()
            raise
        self.skipped = 0
        self.pool_switches = 0
        self.closed = False

    @classmethod
    def connect(cls, address: str, *, timeout: float | None = 30.0) -> Subscription:
        deadline = _deadline(timeout)
        while True:
            try:
                conn = connector.connect(address)
                break
            except (FileNotFoundError, ConnectionRefusedError):
                rem = _remaining(deadline)
                if rem == 0:
                    raise BusTimeout(f"no publisher at {address} within {timeout} s") from None
                time.sleep(min(0.01, rem) if rem is not None else 0.01)
        if not conn.poll(_remaining(deadline)):
            conn.close()
            raise BusTimeout(f"publisher at {address} did not answer")
        try:
            hello = wire.recv(conn)
            if not isinstance(hello, dict) or not {"topic", "pool", "gen"} <= hello.keys():
                raise BusError(f"publisher at {address} sent a bad handshake")
            fds = recv_fds(conn, handle_fds(hello["pool"]) + ref_fds(hello["gen"]))
        except EOFError:
            conn.close()
            raise BusError(f"publisher at {address} closed during handshake") from None
        except BaseException:
            conn.close()
            raise
        try:
            return cls(conn, hello, fds)
        except BaseException:
            conn.close()
            raise

    def recv(self, timeout: float | None = None) -> Frame | None:
        """Next frame, or None when the publisher has closed. Stale (reclaimed) frames are skipped."""
        deadline = _deadline(timeout)
        while True:
            if self.closed:
                return None
            if not self._conn.poll(_remaining(deadline)):
                raise BusTimeout(f"{self.topic}: no frame within {timeout} s")
            try:
                raw = self._conn.recv_bytes(wire.MAX_CONTROL)
                if len(raw) != DESCRIPTOR_SIZE or raw[:4] != DESCRIPTOR_MAGIC:  # control: the publisher grew its pool
                    msg = wire.loads(raw)
                    self._switch_pool(msg["pool"] if isinstance(msg, dict) else None)
                    continue
                desc = Descriptor.decode(raw)
                if not 0 <= desc.slot < self.pool.slots:
                    raise BusError(f"{self.topic}: slot {desc.slot} out of range")
            except (EOFError, OSError):
                self.closed = True
                return None
            except Exception as exc:  # a malformed message: treat the publisher as gone (resubscribe)
                print(f"nodecage: {self.topic}: bad message from publisher ({exc}); dropping it", flush=True)
                self.closed = True
                return None
            if self._generation(desc.slot) != desc.seq:
                self.skipped += 1
                self._ack(desc)
                continue
            return Frame(self, desc)

    def _switch_pool(self, handle: Any) -> None:
        fds = recv_fds(self._conn, handle_fds(handle))
        old, self.pool = self.pool, BufferPool.attach(handle, fds)
        self.pool_switches += 1
        old.close()

    def _generation(self, slot: int) -> int:
        buf = self._gen.buf
        assert buf is not None
        return _GEN.unpack_from(buf, slot * _GEN.size)[0]

    def _ack(self, desc: Descriptor) -> None:
        if self.closed:
            return
        try:
            self._conn.send_bytes(_ACK.pack(desc.slot, desc.seq))
        except OSError:
            self.closed = True

    def close(self) -> None:
        self.closed = True
        self._conn.close()
        self.pool.close()
        self._gen.close()

    def __enter__(self) -> Subscription:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


__all__ = ["Bus", "BusError", "BusTimeout", "Frame", "Publisher", "Subscription", "PoolError", "POLICIES"]
