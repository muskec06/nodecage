# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2026 muskec06
"""VRAM broker: run plugins whose models do not fit on the card together.

The host owns a :class:`Broker` with a total budget (MB). Every plugin that
declares ``vram_mb > 0`` connects to it (``<run_dir>/broker.sock``) and is
charged two things:

* ``context_mb`` from the moment it registers: the CUDA context of a process
  cannot be given back without ending the process (~225 MB on a T4);
* ``vram_mb`` while its model is loaded.

A plugin loads lazily: before its first frame (and after every eviction) it asks
for a grant, calls its ``load`` hook, works, and tells the broker it was used.
When a grant does not fit, the broker asks loaded plugins to ``unload``, least
recently used first. Rules that keep it from starving anyone:

* requests are served strictly first come, first served;
* a plugin is never asked to unload before it has processed one frame since its
  grant, and, while it still has work, before it has held the grant for
  ``quantum_s`` seconds (stops thrashing when two models alternate in a chain);
  a plugin that reports itself idle (no input, or downstream full) may go at once;
* a plugin unloads between frames, never in the middle of one.

Wire protocol (multiprocessing.connection over a Unix socket, small tuples):
  plugin -> broker: ("hello", name, vram_mb), ("acquire",), ("used",), ("idle",), ("released",)
  broker -> plugin: ("welcome", context_mb) or ("refused", reason), ("granted",), ("unload",)
"""

from __future__ import annotations

import errno
import os
import socket
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from enum import StrEnum
from multiprocessing.connection import Client, Connection, Listener, wait
from typing import Any

from . import connector, wire


class BrokerError(RuntimeError):
    pass


class Residency(StrEnum):
    UNLOADED = "unloaded"
    WAITING = "waiting"
    LOADED = "loaded"
    EVICTING = "evicting"


@dataclass
class _Client:
    name: str
    vram_mb: int
    conn: Connection
    state: Residency = Residency.UNLOADED
    granted_at: float = 0.0
    last_used: float = 0.0
    used_since_grant: bool = False
    idle: bool = False
    grants: int = 0
    evictions: int = 0


@dataclass
class BrokerStats:
    grants: int = 0
    evictions: int = 0
    peak_reserved_mb: int = 0
    events: list[tuple[float, str, str]] = field(default_factory=list)  # (time, plugin, event)


class Broker:
    def __init__(self, path: str, budget_mb: int, *, context_mb: int = 0, quantum_s: float = 0.5) -> None:
        if budget_mb <= 0:
            raise ValueError("budget_mb must be > 0")
        self.path = path
        self.budget_mb = budget_mb
        self.context_mb = context_mb
        self.quantum_s = quantum_s
        self.stats = BrokerStats()
        self._clients: dict[str, _Client] = {}
        self._reserved: set[str] = set()
        self._attaching: set[str] = set()  # attach() connections not registered yet
        self._queue: deque[str] = deque()
        self._lock = threading.RLock()
        self._closed = False
        if os.path.exists(path):
            os.unlink(path)
        self._listener = Listener(path, family="AF_UNIX")
        self._accept = threading.Thread(target=self._accept_loop, name="nodecage-broker-accept", daemon=True)
        self._loop = threading.Thread(target=self._serve_loop, name="nodecage-broker", daemon=True)
        self._accept.start()
        self._loop.start()

    # ------------------------------------------------------------- accounting

    def reserved_mb(self) -> int:
        with self._lock:
            fixed = self.context_mb * len(self._clients)
            loaded = sum(c.vram_mb for c in self._clients.values() if c.state in (Residency.LOADED, Residency.EVICTING))
            return fixed + loaded

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "budget_mb": self.budget_mb,
                "reserved_mb": self.reserved_mb(),
                "peak_reserved_mb": self.stats.peak_reserved_mb,
                "queue": list(self._queue),
                "plugins": {
                    n: {"state": c.state.value, "vram_mb": c.vram_mb, "grants": c.grants, "evictions": c.evictions}
                    for n, c in self._clients.items()
                },
            }

    def _event(self, name: str, what: str) -> None:
        self.stats.events.append((time.monotonic(), name, what))
        if len(self.stats.events) > 10000:
            del self.stats.events[:5000]

    # ----------------------------------------------------------------- server

    def reserve(self, name: str) -> None:
        """Only a connection made by ``attach(name)`` may register as ``name`` from now on."""
        with self._lock:
            self._reserved.add(name)

    def attach(self, name: str) -> socket.socket:
        """A connection already bound to plugin ``name``: the host hands the returned end to that
        plugin (connector.Gate), so a plugin cannot register, or act, under another plugin's name."""
        with self._lock:
            self._reserved.add(name)
            if name in self._attaching or self._closed:
                raise OSError(errno.EBUSY, f"{name} is already connecting to the broker")
            self._attaching.add(name)
        mine, theirs = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
        conn = Connection(mine.detach())
        threading.Thread(target=self._register, args=(conn, name), name=f"nodecage-broker-{name}", daemon=True).start()
        return theirs

    def _accept_loop(self) -> None:
        while True:
            try:
                conn = self._listener.accept()
            except OSError:
                return
            if self._closed:
                conn.close()
                return
            self._register(conn, None)

    def _register(self, conn: Connection, bound: str | None) -> None:
        name = ""
        registered = False
        try:
            _limit_send(conn)
            if not conn.poll(10):
                raise BrokerError("no hello within 10 s")
            msg = wire.recv(conn)
            if not (isinstance(msg, tuple) and len(msg) == 3 and msg[0] == "hello"):
                raise BrokerError("bad hello")
            _, name, vram_mb = msg
            if not isinstance(name, str) or not 0 < len(name) <= 128:
                raise BrokerError("bad plugin name")
            if type(vram_mb) is not int or vram_mb <= 0:
                raise BrokerError(f"{name}: vram_mb must be a positive integer")
            with self._lock:
                if bound is not None and name != bound:
                    raise BrokerError(f"this connection belongs to {bound}, not {name}")
                if bound is None and name in self._reserved:
                    raise BrokerError(f"{name} must connect through the host")
                if name in self._clients:
                    raise BrokerError(f"{name} is already registered")
                fixed = self.context_mb * (len(self._clients) + 1)
                if fixed + vram_mb > self.budget_mb:
                    raise BrokerError(
                        f"{name} needs {vram_mb} MB + {self.context_mb} MB context; with "
                        f"{len(self._clients)} other plugin(s) registered it can never fit in {self.budget_mb} MB"
                    )
                self._clients[name] = _Client(name, vram_mb, conn)
                self._event(name, "register")
                self._update_peak()
                registered = True
                self._attaching.discard(bound or "")
            conn.send(("welcome", self.context_mb))
        except Exception as exc:  # whatever a plugin sends, the broker keeps serving the others
            if bound is not None:
                with self._lock:
                    self._attaching.discard(bound)
            if registered:
                self._drop(name)
                return
            try:
                conn.send(("refused", str(exc) if isinstance(exc, BrokerError) else "bad hello"))
            except Exception:
                pass
            conn.close()

    def _serve_loop(self) -> None:
        while not self._closed:
            with self._lock:
                conns = {c.conn: c.name for c in self._clients.values()}
            ready = wait(list(conns), timeout=0.05) if conns else (time.sleep(0.05) or [])
            for conn in ready:
                name = conns[conn]  # type: ignore[index]
                try:
                    while True:
                        msg = wire.recv(conn)  # type: ignore[union-attr]
                        self._handle(name, msg)
                        if not conn.poll():  # type: ignore[union-attr]
                            break
                except Exception:  # gone, or sent something malformed: drop that plugin only
                    self._drop(name)
            with self._lock:
                self._schedule()

    def _handle(self, name: str, msg: tuple[Any, ...]) -> None:
        with self._lock:
            c = self._clients.get(name)
            if c is None:
                return
            if not (isinstance(msg, tuple) and len(msg) == 1 and isinstance(msg[0], str)):
                raise BrokerError(f"{name}: bad message")
            kind = msg[0]
            now = time.monotonic()
            if kind == "acquire":
                if c.state is Residency.LOADED:
                    c.conn.send(("granted",))
                elif c.state is Residency.UNLOADED:
                    c.state = Residency.WAITING
                    self._queue.append(name)
                    self._event(name, "wait")
            elif kind == "used":
                c.last_used = now
                c.used_since_grant = True
                c.idle = False
            elif kind == "idle":
                c.idle = True
            elif kind == "released":
                if c.state is Residency.EVICTING:
                    c.state = Residency.UNLOADED
                    c.evictions += 1
                    self.stats.evictions += 1
                    self._event(name, "unloaded")
            self._schedule()

    def _drop(self, name: str) -> None:
        with self._lock:
            c = self._clients.pop(name, None)
            if c is None:
                return
            c.conn.close()
            if name in self._queue:
                self._queue.remove(name)
            self._event(name, "gone")
            self._schedule()

    def _schedule(self) -> None:
        """Grant the head of the queue if it fits; otherwise ask LRU plugins to unload."""
        while self._queue:
            head = self._clients.get(self._queue[0])
            if head is None or head.state is not Residency.WAITING:
                self._queue.popleft()
                continue
            free = self.budget_mb - self.reserved_mb()
            if head.vram_mb <= free:
                self._queue.popleft()
                head.state = Residency.LOADED
                head.granted_at = head.last_used = time.monotonic()
                head.used_since_grant = False
                head.idle = False
                head.grants += 1
                self.stats.grants += 1
                self._event(head.name, "granted")
                self._update_peak()
                try:
                    head.conn.send(("granted",))
                except OSError:
                    pass
                continue
            # not enough room: free memory from the least recently used loaded plugins
            pending = sum(c.vram_mb for c in self._clients.values() if c.state is Residency.EVICTING)
            need = head.vram_mb - free - pending
            now = time.monotonic()
            candidates = sorted(
                (
                    c
                    for c in self._clients.values()
                    if c.state is Residency.LOADED
                    and c.used_since_grant
                    and (c.idle or now - c.granted_at >= self.quantum_s)
                ),
                key=lambda c: c.last_used,
            )
            for c in candidates:
                if need <= 0:
                    break
                c.state = Residency.EVICTING
                self._event(c.name, "evict")
                try:
                    c.conn.send(("unload",))
                except OSError:
                    pass
                need -= c.vram_mb
            return  # head waits (FIFO: nobody overtakes it)

    def _update_peak(self) -> None:
        self.stats.peak_reserved_mb = max(self.stats.peak_reserved_mb, self.reserved_mb())

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            Client(self.path, family="AF_UNIX").close()
        except OSError:
            pass
        self._listener.close()
        self._accept.join(5)
        self._loop.join(5)
        with self._lock:
            for c in self._clients.values():
                c.conn.close()
            self._clients.clear()


SEND_TIMEOUT = 0.5  # s; a plugin that stops reading its replies is dropped, not waited for


def _limit_send(conn: Connection) -> None:
    """Replies are sent while the broker holds its lock (and the host waits on it): a send to a
    plugin whose socket buffer is full fails after SEND_TIMEOUT instead of blocking forever."""
    import struct

    with socket.socket(fileno=os.dup(conn.fileno())) as s:  # options belong to the shared socket
        sec = int(SEND_TIMEOUT)
        s.setsockopt(socket.SOL_SOCKET, socket.SO_SNDTIMEO, struct.pack("ll", sec, int((SEND_TIMEOUT - sec) * 1e6)))


class BrokerClient:
    """Plugin side. All calls are made from the plugin's main loop."""

    USED_INTERVAL = 0.1

    def __init__(self, path: str, name: str, vram_mb: int, timeout: float = 30.0) -> None:
        deadline = time.monotonic() + timeout
        while True:
            try:
                self._conn = connector.connect(path)  # through the host when sandboxed
                break
            except (FileNotFoundError, ConnectionRefusedError):
                if time.monotonic() > deadline:
                    raise BrokerError(f"no broker at {path}") from None
                time.sleep(0.02)
        self._conn.send(("hello", name, vram_mb))
        if not self._conn.poll(timeout):
            raise BrokerError("broker did not answer")
        reply = wire.recv(self._conn)
        if reply[0] != "welcome":
            raise BrokerError(f"broker refused {name}: {reply[1]}")
        self.context_mb: int = reply[1]
        self.loaded = False
        self._granted = False
        self._unload_requested = False
        self._last_used = 0.0
        self._first_use = True
        self._idle_sent = False

    def _pump(self, timeout: float) -> None:
        if self._conn.poll(timeout):
            while True:
                msg = wire.recv(self._conn)
                if msg[0] == "granted":
                    self._granted = True
                elif msg[0] == "unload":
                    self._unload_requested = True
                if not self._conn.poll():
                    break

    def acquire(self, stop: threading.Event) -> bool:
        """Block until the broker grants the reservation. False if ``stop`` was set."""
        self._granted = False
        self._conn.send(("acquire",))
        while not self._granted:
            if stop.is_set():
                return False
            self._pump(0.05)
        self._first_use = True
        return True

    def idle(self) -> None:
        """Tell the broker this plugin cannot make progress right now (sent once per idle spell)."""
        if not self._idle_sent:
            self._conn.send(("idle",))
            self._idle_sent = True

    def used(self) -> None:
        self._idle_sent = False
        now = time.monotonic()
        if self._first_use or now - self._last_used >= self.USED_INTERVAL:
            self._conn.send(("used",))
            self._last_used = now
            self._first_use = False

    def unload_requested(self) -> bool:
        self._pump(0)
        return self._unload_requested

    def released(self) -> None:
        self._unload_requested = False
        self._conn.send(("released",))

    def close(self) -> None:
        self._conn.close()
