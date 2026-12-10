# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2026 muskec06
"""Request/response between two processes: structured values with tensors in shared pools.

A value is any nesting of dict (str keys), list, tuple, str, int, float, bool,
None and torch tensors - e.g. ComfyUI's LATENT ``{"samples": t}`` or
CONDITIONING ``[[t, {"pooled_output": t2}]]``. It travels as JSON (never
pickle): tensors are replaced by references, and the tensors of one message
are packed (256 B aligned) into one slot of a flexible buffer pool owned by
the sender - one device copy on the sending side, none on the receiving side
and none through the socket. The receiver gets views into that slot and
validates every reference (pool, slot, bounds, alignment, dtype) before use.

Slots: a call's slot is freed when its reply arrives; a reply's slot is freed
when the caller calls ``Reply.release()`` (or uses ``with``, or ``copy=True``).
A sender with no free slot that fits adds a new pool (2x the largest) and
announces it; pools nobody uses any more are retired. So results kept for a
long time cost memory, never correctness.

Wire (``multiprocessing.connection`` bytes): ``J`` + JSON for calls, replies,
errors, releases and retirements; ``P`` + pickled pool handle when a pool is
added (the same once-per-pool handshake the bus uses; a CUDA handle cannot be
expressed as JSON).

    server = Server(Listener(addr), handler)      # handler(value) -> value
    server.serve_forever()
    client = Client.connect(addr)
    with client.call({"image": t, "radius": 2.0}) as reply:
        out = reply.value["image"]
"""

from __future__ import annotations

import ctypes
import json
import os
import pickle
import threading
import time
import traceback
from collections.abc import Callable
from multiprocessing.connection import Client as _ConnClient
from multiprocessing.connection import Connection, Listener
from typing import Any

from . import wire
from .pool import ALIGN, BufferPool, PoolError, handle_fds, recv_fds, send_fds

MAX_META = 1 << 20  # bytes of JSON per message
MAX_DEPTH = 32
SLOTS_PER_POOL = 4
MIN_CAPACITY = 64 * 1024


class RpcError(RuntimeError):
    pass


class RpcTimeout(RpcError, TimeoutError):
    pass


class RpcClosed(RpcError):
    """The other process went away (crashed or closed) before answering."""


class RemoteError(RpcError):
    """The handler raised; ``remote_type`` and ``remote_traceback`` describe it."""

    def __init__(self, remote_type: str, message: str, remote_traceback: str) -> None:
        super().__init__(f"{remote_type}: {message}")
        self.remote_type = remote_type
        self.remote_traceback = remote_traceback


# ------------------------------------------------------------------ values


def _is_tensor(v: Any) -> bool:
    mod = type(v).__module__
    return mod.startswith("torch") and type(v).__name__ in ("Tensor", "Parameter")


def flatten(value: Any) -> tuple[Any, list[Any]]:
    """Value -> (JSON-able skeleton, tensors). Tensors become {"$t": index}."""
    tensors: list[Any] = []

    def walk(v: Any, depth: int) -> Any:
        if depth > MAX_DEPTH:
            raise RpcError(f"value nested deeper than {MAX_DEPTH}")
        if v is None or isinstance(v, bool | int | str):
            return v
        if isinstance(v, float):
            if v != v or v in (float("inf"), float("-inf")):
                return {"$f": repr(v)}  # JSON has no nan/inf
            return v
        if _is_tensor(v):
            tensors.append(v)
            return {"$t": len(tensors) - 1}
        if isinstance(v, list):
            return [walk(x, depth + 1) for x in v]
        if isinstance(v, tuple):
            return {"$tuple": [walk(x, depth + 1) for x in v]}
        if isinstance(v, dict):
            if not all(isinstance(k, str) for k in v):
                raise RpcError("dict keys must be str")
            out = {k: walk(x, depth + 1) for k, x in v.items()}
            if any(k.startswith("$") for k in v):
                return {"$dict": out}  # keep user keys apart from our markers
            return out
        raise RpcError(f"cannot send a {type(v).__module__}.{type(v).__name__}")

    return walk(value, 0), tensors


def unflatten(skeleton: Any, tensors: list[Any]) -> Any:
    def walk(v: Any) -> Any:
        if isinstance(v, list):
            return [walk(x) for x in v]
        if isinstance(v, dict):
            if "$t" in v and len(v) == 1:
                i = v["$t"]
                if not isinstance(i, int) or not 0 <= i < len(tensors):
                    raise RpcError(f"bad tensor reference {i!r}")
                return tensors[i]
            if "$tuple" in v and len(v) == 1:
                return tuple(walk(x) for x in v["$tuple"])
            if "$f" in v and len(v) == 1:
                return float(v["$f"])
            if "$dict" in v and len(v) == 1:
                return {k: walk(x) for k, x in v["$dict"].items()}
            return {k: walk(x) for k, x in v.items()}
        return v

    return walk(skeleton)


# ------------------------------------------------------------------ outbox


def _align(n: int) -> int:
    return -(-n // ALIGN) * ALIGN


class _Outbox:
    """Pools this side writes into, one list per backend; the peer attaches them."""

    def __init__(self, send: Callable[..., None]) -> None:  # send(data, fds=())
        self._send = send
        self.pools: dict[int, BufferPool] = {}
        self.busy: dict[tuple[int, int], bool] = {}  # (pool, slot) -> in use by the peer
        self.added = 0

    def _key_backend(self, t: Any) -> tuple[str, str]:
        dev = t.device
        return ("cuda", str(dev)) if dev.type == "cuda" else ("shm", "cpu")

    def pack(self, tensors: list[Any]) -> tuple[list[dict[str, Any]], list[tuple[int, int]]]:
        """Write tensors into slots (one slot per backend); return their references and the slots used."""
        groups: dict[tuple[str, str], list[int]] = {}
        for i, t in enumerate(tensors):
            groups.setdefault(self._key_backend(t), []).append(i)
        refs: list[dict[str, Any]] = [{} for _ in tensors]
        used: list[tuple[int, int]] = []
        for (backend, device), idx in groups.items():
            sizes = [_align(tensors[i].numel() * tensors[i].element_size()) for i in idx]
            pool, slot = self._acquire(backend, device, max(sum(sizes), ALIGN))
            used.append((pool.id, slot))
            import torch

            off = 0
            for i, size in zip(idx, sizes, strict=True):
                t = tensors[i]
                dt = str(t.dtype).removeprefix("torch.")
                shape = tuple(t.shape)
                if t.numel():
                    dst = pool.tensor_at(slot, off, shape, dt)
                    if not _memcpy(dst, t):
                        with torch.no_grad():
                            dst.copy_(t)
                refs[i] = {"pool": pool.id, "slot": slot, "offset": off, "shape": list(shape), "dtype": dt}
                off += size
            if backend == "cuda":
                torch.cuda.synchronize(device)  # data complete before the message leaves
        return refs, used

    def _acquire(self, backend: str, device: str, nbytes: int) -> tuple[BufferPool, int]:
        best: tuple[BufferPool, int] | None = None
        for pool in self.pools.values():
            if pool.backend != backend or pool.capacity < nbytes or (backend == "cuda" and pool.device != device):
                continue
            for s in range(pool.slots):
                if not self.busy.get((pool.id, s)) and (best is None or pool.capacity < best[0].capacity):
                    best = (pool, s)
                    break
        if best is None:
            largest = max((p.capacity for p in self.pools.values() if p.backend == backend), default=0)
            cap = max(nbytes, 2 * largest, MIN_CAPACITY)
            pool = BufferPool.flexible(cap, SLOTS_PER_POOL, backend, device=device if backend == "cuda" else "cuda")
            self.pools[pool.id] = pool
            self.added += 1
            self._send(b"P" + pickle.dumps(pool.export()), pool.export_fds())
            best = (pool, 0)
        self.busy[(best[0].id, best[1])] = True
        return best

    def release(self, pool_id: int, slot: int) -> None:
        if not self.busy.pop((pool_id, slot), False):
            raise RpcError(f"release of a slot not in use: pool {pool_id:08x} slot {slot}")
        self._retire_idle()

    def _retire_idle(self) -> None:
        for backend in {p.backend for p in self.pools.values()}:
            same = [p for p in self.pools.values() if p.backend == backend]
            largest = max(same, key=lambda p: p.capacity)
            for p in same:
                if p is not largest and not any(self.busy.get((p.id, s)) for s in range(p.slots)):
                    del self.pools[p.id]
                    self._send(b"J" + json.dumps({"t": "retire", "pool": p.id}).encode())
                    p.close()

    def in_use(self) -> int:
        return sum(self.busy.values())

    def close(self) -> None:
        for p in self.pools.values():
            p.close()
        self.pools.clear()


class _Inbox:
    """The peer's pools, attached; resolves and validates tensor references."""

    MAX_POOLS = 32  # live pools per peer; a sender grows 2x and retires idle ones, so few are live
    MAX_ANNOUNCED = 4096  # pools per connection, ever

    def __init__(self) -> None:
        self.pools: dict[int, BufferPool] = {}
        self._seen: set[int] = set()

    def add(self, handle: Any, fds: list[int] | None = None) -> None:
        pool_id = getattr(handle, "pool_id", None)
        problem = None
        if not isinstance(pool_id, int) or pool_id in self._seen:
            problem = f"pool id {pool_id!r} reused or invalid"
        elif len(self.pools) >= self.MAX_POOLS or len(self._seen) >= self.MAX_ANNOUNCED:
            problem = "too many pools"
        if problem is not None or not isinstance(pool_id, int):
            for fd in fds or []:
                os.close(fd)
            raise PoolError(problem or "bad pool id")
        self._seen.add(pool_id)
        self.pools[pool_id] = BufferPool.attach(handle, fds)

    def retire(self, pool_id: int) -> None:
        pool = self.pools.pop(pool_id, None)
        if pool is not None:
            pool.close()

    def resolve(self, refs: list[dict[str, Any]]) -> list[Any]:
        out = []
        for r in refs:
            try:
                pool = self.pools[r["pool"]]
                out.append(pool.view_at(r["slot"], r["offset"], tuple(r["shape"]), r["dtype"]))
            except KeyError as exc:
                raise RpcError(f"reference to unknown pool or field {exc}") from None
            except (PoolError, ValueError, TypeError) as exc:
                raise RpcError(f"bad tensor reference {r}: {exc}") from None
        return out

    def close(self) -> None:
        for p in self.pools.values():
            p.close()
        self.pools.clear()


# ------------------------------------------------------------------ endpoint


class _Endpoint:
    def __init__(self, conn: Connection) -> None:
        self.conn = conn
        self._send_lock = threading.Lock()
        self.outbox = _Outbox(self._send_raw)
        self.inbox = _Inbox()
        self.closed = False

    def _send_raw(self, data: bytes, fds: list[int] | tuple[int, ...] = ()) -> None:
        with self._send_lock:  # a pool handle and its descriptor travel back to back
            self.conn.send_bytes(data)
            send_fds(self.conn, list(fds))

    def send(self, msg: dict[str, Any], value: Any = None) -> list[tuple[int, int]]:
        skeleton, tensors = flatten(value)
        try:
            refs, used = self.outbox.pack(tensors) if tensors else ([], [])
        except OSError as exc:
            if isinstance(exc, BrokenPipeError | ConnectionError):  # announcing a new pool failed: peer gone
                self.closed = True
                raise RpcClosed("peer closed the connection") from None
            raise
        body = json.dumps({**msg, "value": skeleton, "tensors": refs, "slots": used}, allow_nan=False).encode()
        if len(body) > MAX_META:
            for p, s in used:
                self.outbox.release(p, s)
            raise RpcError(f"message metadata is {len(body)} bytes; at most {MAX_META}")
        try:
            self._send_raw(b"J" + body)
        except OSError:  # peer gone (EPIPE, ECONNRESET): free the slot, report it like a lost reply;
            # a caller that kept using this client would leak a slot per call and grow pools 2x each time
            for p, s in used:
                self.outbox.release(p, s)
            self.closed = True
            raise RpcClosed("peer closed the connection") from None
        return used

    def recv(self, timeout: float | None) -> dict[str, Any] | None:
        """Next J message (pool and release traffic handled here). None on timeout."""
        deadline = None if timeout is None else time.monotonic() + timeout
        while True:
            rem = None if deadline is None else max(0.0, deadline - time.monotonic())
            try:
                if not self.conn.poll(rem):
                    return None
                raw = self.conn.recv_bytes(MAX_META + 1024)
            except (EOFError, OSError):
                self.closed = True
                raise RpcClosed("peer closed the connection") from None
            kind, body = raw[:1], raw[1:]
            if kind == b"P":
                try:
                    handle = wire.loads(body)
                    self.inbox.add(handle, recv_fds(self.conn, handle_fds(handle)))
                except (wire.WireError, PoolError) as exc:
                    raise RpcError(f"bad pool announcement: {exc}") from None
                continue
            if kind != b"J":
                raise RpcError(f"unknown message kind {kind!r}")
            try:
                msg = json.loads(body)
                if not isinstance(msg, dict):
                    raise TypeError("not an object")
                t = msg.get("t")
                if t == "release":
                    for p, s in msg["slots"]:
                        self.outbox.release(p, s)
                    continue
                if t == "retire":
                    self.inbox.retire(msg["pool"])
                    continue
            except RpcError:
                raise
            except (ValueError, TypeError, KeyError) as exc:
                raise RpcError(f"bad message from peer: {exc!r}") from None
            return msg

    def value_of(self, msg: dict[str, Any]) -> Any:
        return unflatten(msg.get("value"), self.inbox.resolve(msg.get("tensors", [])))

    def release_remote(self, slots: list[Any]) -> None:
        if slots and not self.closed:
            try:
                self._send_raw(b"J" + json.dumps({"t": "release", "slots": slots}).encode())
            except OSError:
                self.closed = True

    def close(self) -> None:
        self.closed = True
        try:
            self.conn.close()
        finally:
            self.inbox.close()
            self.outbox.close()


class Reply:
    """A call's result. Its tensors are views into the server's pool until ``release()``."""

    def __init__(self, client: Client, value: Any, slots: list[Any]) -> None:
        self.value = value
        self._client = client
        self._slots = slots

    def release(self) -> None:
        if self._slots:
            slots, self._slots = self._slots, []
            self._client._ep.release_remote(slots)

    def __enter__(self) -> Reply:
        return self

    def __exit__(self, *exc: object) -> None:
        self.release()


def _memcpy(dst: Any, src: Any) -> bool:
    """CPU -> CPU copy of a contiguous tensor with one plain memcpy on this thread.

    torch's copy_/clone of a large CPU tensor runs on the OpenMP pool, whose threads then
    busy-wait for more work; with the peer process computing at the same moment, the two
    fight for the cores (CPU 512 px: +10 ms per node call). A memcpy wakes no threads."""
    if (
        src.device.type != "cpu"
        or dst.device.type != "cpu"
        or not src.is_contiguous()
        or src.dtype != dst.dtype
        or src.requires_grad
        or src.is_conj()
        or src.is_neg()
    ):
        return False
    n = src.numel() * src.element_size()
    if n:
        ctypes.memmove(dst.data_ptr(), src.data_ptr(), n)
    return True


def _clone_tensors(value: Any) -> Any:
    import torch

    skeleton, tensors = flatten(value)
    out = []
    for t in tensors:
        c = torch.empty_like(t, memory_format=torch.contiguous_format)
        if not _memcpy(c, t):
            c = t.clone()
        out.append(c)
    return unflatten(skeleton, out)


class Client:
    def __init__(self, conn: Connection) -> None:
        self._ep = _Endpoint(conn)
        self._next = 0
        self._lock = threading.Lock()
        self._abandoned: set[int] = set()  # calls that timed out; their late replies are released and skipped

    @classmethod
    def connect(cls, address: str, *, timeout: float = 30.0) -> Client:
        deadline = time.monotonic() + timeout
        while True:
            try:
                return cls(_ConnClient(address, family="AF_UNIX"))
            except (FileNotFoundError, ConnectionRefusedError):
                if time.monotonic() > deadline:
                    raise RpcTimeout(f"no server at {address} within {timeout} s") from None
                time.sleep(0.01)

    def call(self, value: Any = None, *, timeout: float | None = 60.0, copy: bool = False) -> Reply:
        """Send ``value``, wait for the handler's result. ``copy=True`` returns own tensors (one copy each)."""
        with self._lock:
            if self._ep.closed:
                raise RpcClosed("connection is closed")
            self._next += 1
            cid = self._next
            self._ep.send({"t": "call", "id": cid}, value)
            while True:
                msg = self._ep.recv(timeout)
                if msg is None:
                    self._abandoned.add(cid)
                    raise RpcTimeout(f"no reply to call {cid} within {timeout} s")
                mid = msg.get("id")
                if mid in self._abandoned and mid != cid:
                    self._abandoned.discard(mid)
                    self._ep.release_remote(msg.get("slots", []))
                    continue
                if mid != cid or msg.get("t") not in ("result", "error"):
                    raise RpcError(f"reply to call {mid!r} while waiting for {cid}")
                break
            if msg["t"] == "error":
                raise RemoteError(str(msg.get("type")), str(msg.get("message")), str(msg.get("traceback")))
            reply = Reply(self, self._ep.value_of(msg), msg.get("slots", []))
        if copy:
            with reply:
                return Reply(self, _clone_tensors(reply.value), [])
        return reply

    @property
    def pools_added(self) -> int:
        return self._ep.outbox.added

    def close(self) -> None:
        self._ep.close()

    def __enter__(self) -> Client:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


class Server:
    """Serves one client connection at a time, calls in order."""

    def __init__(self, listener: Listener, handler: Callable[[Any], Any]) -> None:
        self.listener = listener
        self.handler = handler
        self.calls = 0
        self._stop = threading.Event()

    def serve_connection(self, conn: Connection) -> None:
        ep = _Endpoint(conn)
        try:
            while not self._stop.is_set():
                try:
                    msg = ep.recv(0.2)
                except RpcClosed:
                    return
                if msg is None:
                    continue
                if msg.get("t") != "call":
                    raise RpcError(f"unexpected message {msg.get('t')!r}")
                cid = msg["id"]
                try:
                    result = self.handler(ep.value_of(msg))
                except Exception as exc:
                    ep.release_remote(msg.get("slots", []))
                    err = {"t": "error", "id": cid, "type": type(exc).__name__, "message": str(exc)}
                    ep._send_raw(b"J" + json.dumps({**err, "traceback": traceback.format_exc()}).encode())
                    continue
                ep.release_remote(msg.get("slots", []))  # the caller's slot: the handler is done with it
                self.calls += 1
                try:
                    ep.send({"t": "result", "id": cid}, result)
                except RpcError as exc:
                    err = {"t": "error", "id": cid, "type": "RpcError", "message": str(exc), "traceback": ""}
                    ep._send_raw(b"J" + json.dumps(err).encode())
        finally:
            ep.close()

    def serve_forever(self) -> None:
        while not self._stop.is_set():
            try:
                conn = self.listener.accept()
            except OSError:
                return
            self.serve_connection(conn)

    def stop(self) -> None:
        self._stop.set()
        self.listener.close()


__all__ = [
    "Client",
    "RemoteError",
    "Reply",
    "RpcClosed",
    "RpcError",
    "RpcTimeout",
    "Server",
    "flatten",
    "unflatten",
]
