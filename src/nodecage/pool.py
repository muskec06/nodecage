# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2026 muskec06
"""Buffer pool shared once between processes; frames then move as descriptors.

The owner process creates the pool and drives the slot state machine:

    EMPTY -> WRITING -> PUBLISHED -> FREE -> WRITING -> ...
            acquire()   publish()    release()   acquire()
    WRITING -> FREE with abandon() (written but not published)

Other processes ``BufferPool.attach(handle)`` and only read published slots.

A typed pool (``BufferPool(shape, dtype)``) carries one dtype; a message may use a
smaller shape. A flexible pool (``BufferPool.flexible(capacity_bytes)``) holds raw
bytes: every message names its own shape and dtype in the descriptor, as long as it
fits the slot (ComfyUI tensors change shape and type from call to call).
Backends:
  shm   host memory in one block (stdlib; torch optional). On Linux an anonymous memfd, sealed
        against resizing and handed to peers as a file descriptor (SCM_RIGHTS, see send_fds):
        it has no name in /dev/shm, so a sandboxed plugin cannot open or truncate pools it was
        not given, and a receiver never maps a block that can shrink under it (SIGBUS).
        Elsewhere a named multiprocessing.shared_memory block.
  cuda  one device allocation exported with CUDA IPC (needs torch with CUDA)
"""

from __future__ import annotations

import mmap
import os
import secrets
import socket
import sys
from dataclasses import dataclass
from enum import IntEnum
from multiprocessing import resource_tracker, shared_memory
from typing import Any

from . import dtypes, wire
from .descriptor import Descriptor

BACKENDS = ("shm", "cuda")
ALIGN = 256  # flexible slots start on this boundary (any dtype view, CUDA-friendly)


class PoolError(RuntimeError):
    pass


class SlotStateError(PoolError):
    pass


class SlotState(IntEnum):
    EMPTY = 0
    WRITING = 1
    PUBLISHED = 2
    FREE = 3


@dataclass(frozen=True)
class PoolHandle:
    """Picklable description of a pool; sent once to each attaching process."""

    pool_id: int
    shape: tuple[int, ...]
    dtype: str
    slots: int
    backend: str
    ref: Any  # shm: ("memfd", nbytes) with the fd sent alongside, or a block name; cuda: ("cuda", fields)
    flexible: bool = False


def handle_fds(handle: Any) -> int:
    """How many descriptors follow a pool handle on the wire."""
    return ref_fds(handle.ref) if isinstance(handle, PoolHandle) and handle.backend == "shm" else 0


def _open_shm(name: str) -> shared_memory.SharedMemory:
    """Attach without letting this process's resource tracker unlink the owner's block."""
    name = wire.shm_name(name)
    if sys.version_info >= (3, 13):
        return shared_memory.SharedMemory(name=name, track=False)
    shm = shared_memory.SharedMemory(name=name)
    try:
        resource_tracker.unregister(shm._name, "shared_memory")  # type: ignore[attr-defined]
    except Exception:  # pragma: no cover - best effort, tracker internals vary
        pass
    return shm


MEMFD = sys.platform == "linux" and hasattr(os, "memfd_create")
# fcntl constants (linux/fcntl.h); not every Python build exports them
F_ADD_SEALS, F_GET_SEALS = 1033, 1034
F_SEAL_SEAL, F_SEAL_SHRINK, F_SEAL_GROW = 1, 2, 4
FD_TIMEOUT = 10.0  # seconds a receiver waits for the descriptors that follow a handle


class _Memfd:
    """An anonymous shared block: what SharedMemory offers nodecage, without a name."""

    def __init__(self, fd: int, size: int) -> None:
        self.fd, self.size, self.name = fd, size, None
        self._mm = mmap.mmap(fd, size)
        self.buf: memoryview | None = memoryview(self._mm)

    @classmethod
    def create(cls, size: int) -> _Memfd:
        import fcntl

        fd = os.memfd_create("nodecage", os.MFD_CLOEXEC | os.MFD_ALLOW_SEALING)
        try:
            os.ftruncate(fd, size)
            fcntl.fcntl(fd, F_ADD_SEALS, F_SEAL_SHRINK | F_SEAL_GROW | F_SEAL_SEAL)
            return cls(fd, size)
        except BaseException:
            os.close(fd)
            raise

    @classmethod
    def attach(cls, fd: int, need: int) -> _Memfd:
        """Map a block received from a peer; it must be a memfd sealed against shrinking."""
        import fcntl

        try:
            seals = fcntl.fcntl(fd, F_GET_SEALS)  # EINVAL for anything but a memfd
            size = os.fstat(fd).st_size
            if not seals & F_SEAL_SHRINK:
                raise PoolError("shared block is not sealed against shrinking")
            if size < need:
                raise PoolError("shared block is smaller than the handle says")
            return cls(fd, size)
        except OSError as exc:
            os.close(fd)
            raise PoolError(f"not a nodecage memory block: {exc}") from None
        except PoolError:
            os.close(fd)
            raise

    def close(self) -> None:
        """Like SharedMemory.close: BufferError while views exist (the mapping then goes away with
        them); the descriptor is closed either way."""
        try:
            if self.buf is not None:
                self.buf.release()
                self.buf = None
            self._mm.close()
        finally:
            if self.fd >= 0:
                os.close(self.fd)
                self.fd = -1

    def unlink(self) -> None:
        pass  # nothing to unlink: gone with the last descriptor and mapping


def new_block(size: int, prefix: str) -> Any:
    """A writable shared block: memfd on Linux, else a named block ``<prefix><random>``."""
    if MEMFD:
        return _Memfd.create(size)
    return shared_memory.SharedMemory(create=True, size=size, name=f"{prefix}{secrets.token_hex(6)}")


def block_ref(block: Any) -> Any:
    return ("memfd", block.size) if isinstance(block, _Memfd) else block.name


def block_fds(block: Any) -> list[int]:
    return [block.fd] if isinstance(block, _Memfd) else []


def ref_fds(ref: Any) -> int:
    """How many descriptors follow a message carrying ``ref``."""
    return 1 if isinstance(ref, tuple) and len(ref) == 2 and ref[0] == "memfd" else 0


def open_block(ref: Any, fds: list[int], need: int = 0) -> Any:
    """Attach a block named by ``ref`` (and ``fds``, for a memfd); at least ``need`` bytes."""
    if ref_fds(ref):
        if len(fds) != 1:
            raise PoolError("memory block descriptor missing")
        return _Memfd.attach(fds[0], max(need, int(ref[1]) if isinstance(ref[1], int) else 0))
    if MEMFD:  # a named /dev/shm file from a peer could be truncated under us (SIGBUS)
        raise PoolError("only sealed memfd blocks are accepted on this platform")
    shm = _open_shm(ref)
    if shm.size < need:
        shm.close()
        raise PoolError("shared block is smaller than the handle says")
    return shm


def send_fds(conn: Any, fds: list[int]) -> None:
    """Send descriptors right after a message on a multiprocessing Connection (Unix socket); the
    peer takes them with recv_fds before reading anything else. Callers hold their send lock."""
    if not fds:
        return
    with socket.socket(fileno=os.dup(conn.fileno())) as s:
        socket.send_fds(s, [b"F"], fds)


def recv_fds(conn: Any, n: int, timeout: float = FD_TIMEOUT) -> list[int]:
    """The ``n`` descriptors that follow the message just read (exactly ``n``, else PoolError)."""
    if n == 0:
        return []
    if not conn.poll(timeout):
        raise PoolError("peer announced a memory block but sent no descriptor")
    with socket.socket(fileno=os.dup(conn.fileno())) as s:
        msg, fds, _, _ = socket.recv_fds(s, 1, n)
    if msg != b"F" or len(fds) != n:
        for fd in fds:
            os.close(fd)
        raise PoolError(f"expected {n} memory block descriptor(s), got {len(fds)}")
    return fds


def send_pool(conn: Any, pool: BufferPool) -> None:
    """Share ``pool`` over a multiprocessing Connection on a Unix socket (Pipe() included)."""
    conn.send(pool.export())
    send_fds(conn, pool.export_fds())


def recv_pool(conn: Any) -> BufferPool:
    """The other end of :func:`send_pool`."""
    handle = conn.recv()
    return BufferPool.attach(handle, recv_fds(conn, handle_fds(handle)))


def local_fds(pool: BufferPool) -> list[int]:
    """Duplicates of ``pool``'s descriptors, to attach it a second time in this process (tests)."""
    return [os.dup(fd) for fd in pool.export_fds()]


def _export_cuda(base: Any) -> tuple[Any, ...]:
    """A CUDA pool's handle as plain data (no callables, no torch classes): ``("cuda", fields)``.
    The receiver unpickles only data and calls torch's rebuild function itself, after checking."""
    from torch.multiprocessing.reductions import reduce_tensor

    a: Any = reduce_tensor(base)[1]
    # a: tensor_cls, size, stride, offset, storage_cls, dtype, device, handle, size_bytes,
    #    offset_bytes, requires_grad, ref_counter_handle, ref_counter_offset, event_handle, event_sync
    return (
        "cuda",
        (
            list(a[1]),
            list(a[2]),
            int(a[3]),
            str(a[5]).removeprefix("torch."),
            int(a[6]),
            bytes(a[7]),
            int(a[8]),
            int(a[9]),
            bytes(a[11]),
            int(a[12]),
            None if a[13] is None else bytes(a[13]),
            bool(a[14]),
        ),
    )


def _attach_cuda(ref: Any, shape: tuple[int, ...], dtype: Any) -> Any:
    """Open a peer's CUDA allocation from its handle fields (_export_cuda), checking what it claims
    first: a contiguous tensor of the pool's shape and dtype at offset 0, well-typed handles, and
    that the bytes it covers lie inside the device allocation the IPC handle really maps."""
    import torch
    from torch.multiprocessing.reductions import rebuild_cuda_tensor

    try:
        kind, f = ref
        size, stride, offset, dt, device, handle, size_bytes, offset_bytes, rc_handle, rc_offset, ev, sync = f
    except (TypeError, ValueError):
        raise PoolError("bad cuda pool handle") from None
    want_stride: list[int] = []
    n = 1
    for d in reversed(shape):
        want_stride.insert(0, n)
        n *= d
    nbytes = n * dtype.itemsize

    def ints(*xs: Any) -> bool:
        return all(type(x) is int for x in xs)

    ok = (
        kind == "cuda"
        and isinstance(size, list | tuple)
        and isinstance(stride, list | tuple)
        and ints(*size, *stride)
        and tuple(size) == tuple(shape)
        and tuple(stride) == tuple(want_stride)
        and ints(offset, device, size_bytes, offset_bytes, rc_offset)
        and offset == 0
        and 0 <= device < 1024
        and dt == str(dtype).removeprefix("torch.")
        and size_bytes >= nbytes
        and offset_bytes >= 0
        and rc_offset >= 0
        and isinstance(handle, bytes)
        and isinstance(rc_handle, bytes)
        and (ev is None or isinstance(ev, bytes))
        and type(sync) is bool
    )
    if not ok:
        raise PoolError("cuda pool handle does not match the pool's shape and dtype")
    args = (
        torch.Tensor, torch.Size(size), tuple(stride), 0, torch.storage.TypedStorage, dtype, device,
        handle, size_bytes, offset_bytes, False, rc_handle, rc_offset, ev, sync,
    )  # fmt: skip
    base = rebuild_cuda_tensor(*args)
    lo, span = _cuda_address_range(base.data_ptr())
    if base.data_ptr() + nbytes > lo + span:
        raise PoolError("cuda pool handle claims more memory than its allocation holds")
    return base


def _cuda_address_range(ptr: int) -> tuple[int, int]:
    """Base and size of the device allocation that contains ``ptr`` (cuMemGetAddressRange)."""
    import ctypes

    try:
        lib = ctypes.CDLL("libcuda.so.1")
        fn = lib.cuMemGetAddressRange_v2
    except (OSError, AttributeError):
        raise PoolError("cannot check a cuda pool handle: libcuda not found") from None
    base, size = ctypes.c_uint64(), ctypes.c_size_t()
    rc = fn(ctypes.byref(base), ctypes.byref(size), ctypes.c_uint64(ptr))
    if rc != 0:
        raise PoolError(f"cannot check a cuda pool handle: cuMemGetAddressRange error {rc}")
    return base.value, size.value


class BufferPool:
    def __init__(
        self,
        shape: tuple[int, ...],
        dtype: str = "uint8",
        slots: int = 4,
        backend: str = "shm",
        *,
        device: str = "cuda",
        _flexible: bool = False,
        _handle: PoolHandle | None = None,
        _fds: list[int] | None = None,
    ) -> None:
        if backend not in BACKENDS:
            raise ValueError(f"backend must be one of {BACKENDS}, got {backend!r}")
        if not 1 <= slots <= 0xFFFF:
            raise ValueError(f"slots must be in 1..65535, got {slots}")
        self.shape = tuple(int(d) for d in shape)
        self.dtype = dtypes.check(dtype)
        self.slots = slots
        self.backend = backend
        self.is_flexible = _flexible
        self.device = device if backend == "cuda" else "cpu"
        self.slot_nbytes = dtypes.nbytes(self.shape, self.dtype)
        if self.slot_nbytes == 0:
            raise ValueError("slot size is zero")
        self.owner = _handle is None
        self.id = secrets.randbits(32) if _handle is None else _handle.pool_id
        self._states = [SlotState.EMPTY] * slots
        self._seq = 0
        self._shm: Any = None  # _Memfd or shared_memory.SharedMemory
        self._base: Any = None  # torch tensor of shape (slots, *shape), if torch is used
        self._exported: Any = None
        self._closed = False

        if backend == "shm":
            if self.owner:
                self._shm = new_block(self.slot_nbytes * slots, f"nc_{self.id:08x}_")
            else:
                assert _handle is not None
                self._shm = open_block(_handle.ref, list(_fds or []), self.slot_nbytes * slots)
        else:
            import torch

            if self.owner:
                if not torch.cuda.is_available():
                    raise PoolError("cuda backend requested but CUDA is not available")
                self._base = torch.empty((slots, *self.shape), dtype=dtypes.to_torch(self.dtype), device=device)
            else:
                assert _handle is not None
                self._base = _attach_cuda(_handle.ref, (slots, *self.shape), dtypes.to_torch(self.dtype))

    @classmethod
    def flexible(cls, capacity: int, slots: int = 4, backend: str = "shm", *, device: str = "cuda") -> BufferPool:
        """Pool of raw slots of at least ``capacity`` bytes; each message names its own shape and dtype."""
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        nbytes = -(-int(capacity) // ALIGN) * ALIGN
        return cls((nbytes,), "uint8", slots, backend, device=device, _flexible=True)

    @property
    def capacity(self) -> int:
        """Bytes one slot holds."""
        return self.slot_nbytes

    def fits(self, shape: tuple[int, ...], dtype: str | None = None) -> bool:
        dtype = self.dtype if dtype is None else dtype
        if dtype != self.dtype and not self.is_flexible:
            return False
        return dtypes.nbytes(tuple(shape), dtype) <= self.slot_nbytes

    # ------------------------------------------------------------------ sharing

    def export(self) -> PoolHandle:
        self._check_open()
        if self.backend == "shm":
            assert self._shm is not None
            ref: Any = block_ref(self._shm)
        else:
            if self._exported is None:
                self._exported = _export_cuda(self._base)
            ref = self._exported
        return PoolHandle(self.id, self.shape, self.dtype, self.slots, self.backend, ref, self.is_flexible)

    def export_fds(self) -> list[int]:
        """Descriptors to send right after the handle from export() (send_fds); [] if none."""
        self._check_open()
        return block_fds(self._shm) if self._shm is not None else []

    @classmethod
    def attach(cls, handle: PoolHandle, fds: list[int] | None = None) -> BufferPool:
        """``fds``: the descriptors that came with the handle (recv_fds(conn, handle_fds(handle)));
        they belong to the pool from here on, also when attaching fails."""
        try:  # checks that could fail before the descriptors are taken over
            if not isinstance(handle, PoolHandle):
                raise PoolError(f"not a pool handle: {type(handle).__name__}")
            if handle.backend not in BACKENDS or not isinstance(handle.slots, int) or not 1 <= handle.slots <= 0xFFFF:
                raise PoolError("bad pool handle")
            if dtypes.nbytes(tuple(int(d) for d in handle.shape), dtypes.check(handle.dtype)) <= 0:
                raise PoolError("bad pool handle: empty slot")
        except Exception as exc:
            for fd in fds or []:
                os.close(fd)
            raise exc if isinstance(exc, PoolError) else PoolError(f"bad pool handle: {exc}") from None
        h = handle
        return cls(h.shape, h.dtype, h.slots, h.backend, _flexible=h.flexible, _handle=h, _fds=fds)

    # ------------------------------------------------------------- state machine

    def state(self, slot: int) -> SlotState:
        self._check_slot(slot)
        return self._states[slot]

    def acquire(self, slot: int | None = None) -> int:
        """Reserve a slot for writing. Writing a slot that is in flight is an error."""
        self._check_owner()
        if slot is None:
            for i, s in enumerate(self._states):
                if s in (SlotState.EMPTY, SlotState.FREE):
                    slot = i
                    break
            else:
                raise SlotStateError("no free slot")
        self._move(slot, (SlotState.EMPTY, SlotState.FREE), SlotState.WRITING)
        return slot

    def publish(self, slot: int, shape: tuple[int, ...] | None = None, dtype: str | None = None) -> Descriptor:
        """Mark a written slot as readable and return its descriptor.

        ``dtype`` other than the pool's is allowed in a flexible pool only.
        For the cuda backend the caller must have synchronised the writing stream.
        """
        self._check_owner()
        shape = self.shape if shape is None else tuple(int(d) for d in shape)
        dtype = self.dtype if dtype is None else dtypes.check(dtype)
        if dtype != self.dtype and not self.is_flexible:
            raise PoolError(f"dtype {dtype} in a {self.dtype} pool (use BufferPool.flexible)")
        if dtypes.nbytes(shape, dtype) > self.slot_nbytes:
            raise PoolError(
                f"{dtype}{list(shape)} needs {dtypes.nbytes(shape, dtype)} bytes; a slot holds {self.slot_nbytes}"
            )
        self._move(slot, (SlotState.WRITING,), SlotState.PUBLISHED)
        self._seq += 1
        return Descriptor(pool=self.id, slot=slot, shape=shape, dtype=dtype, seq=self._seq)

    def release(self, slot: int) -> None:
        """All readers are done with a published slot; it may be written again."""
        self._check_owner()
        self._move(slot, (SlotState.PUBLISHED,), SlotState.FREE)

    def abandon(self, slot: int) -> None:
        """Give back a slot that was acquired but will not be published."""
        self._check_owner()
        self._move(slot, (SlotState.WRITING,), SlotState.FREE)

    def _move(self, slot: int, allowed: tuple[SlotState, ...], new: SlotState) -> None:
        self._check_open()
        self._check_slot(slot)
        cur = self._states[slot]
        if cur not in allowed:
            raise SlotStateError(f"slot {slot}: cannot go {cur.name} -> {new.name}")
        self._states[slot] = new

    # -------------------------------------------------------------------- access

    def buffer(self, slot: int) -> memoryview:
        """Raw bytes of a whole slot (shm backend only; no torch needed)."""
        self._check_open()
        self._check_slot(slot)
        if self._shm is None:
            raise PoolError("buffer() is only available for the shm backend")
        buf = self._shm.buf
        assert buf is not None
        start = slot * self.slot_nbytes
        return buf[start : start + self.slot_nbytes]

    def tensor(self, slot: int, shape: tuple[int, ...] | None = None, dtype: str | None = None) -> Any:
        """Writable torch view of a slot: the whole slot, or the first bytes as ``dtype[shape]``."""
        self._check_open()
        self._check_slot(slot)
        if shape is None and dtype is None:
            return self._torch_base()[slot]
        shape = self.shape if shape is None else tuple(int(d) for d in shape)
        dtype = self.dtype if dtype is None else dtypes.check(dtype)
        if not self.fits(shape, dtype):
            raise PoolError(f"{dtype}{list(shape)} does not fit a slot of {self.slot_nbytes} bytes ({self.dtype})")
        return self._typed(slot, shape, dtype)

    def tensor_at(self, slot: int, offset: int, shape: tuple[int, ...], dtype: str) -> Any:
        """Writable view of ``dtype[shape]`` at byte ``offset`` of a flexible slot (several tensors per slot)."""
        self._check_open()
        self._check_slot(slot)
        return self._at(slot, offset, tuple(int(d) for d in shape), dtypes.check(dtype))

    def view_at(self, slot: int, offset: int, shape: tuple[int, ...], dtype: str) -> Any:
        """Read view for a reference received from the owner; every field is validated."""
        self._check_open()
        if not isinstance(slot, int) or not isinstance(offset, int):
            raise PoolError("slot and offset must be integers")
        self._check_slot(slot)
        if not all(isinstance(d, int) and d >= 0 for d in shape):
            raise PoolError(f"bad shape {shape!r}")
        return self._at(slot, offset, tuple(shape), dtypes.check(dtype))

    def _at(self, slot: int, offset: int, shape: tuple[int, ...], dtype: str) -> Any:
        if not self.is_flexible:
            raise PoolError("offset views need a flexible pool")
        n = dtypes.nbytes(shape, dtype)
        if offset < 0 or offset % ALIGN or offset + n > self.slot_nbytes:
            raise PoolError(f"{dtype}{list(shape)} at offset {offset} is outside a {self.slot_nbytes} byte slot")
        flat = self._torch_base()[slot]
        return flat[offset : offset + n].view(dtypes.to_torch(dtype)).view(shape)

    def read(self, desc: Descriptor) -> memoryview:
        """Bytes named by a descriptor (shm backend only)."""
        self._validate(desc)
        return self.buffer(desc.slot)[: desc.nbytes]

    def view(self, desc: Descriptor) -> Any:
        """Torch view of the data a descriptor names. No copy."""
        self._validate(desc)
        return self._typed(desc.slot, desc.shape, desc.dtype)

    def _typed(self, slot: int, shape: tuple[int, ...], dtype: str) -> Any:
        flat = self._torch_base()[slot].reshape(-1)
        if dtype == self.dtype:
            n = 1
            for d in shape:
                n *= d
            return flat[:n].view(shape)
        return flat[: dtypes.nbytes(shape, dtype)].view(dtypes.to_torch(dtype)).view(shape)

    def _validate(self, desc: Descriptor) -> None:
        self._check_open()
        if desc.pool != self.id:
            raise PoolError(f"descriptor is for pool {desc.pool:08x}, this is {self.id:08x}")
        self._check_slot(desc.slot)
        if desc.dtype != self.dtype and not self.is_flexible:
            raise PoolError(f"descriptor dtype {desc.dtype} != pool dtype {self.dtype}")
        if desc.nbytes > self.slot_nbytes:
            raise PoolError("descriptor names more bytes than a slot holds")

    def _torch_base(self) -> Any:
        if self._base is None:
            import torch

            assert self._shm is not None
            flat = torch.frombuffer(
                self._shm.buf,
                dtype=dtypes.to_torch(self.dtype),
                count=self.slot_nbytes * self.slots // dtypes.itemsize(self.dtype),
            )
            self._base = flat.view(self.slots, *self.shape)
        return self._base

    # ----------------------------------------------------------------- lifetime

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._base = None
        self._exported = None
        if self._shm is not None:
            try:
                self._shm.close()
            except BufferError:
                pass  # caller still holds views; the mapping goes away with them
            if self.owner:
                try:
                    self._shm.unlink()
                except FileNotFoundError:
                    pass

    def __enter__(self) -> BufferPool:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def _check_open(self) -> None:
        if self._closed:
            raise PoolError("pool is closed")

    def _check_owner(self) -> None:
        if not self.owner:
            raise PoolError("only the owning process writes; attached pools are read-only")

    def _check_slot(self, slot: int) -> None:
        if not 0 <= slot < self.slots:
            raise PoolError(f"slot {slot} out of range 0..{self.slots - 1}")
