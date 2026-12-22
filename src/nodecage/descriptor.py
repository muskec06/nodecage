# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2026 muskec06
"""Fixed-size binary descriptor: the only thing that crosses per frame.

Layout (little endian, 52 bytes):
  magic  4s  b"NCD1"
  dtype  B   wire code from nodecage.dtypes
  ndim   B   0..MAX_NDIM
  slot   H
  pool   I   pool id
  seq    Q   sequence number
  dims   8I  shape, unused entries are 0
"""

from __future__ import annotations

import struct
from dataclasses import dataclass

from . import dtypes

MAGIC = b"NCD1"
MAX_NDIM = 8
_FMT = struct.Struct(f"<4sBBHIQ{MAX_NDIM}I")
SIZE = _FMT.size


class DescriptorError(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class Descriptor:
    pool: int
    slot: int
    shape: tuple[int, ...]
    dtype: str
    seq: int

    def __post_init__(self) -> None:
        dtypes.check(self.dtype)
        if len(self.shape) > MAX_NDIM:
            raise DescriptorError(f"at most {MAX_NDIM} dimensions, got {len(self.shape)}")
        if any(d < 0 or d > 0xFFFFFFFF for d in self.shape):
            raise DescriptorError(f"dimension out of range in {self.shape}")
        if not 0 <= self.slot <= 0xFFFF:
            raise DescriptorError(f"slot out of range: {self.slot}")
        if not 0 <= self.pool <= 0xFFFFFFFF:
            raise DescriptorError(f"pool id out of range: {self.pool}")
        if not 0 <= self.seq <= 0xFFFFFFFFFFFFFFFF:
            raise DescriptorError(f"seq out of range: {self.seq}")

    @property
    def nbytes(self) -> int:
        return dtypes.nbytes(self.shape, self.dtype)

    def encode(self) -> bytes:
        dims = list(self.shape) + [0] * (MAX_NDIM - len(self.shape))
        return _FMT.pack(MAGIC, dtypes.code(self.dtype), len(self.shape), self.slot, self.pool, self.seq, *dims)

    @classmethod
    def decode(cls, data: bytes | bytearray | memoryview) -> Descriptor:
        if len(data) != SIZE:
            raise DescriptorError(f"descriptor must be {SIZE} bytes, got {len(data)}")
        magic, dcode, ndim, slot, pool, seq, *dims = _FMT.unpack(data)
        if magic != MAGIC:
            raise DescriptorError(f"bad magic {magic!r}")
        if ndim > MAX_NDIM:
            raise DescriptorError(f"bad ndim {ndim}")
        try:
            dtype = dtypes.from_code(dcode)
        except ValueError as exc:
            raise DescriptorError(str(exc)) from None
        return cls(pool=pool, slot=slot, shape=tuple(dims[:ndim]), dtype=dtype, seq=seq)
