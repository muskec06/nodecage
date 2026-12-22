# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2026 muskec06
import pytest

from nodecage.descriptor import SIZE, Descriptor, DescriptorError


def test_roundtrip() -> None:
    d = Descriptor(pool=0xDEADBEEF, slot=3, shape=(2160, 3840, 4), dtype="uint8", seq=2**40 + 7)
    raw = d.encode()
    assert len(raw) == SIZE == 52
    assert Descriptor.decode(raw) == d


@pytest.mark.parametrize("shape", [(), (5,), (1, 2, 3, 4, 5, 6, 7, 8)])
def test_roundtrip_ndim(shape: tuple[int, ...]) -> None:
    d = Descriptor(pool=1, slot=0, shape=shape, dtype="bfloat16", seq=0)
    assert Descriptor.decode(d.encode()) == d


def test_size_is_fixed() -> None:
    small = Descriptor(pool=1, slot=0, shape=(1,), dtype="uint8", seq=0).encode()
    big = Descriptor(pool=2**32 - 1, slot=2**16 - 1, shape=(2**32 - 1,) * 8, dtype="float64", seq=2**64 - 1).encode()
    assert len(small) == len(big)


def test_rejects_bad_input() -> None:
    raw = bytearray(Descriptor(pool=1, slot=0, shape=(4,), dtype="uint8", seq=1).encode())
    with pytest.raises(DescriptorError):
        Descriptor.decode(bytes(raw[:-1]))
    bad_magic = b"XXXX" + bytes(raw[4:])
    with pytest.raises(DescriptorError):
        Descriptor.decode(bad_magic)
    raw[4] = 250  # unknown dtype code
    with pytest.raises(DescriptorError):
        Descriptor.decode(bytes(raw))
    with pytest.raises(DescriptorError):
        Descriptor(pool=1, slot=0, shape=(1,) * 9, dtype="uint8", seq=0)
    with pytest.raises(ValueError):
        Descriptor(pool=1, slot=0, shape=(1,), dtype="complex64", seq=0)
