# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2026 muskec06
"""Element types known to the bus, without importing torch or numpy."""

from __future__ import annotations

# name -> (wire code, itemsize). Codes are part of the descriptor format: never renumber.
DTYPES: dict[str, tuple[int, int]] = {
    "uint8": (1, 1),
    "int8": (2, 1),
    "int16": (3, 2),
    "int32": (4, 4),
    "int64": (5, 8),
    "float16": (6, 2),
    "bfloat16": (7, 2),
    "float32": (8, 4),
    "float64": (9, 8),
    "bool": (10, 1),
}
_BY_CODE = {code: name for name, (code, _) in DTYPES.items()}


def check(name: str) -> str:
    if name not in DTYPES:
        raise ValueError(f"unsupported dtype {name!r}; known: {', '.join(DTYPES)}")
    return name


def code(name: str) -> int:
    return DTYPES[check(name)][0]


def from_code(c: int) -> str:
    try:
        return _BY_CODE[c]
    except KeyError:
        raise ValueError(f"unknown dtype code {c}") from None


def itemsize(name: str) -> int:
    return DTYPES[check(name)][1]


def to_torch(name: str):
    import torch

    return getattr(torch, check(name))


def nbytes(shape: tuple[int, ...], name: str) -> int:
    n = itemsize(name)
    for d in shape:
        if d < 0:
            raise ValueError(f"negative dimension in shape {shape}")
        n *= d
    return n
