# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2026 muskec06
import os
import shutil
import tempfile
from collections.abc import Iterator
from pathlib import Path

import pytest


def _cuda_available() -> bool:
    try:
        import torch
    except ImportError:
        return False
    return torch.cuda.is_available()


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    if _cuda_available():
        return
    skip = pytest.mark.skip(reason="needs CUDA (run on the GPU machine)")
    for item in items:
        if "gpu" in item.keywords:
            item.add_marker(skip)


@pytest.fixture
def tmp_path() -> Iterator[Path]:
    """Short temporary directory: Unix socket paths are limited to ~104 bytes on macOS,
    and pytest's default tmp_path there is longer than that."""
    base = "/tmp" if os.path.isdir("/tmp") else None
    path = Path(tempfile.mkdtemp(prefix="nc-", dir=base))
    try:
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)
