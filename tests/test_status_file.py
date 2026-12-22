# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2026 muskec06
"""The plugin's status file is written by two threads; neither may fail on the other's write."""

from __future__ import annotations

import json
import threading
from pathlib import Path

from nodecage.plugin import _write_status_file  # pyright: ignore[reportPrivateUsage]


def test_concurrent_status_writes(tmp_path: Path) -> None:
    path = tmp_path / "status.json"
    errors: list[BaseException] = []

    def writer(n: int) -> None:
        try:
            for i in range(300):
                _write_status_file(path, {"writer": n, "i": i})
        except BaseException as e:  # noqa: BLE001 - collected for the assert
            errors.append(e)

    threads = [threading.Thread(target=writer, args=(n,)) for n in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == []
    assert json.loads(path.read_text())["i"] == 299
