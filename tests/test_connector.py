# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2026 muskec06
"""connector.Gate: the host opens only the sockets in a plugin's wiring, and only real sockets."""

import json
import os
import socket
import sys
from pathlib import Path

import pytest

from nodecage import connector

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="sandbox channel is Linux-only")


def _client(gate: connector.Gate) -> socket.socket:
    child = socket.socket(fileno=os.dup(gate.child_fd))
    gate.start()
    return child


def _ask(chan: socket.socket, op: str, path: str) -> tuple[dict, list[int]]:
    chan.sendall(json.dumps({"op": op, "path": path}).encode())
    msg, fds, _, _ = socket.recv_fds(chan, 4096, 1)
    return json.loads(msg), fds


def test_listen_and_connect_only_wired_paths(tmp_path: Path) -> None:
    out, inp, other = (str(tmp_path / f"{n}.sock") for n in ("out", "in", "other"))
    upstream = socket.socket(socket.AF_UNIX)
    upstream.bind(inp)
    upstream.listen(1)
    stranger = socket.socket(socket.AF_UNIX)
    stranger.bind(other)
    stranger.listen(1)
    gate = connector.Gate("p", listen=[out], connect=[inp])
    chan = _client(gate)
    try:
        reply, fds = _ask(chan, "listen", out)
        assert reply["ok"] and len(fds) == 1
        lst = socket.socket(fileno=fds[0])
        assert lst.getsockname() == out
        reply, fds = _ask(chan, "connect", inp)
        assert reply["ok"] and len(fds) == 1
        socket.socket(fileno=fds[0]).close()
        for op, path in (("connect", other), ("listen", other), ("listen", inp), ("connect", "/run/dbus")):
            reply, fds = _ask(chan, op, path)
            assert not reply["ok"] and reply["errno"] == 13 and fds == [], (op, path)
        lst.close()
    finally:
        chan.close()
        gate.close()
        upstream.close()
        stranger.close()


def test_planted_symlink_is_not_followed(tmp_path: Path) -> None:
    """A plugin can write run_dir: replacing its input socket by a symlink to the session bus must
    not get it a connection to the bus."""
    bus = str(tmp_path / "dbus")
    target = socket.socket(socket.AF_UNIX)
    target.bind(bus)
    target.listen(1)
    inp = str(tmp_path / "in.sock")
    os.symlink(bus, inp)
    gate = connector.Gate("p", listen=[], connect=[inp])
    chan = _client(gate)
    try:
        reply, fds = _ask(chan, "connect", inp)
        assert not reply["ok"] and fds == []
        target.setblocking(False)
        with pytest.raises(BlockingIOError):
            target.accept()  # nobody connected to the "bus"
        missing = str(tmp_path / "gone.sock")
        gate.connect.add(missing)
        reply, _ = _ask(chan, "connect", missing)
        assert reply["errno"] == 2  # FileNotFoundError on the plugin side: it retries, as before
    finally:
        chan.close()
        gate.close()
        target.close()


def test_bad_requests_get_an_answer(tmp_path: Path) -> None:
    gate = connector.Gate("p", listen=[], connect=[])
    chan = _client(gate)
    try:
        for raw in (b"not json", b"[1]", json.dumps({"op": "exec", "path": "/bin/sh"}).encode()):
            chan.sendall(raw)
            msg, fds, _, _ = socket.recv_fds(chan, 4096, 1)
            assert not json.loads(msg)["ok"] and fds == []
    finally:
        chan.close()
        gate.close()


def test_plugin_side_raises_like_client(tmp_path: Path) -> None:
    gate = connector.Gate("p", listen=[], connect=[str(tmp_path / "x.sock")])
    old = connector._channel
    connector.install(os.dup(gate.child_fd))
    gate.start()
    try:
        with pytest.raises(FileNotFoundError):
            connector.connect(str(tmp_path / "x.sock"))
        with pytest.raises(PermissionError):
            connector.connect(str(tmp_path / "y.sock"))
    finally:
        assert connector._channel is not None
        connector._channel.close()
        connector._channel = old
        gate.close()
