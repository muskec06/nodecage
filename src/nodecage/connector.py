# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2026 muskec06
"""Unix sockets for sandboxed plugins, opened by the host.

A restricted plugin may not create Unix sockets (seccomp): with one it could reach any socket on the
machine (the session D-Bus, docker.sock, X11), which Landlock does not mediate. The sockets it needs
(its output topics and service socket to listen on, its input topics and the VRAM broker to connect
to) are opened by the host and handed over as file descriptors through a socketpair inherited at
start. The host serves only the addresses in the plugin's own wiring, so a plugin cannot subscribe to
topics it was not wired to either.

Plugin side: :func:`connect` and :func:`listen` (plain sockets when no channel is installed, i.e.
unsandboxed plugins and the host itself). Host side: :class:`Gate`.
"""

from __future__ import annotations

import errno
import json
import os
import socket
import stat
import threading
from collections.abc import Callable, Iterable, Mapping
from multiprocessing.connection import Client, Connection, Listener
from typing import Any

MAX_REQUEST = 4096

_channel: socket.socket | None = None
_lock = threading.Lock()


def install(fd: int) -> None:
    """Use the host channel on ``fd`` for every later :func:`connect` / :func:`listen`."""
    global _channel
    _channel = socket.socket(fileno=fd)


def installed() -> bool:
    return _channel is not None


def _request(op: str, path: str) -> socket.socket:
    assert _channel is not None
    with _lock:
        _channel.sendall(json.dumps({"op": op, "path": path}).encode())
        msg, fds, _, _ = socket.recv_fds(_channel, MAX_REQUEST, 1)
    if not msg:
        for fd in fds:
            os.close(fd)
        raise ConnectionRefusedError(errno.ECONNREFUSED, "host channel closed")
    reply = json.loads(msg)
    if not reply.get("ok") or not fds:
        for fd in fds:
            os.close(fd)
        code = int(reply.get("errno", errno.EACCES))
        raise OSError(code, f"{op} {path}: {reply.get('error', os.strerror(code))}")  # e.g. FileNotFoundError
    return socket.socket(fileno=fds[0])


def connect(path: str) -> Connection:
    """A connection to the Unix socket at ``path`` (raises like ``Client``: FileNotFoundError, ...)."""
    if _channel is None:
        return Client(path, family="AF_UNIX")
    return Connection(_request("connect", path).detach())


class FdListener:
    """The part of ``multiprocessing.connection.Listener`` that nodecage uses, over a given socket."""

    def __init__(self, sock: socket.socket, address: str) -> None:
        self._sock = sock
        self.address = address

    def accept(self) -> Connection:
        conn, _ = self._sock.accept()
        return Connection(conn.detach())

    def close(self) -> None:
        try:
            self._sock.shutdown(socket.SHUT_RDWR)  # wakes a thread blocked in accept()
        except OSError:
            pass
        self._sock.close()


def listen(path: str) -> Listener | FdListener:
    """A listening Unix socket at ``path`` (a stale socket file is replaced)."""
    if _channel is None:
        if os.path.exists(path):
            os.unlink(path)  # stale socket from a crashed run
        return Listener(path, family="AF_UNIX")
    return FdListener(_request("listen", path), path)


def _connect_nofollow(path: str) -> socket.socket:
    """Connect to the socket file at ``path`` itself. run_dir is writable by plugins: a plugin could
    replace a topic socket by a symlink to the session bus and have the host connect there. On Linux
    the file is opened with O_PATH|O_NOFOLLOW, checked to be a socket and connected through its
    /proc/self/fd link, so no swap between check and connect can redirect it."""
    o_path = getattr(os, "O_PATH", 0)
    if o_path and os.path.isdir("/proc/self/fd"):
        fd = os.open(path, o_path | os.O_NOFOLLOW | os.O_CLOEXEC)  # ELOOP on a symlink
        try:
            if not stat.S_ISSOCK(os.fstat(fd).st_mode):
                raise OSError(errno.ECONNREFUSED, f"{path} is not a socket")
            target = f"/proc/self/fd/{fd}"
            sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            try:
                sock.connect(target)
            except OSError:
                sock.close()
                raise
            return sock
        finally:
            os.close(fd)
    if not stat.S_ISSOCK(os.lstat(path).st_mode):
        raise OSError(errno.ECONNREFUSED, f"{path} is not a socket")
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        sock.connect(path)
    except OSError:
        sock.close()
        raise
    return sock


class Gate:
    """Host side of one plugin's channel: answers connect/listen requests for the permitted paths."""

    def __init__(
        self,
        name: str,
        listen: Iterable[str],
        connect: Iterable[str],
        providers: Mapping[str, Callable[[], socket.socket]] | None = None,
    ) -> None:
        """``providers``: paths whose connection the host makes itself (the broker binds it to this plugin)."""
        self.name = name
        self.listen = set(listen)
        self.providers = dict(providers or {})
        self.connect = set(connect) | self.listen | set(self.providers)  # a publisher wakes its own accept thread
        self._host, child = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
        self.child_fd = child.detach()  # inherited by the plugin (pass_fds), closed here after spawn
        self._thread = threading.Thread(target=self._serve, name=f"nodecage-gate-{name}", daemon=True)

    def start(self) -> None:
        os.close(self.child_fd)
        self._thread.start()

    def close(self) -> None:
        try:
            self._host.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        self._host.close()

    def _serve(self) -> None:
        while True:
            try:
                raw = self._host.recv(MAX_REQUEST)
            except OSError:
                return
            if not raw:
                return  # plugin gone
            sock: socket.socket | None = None
            try:
                req = json.loads(raw)
                op, path = req["op"], req["path"]
                sock = self._open(op, path)
                reply: dict[str, Any] = {"ok": True}
            except OSError as exc:
                reply = {"ok": False, "errno": exc.errno or errno.EACCES, "error": exc.strerror or str(exc)}
            except Exception as exc:  # malformed request: answer, keep serving
                reply = {"ok": False, "errno": errno.EINVAL, "error": f"bad request: {exc}"}
            try:
                data = json.dumps(reply).encode()
                if sock is not None:
                    socket.send_fds(self._host, [data], [sock.fileno()])
                else:
                    self._host.send(data)
            except OSError:
                return
            finally:
                if sock is not None:
                    sock.close()

    def _open(self, op: str, path: str) -> socket.socket:
        if not isinstance(path, str):
            raise OSError(errno.EINVAL, "path must be a string")
        if op == "connect":
            if path not in self.connect:
                raise OSError(errno.EACCES, f"{self.name} is not wired to {path}")
            if path in self.providers:
                return self.providers[path]()
            return _connect_nofollow(path)
        if op == "listen":
            if path not in self.listen:
                raise OSError(errno.EACCES, f"{self.name} may not listen on {path}")
            try:
                if not stat.S_ISDIR(os.lstat(path).st_mode):
                    os.unlink(path)  # stale socket, or whatever a plugin left there
            except FileNotFoundError:
                pass
            sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            try:
                sock.bind(path)
                sock.listen(64)
            except OSError:
                sock.close()
                raise
            return sock
        raise OSError(errno.EINVAL, f"unknown operation {op!r}")


__all__ = ["FdListener", "Gate", "connect", "install", "installed", "listen"]
