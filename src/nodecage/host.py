# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2026 muskec06
"""Host: starts plugins in separate processes, watches them, restarts them.

The host never shares an address space with a plugin, so a plugin crash
(segfault, ``os._exit``, OOM kill) cannot take it down. Per plugin it keeps
only the process handle, a few counters and the last lines of the log at the
last crash; the full log is a file in ``<run_dir>/logs/``.

Layout of ``run_dir``: sockets and ``logs/`` belong to the host; a plugin may write only
``p/<name>/`` (its status file and private ``tmp/``), wiped at every start.

Health: a plugin runtime rewrites ``<run_dir>/p/<name>/status.json`` every
0.2 s. A plugin whose status is older than ``health_timeout`` is killed and
restarted like a crashed one. Restarts back off exponentially
(``backoff_base * 2**n``, capped at ``backoff_max``); the count resets after
``stable_after`` seconds of healthy running. A plugin that exits with code 0
on its own (or was stopped) is not restarted.
"""

from __future__ import annotations

import json
import os
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import threading
import time
from collections import deque
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any

from . import connector
from .broker import Broker
from .bus import _TOPIC
from .manifest import Manifest

TAIL_LINES = 20


# Variables a restricted plugin inherits (exact names or prefixes ending in "_"); anything that
# looks like a credential is dropped even when it matches. More with permissions["env"] (exact names).
ENV_ALLOW = (
    "PATH", "HOME", "USER", "LOGNAME", "LANG", "LANGUAGE", "TZ", "TERM", "TMPDIR", "SHELL",
    "LD_LIBRARY_PATH", "LC_", "XDG_", "PYTHON", "CUDA_", "NVIDIA_", "CUDNN_", "NCCL_", "OMP_", "MKL_",
    "OPENBLAS_", "KMP_", "TORCH_", "PYTORCH_", "HF_", "TRANSFORMERS_", "TOKENIZERS_", "NODECAGE_",
)  # fmt: skip
_SECRET = ("TOKEN", "SECRET", "KEY", "PASSWORD", "PASSWD", "CREDENTIAL", "AUTH", "COOKIE", "SESSION")


def plugin_env(environ: Mapping[str, str], extra: Iterable[str] = ()) -> dict[str, str]:
    """The environment of a restricted plugin: ENV_ALLOW minus secret-looking names, plus ``extra``."""
    out = {}
    for k, v in environ.items():
        allowed = any(k == a or (a.endswith("_") or a == "PYTHON") and k.startswith(a) for a in ENV_ALLOW)
        if allowed and not any(s in k.upper() for s in _SECRET):
            out[k] = v
    for k in extra:
        if k in environ:
            out[k] = environ[k]
    return out


EXIT_SANDBOX_REFUSED = 78  # nodecage.plugin exit code: sandbox mode "require" could not be met


# run_dir is writable by plugins: everything the host opens there is opened relative to a directory
# descriptor, without following symlinks, and only if it is a regular file (a plugin could plant a
# symlink to ~/.bashrc or a FIFO that blocks the host).
_O = {k: getattr(os, k, 0) for k in ("O_NOFOLLOW", "O_CLOEXEC", "O_NONBLOCK", "O_DIRECTORY", "O_BINARY")}
_SAFE_FLAGS = _O["O_NOFOLLOW"] | _O["O_CLOEXEC"] | _O["O_NONBLOCK"] | _O["O_BINARY"]
_POSIX = os.name == "posix"  # elsewhere (portable tests only) no sandbox: plain opens


def _open_dir(directory: Path) -> int:
    return os.open(directory, os.O_RDONLY | _O["O_DIRECTORY"] | _O["O_NOFOLLOW"] | _O["O_CLOEXEC"])


def _open_regular(directory: Path, name: str, flags: int, mode: int = 0o600) -> int:
    if _POSIX:
        dfd = _open_dir(directory)
        try:
            fd = os.open(name, flags | _SAFE_FLAGS, mode, dir_fd=dfd)
        finally:
            os.close(dfd)
    else:
        fd = os.open(directory / name, flags | _SAFE_FLAGS, mode)
    if not stat.S_ISREG(os.fstat(fd).st_mode):
        os.close(fd)
        raise OSError(f"{directory / name} is not a regular file")
    if _POSIX:
        os.set_blocking(fd, True)
    return fd


def plugin_dir(run_dir: str | os.PathLike[str], name: str) -> Path:
    """``<run_dir>/p/<name>``: the plugin's writable directory and the home of its status file."""
    return Path(run_dir) / "p" / name


def _real_dir(path: Path) -> None:
    """Make ``path`` a directory that is not a symlink (a plugin may have planted one in run_dir)."""
    try:
        st = os.lstat(path)
    except FileNotFoundError:
        path.mkdir(mode=0o700)
        return
    if stat.S_ISDIR(st.st_mode):
        return
    path.unlink()
    path.mkdir(mode=0o700)


def _read_small(path: Path, limit: int = 1 << 20) -> bytes | None:
    """Contents of a regular file of at most ``limit`` bytes; None if missing or anything else."""
    try:
        fd = _open_regular(path.parent, path.name, os.O_RDONLY)
    except OSError:
        return None
    try:
        data = os.read(fd, limit + 1)
    finally:
        os.close(fd)
    return data if len(data) <= limit else None


class PluginState(StrEnum):
    STARTING = "starting"
    RUNNING = "running"
    BACKOFF = "backoff"
    STOPPED = "stopped"
    EXITED = "exited"
    FAILED = "failed"


@dataclass
class RestartPolicy:
    backoff_base: float = 0.1
    backoff_max: float = 10.0
    max_restarts: int | None = 20  # consecutive, without a stable period in between
    stable_after: float = 10.0
    health_timeout: float = 5.0
    start_timeout: float = 30.0


@dataclass
class Plugin:
    name: str
    entry: str
    inputs: list[str]
    outputs: dict[str, dict[str, Any]]
    args: dict[str, Any]
    policy: RestartPolicy
    state: PluginState = PluginState.STARTING
    proc: subprocess.Popen[bytes] | None = None
    started_at: float = 0.0
    restarts: int = 0  # total
    consecutive: int = 0
    next_start: float = 0.0
    last_exit: int | None = None
    last_reason: str = ""
    crash_tail: deque[str] = field(default_factory=lambda: deque(maxlen=TAIL_LINES))
    input_specs: dict[str, dict[str, Any]] = field(default_factory=dict)  # topic -> expected shape/dtype
    vram_mb: int = 0
    permissions: dict[str, Any] | None = None  # None: unsandboxed
    service: bool = False  # request/response plugin (nodecage.rpc) instead of topics
    gate: connector.Gate | None = None  # hands Unix sockets to the sandboxed process
    env: dict[str, str] = field(default_factory=dict)  # extra environment for this plugin only

    @property
    def pid(self) -> int | None:
        return self.proc.pid if self.proc is not None else None


class HostError(RuntimeError):
    pass


class Host:
    def __init__(
        self,
        run_dir: str | os.PathLike[str] | None = None,
        *,
        pythonpath: list[str] | None = None,
        poll_interval: float = 0.05,
        vram_budget_mb: int | None = None,
        context_mb: int = 0,
        quantum_s: float = 0.5,
        sandbox: str = "auto",
        sandbox_fs: str = "auto",
    ) -> None:
        """``sandbox`` ("auto" | "require" | "off") applies to plugins started with
        ``permissions`` (every manifest plugin); see nodecage.sandbox."""
        if sandbox not in ("auto", "require", "off"):
            raise ValueError(f"bad sandbox mode {sandbox!r}")
        self.sandbox = sandbox
        self.sandbox_fs = sandbox_fs  # "auto" (Landlock, else mount namespace) | "landlock" | "namespace"
        self.run_dir = Path(run_dir) if run_dir is not None else Path(tempfile.mkdtemp(prefix="nodecage-"))
        self.run_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.log_dir = self.run_dir / "logs"
        self.log_dir.mkdir(exist_ok=True)
        self.pythonpath = [str(Path(p).resolve()) for p in (pythonpath or [])]
        self.poll_interval = poll_interval
        self.plugins: dict[str, Plugin] = {}
        self._lock = threading.RLock()
        self._stop = threading.Event()
        self.broker: Broker | None = None
        if vram_budget_mb is not None:
            self.broker = Broker(
                str(self.run_dir / "broker.sock"), vram_budget_mb, context_mb=context_mb, quantum_s=quantum_s
            )
        self._monitor = threading.Thread(target=self._monitor_loop, name="nodecage-host", daemon=True)
        self._monitor.start()

    # ------------------------------------------------------------------- API

    def spawn(
        self,
        name: str,
        entry: str,
        *,
        inputs: list[str] | None = None,
        outputs: dict[str, dict[str, Any]] | None = None,
        args: dict[str, Any] | None = None,
        policy: RestartPolicy | None = None,
        input_specs: dict[str, dict[str, Any]] | None = None,
        vram_mb: int = 0,
        permissions: dict[str, Any] | None = None,
        service: bool = False,
        env: dict[str, str] | None = None,
    ) -> Plugin:
        """Start ``entry`` in a new process. ``outputs`` maps topic -> pool spec
        (shape, dtype, slots, backend, policy). ``permissions`` ({fs_read, fs_write:
        absolute paths, fs_list: directories listed but not read, network, env: extra variable
        names, unix_sockets}) runs it sandboxed with an allowlisted
        environment (``plugin_env``); None runs it unrestricted with the host's environment.
        ``service=True``: ``entry(args)`` returns a request handler served at
        ``service_address(name)`` (connect with nodecage.rpc.Client). ``env``: extra
        environment variables for this plugin."""
        if not _TOPIC.match(name):
            raise ValueError(f"bad plugin name {name!r}")
        for topic in [*(inputs or []), *(outputs or {})]:
            if not _TOPIC.match(topic):
                raise ValueError(f"bad topic name {topic!r}")
        with self._lock:
            if name in self.plugins:
                raise HostError(f"plugin {name!r} already exists")
            taken = {t: o.name for o in self.plugins.values() for t in o.outputs}
            for topic in outputs or {}:
                if topic in taken:  # one publisher per topic: a second one would take over its socket
                    raise HostError(f"topic {topic!r} is already published by {taken[topic]!r}")
            p = Plugin(
                name, entry, list(inputs or []), dict(outputs or {}), dict(args or {}), policy or RestartPolicy()
            )
            p.input_specs = dict(input_specs or {})
            p.vram_mb = vram_mb
            p.permissions = permissions
            p.service = service
            p.env = dict(env or {})
            self.plugins[name] = p
            self._start(p)
            return p

    def spawn_manifest(self, manifest: Manifest, *, policy: RestartPolicy | None = None) -> Plugin:
        """Start a plugin described by a validated manifest."""
        return self.spawn(
            manifest.name,
            manifest.resolved_entry(),
            inputs=[i.topic for i in manifest.inputs],
            outputs={o.topic: o.pool_spec() for o in manifest.outputs},
            args=manifest.args,
            policy=policy,
            input_specs={i.topic: {"shape": list(i.shape), "dtype": i.dtype} for i in manifest.inputs},
            vram_mb=manifest.vram_mb,
            permissions={
                "fs_read": [str((manifest.root / x).resolve()) for x in manifest.permissions.fs_read],
                "fs_write": [str((manifest.root / x).resolve()) for x in manifest.permissions.fs_write],
                "network": manifest.permissions.network,
                "env": list(manifest.permissions.env),
                "unix_sockets": manifest.permissions.unix_sockets,
            },
        )

    def stop(self, name: str, timeout: float = 10.0) -> int | None:
        """SIGTERM, then SIGKILL after ``timeout``. The plugin is not restarted."""
        with self._lock:
            p = self.plugins[name]
            p.state = PluginState.STOPPED
            proc = p.proc
        if proc is None:
            return None
        if proc.poll() is None:
            proc.send_signal(signal.SIGTERM)
            try:
                proc.wait(timeout)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        with self._lock:
            p.last_exit = proc.returncode
            if p.gate is not None:
                p.gate.close()
                p.gate = None
        return proc.returncode

    def status(self, name: str) -> dict[str, Any] | None:
        """Last status the plugin runtime wrote (counters, free slots per output)."""
        data = _read_small(self._status_path(name), 64 * 1024)
        try:
            st = json.loads(data) if data is not None else None
        except ValueError:
            return None
        if not isinstance(st, dict) or not isinstance(st.get("time"), int | float):
            return None  # written by the plugin: never trusted to have the expected shape
        return st

    def tail(self, name: str, n: int = TAIL_LINES) -> list[str]:
        """Last ``n`` lines of the plugin's log file, read from the end."""
        try:
            fd = _open_regular(self.log_dir, f"{name}.log", os.O_RDONLY)
        except OSError:
            return []
        with os.fdopen(fd, "rb") as fh:
            fh.seek(0, os.SEEK_END)
            size = fh.tell()
            fh.seek(max(0, size - 64 * 1024))
            data = fh.read(64 * 1024)
        return data.decode(errors="replace").splitlines()[-n:]

    def service_address(self, name: str) -> str:
        from .plugin import service_address

        return service_address(self.run_dir, name)

    def wait_ready(self, name: str, timeout: float = 60.0, *, not_pid: int | None = None) -> int:
        """Wait until a service plugin has built its handler and listens; return its pid.

        ``not_pid``: a process that just went away; wait for its replacement (its stale
        status file still says ready until the host notices the exit)."""
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            st = self.status(name)
            p = self.plugins[name]
            pid = p.proc.pid if p.proc is not None else None
            if (
                pid is not None
                and st
                and st.get("ready")
                and p.state is PluginState.RUNNING
                and st.get("pid") == pid
                and pid != not_pid
                and p.proc is not None
                and p.proc.poll() is None
            ):
                return pid
            if self.plugins[name].state is PluginState.FAILED:
                break
            time.sleep(0.02)
        raise HostError(f"{name} not ready after {timeout} s (state {self.plugins[name].state.value})")

    def log_path(self, name: str) -> Path:
        return self.log_dir / f"{name}.log"

    def wait_running(self, name: str, timeout: float = 30.0) -> None:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self.plugins[name].state is PluginState.RUNNING:
                return
            time.sleep(0.02)
        raise HostError(f"{name} not running after {timeout} s (state {self.plugins[name].state.value})")

    def close(self, timeout: float = 10.0) -> None:
        self._stop.set()
        self._monitor.join(5)
        for name in list(self.plugins):
            self.stop(name, timeout)
        if self.broker is not None:
            self.broker.close()

    def __enter__(self) -> Host:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # -------------------------------------------------------------- internals

    def _open_log(self, name: str) -> int:
        """Append descriptor for the plugin's log. A plugin may have replaced the file by a symlink
        or FIFO, or the logs directory by a symlink: then start over, or log nowhere."""
        wr = os.O_WRONLY | os.O_APPEND | os.O_CREAT
        try:
            return _open_regular(self.log_dir, f"{name}.log", wr)
        except OSError:
            pass
        try:
            _real_dir(self.log_dir)
            if _POSIX:
                dfd = _open_dir(self.log_dir)
                try:
                    os.unlink(f"{name}.log", dir_fd=dfd)
                except FileNotFoundError:
                    pass
                finally:
                    os.close(dfd)
            else:
                (self.log_dir / f"{name}.log").unlink(missing_ok=True)
            return _open_regular(self.log_dir, f"{name}.log", wr | os.O_EXCL)
        except OSError:
            return os.open(os.devnull, os.O_WRONLY | _O["O_CLOEXEC"])

    def _fresh_plugin_dir(self, name: str) -> Path:
        """Empty ``p/<name>/``: whatever the previous process left there (links, FIFOs, files) goes.
        The plugin cannot replace the directory itself: it has no write access to ``p/``."""
        _real_dir(self.run_dir / "p")
        own = self.plugin_dir(name)
        try:
            st = os.lstat(own)
        except FileNotFoundError:
            st = None
        if st is not None:
            if stat.S_ISDIR(st.st_mode):
                shutil.rmtree(own)  # does not follow symlinks inside (fd-based on Linux)
            else:
                own.unlink()
        own.mkdir(mode=0o700)
        return own

    def _gate(self, p: Plugin) -> connector.Gate:
        """The sockets this plugin's wiring needs, and no others."""
        from .bus import Bus
        from .plugin import service_address

        bus = Bus(self.run_dir)
        listen = [bus.address(t) for t in p.outputs]
        if p.service:
            listen.append(service_address(self.run_dir, p.name))
        connect = [bus.address(t) for t in p.inputs]
        providers = {}
        if self.broker is not None and p.vram_mb > 0:
            broker, name = self.broker, p.name
            broker.reserve(name)  # from now on only the gate's connection may register as this plugin
            providers[broker.path] = lambda: broker.attach(name)
        return connector.Gate(p.name, listen, connect, providers)

    def plugin_dir(self, name: str) -> Path:
        """The only part of run_dir a plugin may write (status file, private tmp)."""
        return plugin_dir(self.run_dir, name)

    def _status_path(self, name: str) -> Path:
        return self.plugin_dir(name) / "status.json"

    def _start(self, p: Plugin) -> None:
        cfg = {
            "name": p.name,
            "entry": p.entry,
            "run_dir": str(self.run_dir),
            "status_path": str(self._status_path(p.name)),
            "inputs": p.inputs,
            "input_specs": p.input_specs,
            "vram_mb": p.vram_mb,
            "broker": self.broker.path if self.broker is not None else None,
            "outputs": p.outputs,
            "args": p.args,
            "pythonpath": self.pythonpath,
            "sandbox": None,
            "service": p.service,
            "host_pid": os.getpid(),
        }
        own = self._fresh_plugin_dir(p.name)
        tmp = own / "tmp"  # private temp dir and cwd
        tmp.mkdir(mode=0o700)
        env = {**os.environ, "TMPDIR": str(tmp)}
        if p.permissions is not None:  # restricted plugin: only allowlisted variables (no API keys)
            env = {**plugin_env(os.environ, p.permissions.get("env", [])), "TMPDIR": str(tmp)}
        env.update(p.env)  # set by the caller for this plugin (e.g. OMP_WAIT_POLICY), never filtered
        if p.permissions is not None and self.sandbox != "off":
            target = p.entry.rpartition(":")[0]
            entry_dir = [str(Path(target).parent)] if target.endswith(".py") else []
            cfg["sandbox"] = {
                "mode": self.sandbox,
                "read": [*entry_dir, *p.permissions.get("fs_read", [])],
                "write": [str(own), *p.permissions.get("fs_write", [])],  # not run_dir: other plugins live there
                "network": p.permissions.get("network", "none"),
                "fs_method": self.sandbox_fs,
                "protect_pids": [os.getpid(), os.getpgid(0)],  # no signals to the host
                "unix_sockets": bool(p.permissions.get("unix_sockets", False)),
                "list": list(p.permissions.get("fs_list", [])),
            }
            if p.gate is not None:
                p.gate.close()
                p.gate = None
            if sys.platform == "linux":  # the only place with a sandbox (and SOCK_SEQPACKET)
                p.gate = self._gate(p)
                cfg["connector_fd"] = p.gate.child_fd
        log_fd = self._open_log(p.name)
        try:
            os.write(log_fd, f"--- nodecage: start #{p.restarts} at {time.strftime('%Y-%m-%d %H:%M:%S')}\n".encode())
            # the config goes through a pipe, not a file in run_dir: a plugin cannot swap it before
            # its next start (e.g. to drop the sandbox); cwd is the private temp dir, so the host's
            # working directory does not become readable through sys.path[0]
            p.proc = subprocess.Popen(
                [sys.executable, "-u", "-m", "nodecage.plugin", "-"],
                stdin=subprocess.PIPE,
                stdout=log_fd,
                stderr=subprocess.STDOUT,
                env=env,
                cwd=tmp,
                pass_fds=(p.gate.child_fd,) if p.gate is not None and "connector_fd" in cfg else (),
                start_new_session=True,  # Ctrl-C in the host's terminal does not hit plugins
            )
        finally:
            os.close(log_fd)
            if p.gate is not None and "connector_fd" in cfg:
                p.gate.start()  # closes the child's end here; serves until the process is gone
        assert p.proc.stdin is not None
        try:
            p.proc.stdin.write(json.dumps(cfg).encode())
            p.proc.stdin.close()
        except OSError:
            pass  # the child died at once; the monitor sees the exit code
        p.started_at = time.monotonic()
        p.state = PluginState.STARTING

    def _monitor_loop(self) -> None:
        while not self._stop.wait(self.poll_interval):
            with self._lock:
                for p in list(self.plugins.values()):
                    try:
                        self._check(p)
                    except Exception as exc:  # the host must outlive any bookkeeping bug
                        p.last_reason = f"monitor error: {exc!r}"

    def _check(self, p: Plugin) -> None:
        now = time.monotonic()
        if p.state in (PluginState.STOPPED, PluginState.EXITED, PluginState.FAILED):
            return
        if p.state is PluginState.BACKOFF:
            if now >= p.next_start:
                p.restarts += 1
                self._start(p)
            return
        assert p.proc is not None
        rc = p.proc.poll()
        if rc is not None:
            p.last_exit = rc
            if rc == 0:
                p.state = PluginState.EXITED
                return
            # a restart cannot help when the kernel lacks a required sandbox feature
            if rc == EXIT_SANDBOX_REFUSED and p.permissions is not None:
                p.last_reason = "sandbox required but unavailable"
                p.crash_tail.clear()
                p.crash_tail.extend(self.tail(p.name))
                p.state = PluginState.FAILED
                return
            self._crashed(p, f"exit code {rc}")
            return
        status = self.status(p.name)
        if status is not None and status.get("pid") == p.proc.pid:
            age = time.time() - float(status["time"])
            if p.state is PluginState.STARTING:
                p.state = PluginState.RUNNING
            if age > p.policy.health_timeout:
                self._kill(p)
                self._crashed(p, f"no heartbeat for {age:.1f} s")
                return
            # stable = up for a while AND ready (a service that keeps dying while it boots is not stable)
            if p.consecutive and now - p.started_at > p.policy.stable_after and status.get("ready", True):
                p.consecutive = 0
        elif now - p.started_at > p.policy.start_timeout:
            self._kill(p)
            self._crashed(p, f"not up after {p.policy.start_timeout} s")

    def _kill(self, p: Plugin) -> None:
        assert p.proc is not None
        p.proc.kill()
        p.proc.wait()
        p.last_exit = p.proc.returncode

    def _crashed(self, p: Plugin, reason: str) -> None:
        p.last_reason = reason
        p.crash_tail.clear()
        p.crash_tail.extend(self.tail(p.name))
        pol = p.policy
        if pol.max_restarts is not None and p.consecutive >= pol.max_restarts:
            p.state = PluginState.FAILED
            return
        delay = min(pol.backoff_max, pol.backoff_base * (2**p.consecutive))
        p.consecutive += 1
        p.next_start = time.monotonic() + delay
        p.state = PluginState.BACKOFF
