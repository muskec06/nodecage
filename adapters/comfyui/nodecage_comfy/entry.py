# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2026 muskec06
# pyright: reportMissingImports=false
"""ComfyUI side: start one isolated worker per configured pack, register proxy nodes.

Config (TOML): $NODECAGE_COMFY_CONFIG, else <ComfyUI>/nodecage.toml

    sandbox = "auto"            # "auto" | "require" | "off"  (nodecage.sandbox)
    run_dir = "/tmp/nodecage"   # optional (default <ComfyUI>/.nodecage/run): sockets, status, logs/<pack>.log
    describe_cache = true       # register nodes from the last start's description, boot workers meanwhile

    [[packs]]
    path = "custom_nodes_isolated/ComfyUI-KJNodes"   # relative to ComfyUI; NOT in custom_nodes
    network = "none"            # "none" | "open"
    fs_read = []                # extra readable paths (ComfyUI's code and models and the pack always are)
    fs_write = []               # extra writable paths (output and the worker's temp always are)
    call_timeout = 0            # s; > 0: a longer call kills the worker (it restarts). Also top-level

The worker reads ComfyUI's code and models, not user/, output/, custom_nodes/ or other packs
(comfy_read_paths). It gets ComfyUI's model folders as resolved here (--base-directory,
--models-directory, extra_model_paths.yaml, --extra-model-paths-config: model_paths) and may
read those too (model_read_paths). ComfyUI's cancel reaches the worker; one that does not stop is killed.

A pack must not also sit in custom_nodes, or ComfyUI loads it in-process as well.
`python -m nodecage_comfy isolate|restore|status` edits this file and moves the pack (tool.py).

Startup: workers boot in parallel. With a cached description of a pack (same files as last time)
its proxy nodes are registered at once and ComfyUI does not wait for the worker; the first call
does. The cache is checked against the worker's own description once it is up.
Nodes that need model objects (MODEL, CLIP, VAE ...) are skipped with a warning.

ComfyUI wipes and recreates its temp folder at startup and exit, which a sandbox rule
(bound to the old folder) cannot follow; so a worker writes "temp" files to a private
folder that is mirrored (hard links, else copies) into ComfyUI's temp after every call.
"""

from __future__ import annotations

import atexit
import hashlib
import json
import logging
import os
import re
import shutil
import signal
import stat
import sys
import threading
import time
import tomllib
from collections.abc import Callable
from pathlib import Path
from typing import Any

from nodecage import rpc
from nodecage.host import Host, RestartPolicy

from .schema import blocking_types, make_proxy
from .tool import SUMMARY
from .tool import run_dir as default_run_dir

log = logging.getLogger("nodecage.comfy")
WORKER = "nodecage_comfy.worker:make"
INTERRUPT_GRACE = 10.0  # s a worker gets to stop after ComfyUI's cancel, before it is killed
WORKER_ENV: dict[str, str] = {}  # extra environment of every worker (config: [worker_env])


def mirror(src: str, dst: str, seen: dict[str, tuple[int, int]]) -> int:
    """Link (else copy) new or changed regular files of src into dst; `seen` remembers what was done.
    src is written by a sandboxed worker, which can swap entries while this runs: directories are
    walked through descriptors (os.fwalk, never through a link), and each file is opened and linked
    relative to its directory's descriptor without following links, so the worker cannot make
    ComfyUI publish a file outside src. Links, FIFOs and devices are skipped. Returns the count."""
    n = 0
    if not hasattr(os, "fwalk"):  # Windows: no sandbox there, the worker is not confined anyway
        walk = ((d, fs, None) for d, _, fs in os.walk(src))
    else:
        walk = ((d, fs, fd) for d, _, fs, fd in os.fwalk(src, follow_symlinks=False))
    for folder, files, dir_fd in walk:
        for f in files:
            path = os.path.join(folder, f)
            try:
                st = os.stat(f if dir_fd is not None else path, dir_fd=dir_fd, follow_symlinks=False)
            except FileNotFoundError:
                continue
            if not stat.S_ISREG(st.st_mode):
                continue
            key = (st.st_mtime_ns, st.st_size)
            if seen.get(path) == key:
                continue
            target = os.path.join(dst, os.path.relpath(path, src))
            os.makedirs(os.path.dirname(target), exist_ok=True)
            tmp = target + ".nodecage-tmp"
            _link_or_copy(f if dir_fd is not None else path, dir_fd, tmp, st)
            os.replace(tmp, target)
            seen[path], n = key, n + 1
    return n


def _link_or_copy(name: str, dir_fd: int | None, tmp: str, st: os.stat_result) -> None:
    try:
        os.unlink(tmp)
    except FileNotFoundError:
        pass
    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0)
    for flag in ("O_NOFOLLOW", "O_NONBLOCK", "O_CLOEXEC"):  # not on Windows (no sandbox there)
        flags |= getattr(os, flag, 0)
    fd = os.open(name, flags, dir_fd=dir_fd)
    try:
        now = os.fstat(fd)
        if not stat.S_ISREG(now.st_mode) or (now.st_dev, now.st_ino) != (st.st_dev, st.st_ino):
            raise OSError(f"{name} changed while being mirrored")
        try:
            os.link(name, tmp, src_dir_fd=dir_fd, follow_symlinks=False)
            linked = os.lstat(tmp)
            if (linked.st_dev, linked.st_ino) == (now.st_dev, now.st_ino):
                return
            os.unlink(tmp)  # swapped between open and link: copy what was opened instead
        except (OSError, NotImplementedError):  # no hard links here (or none without following)
            pass
        with os.fdopen(os.dup(fd), "rb") as fin, open(tmp, "xb") as fout:
            shutil.copyfileobj(fin, fout)
    finally:
        os.close(fd)


# ComfyUI folders a worker never reads: user data and settings, other packs, results, temp files.
# Its own pack, the input folder and fs_read are granted separately; output and temp are written.
PRIVATE_ENTRIES = {"user", "output", "input", "temp", "custom_nodes", "custom_nodes_isolated", "__pycache__"}


def comfy_read_paths(comfy_dir: str, packs: list[str]) -> list[str]:
    """What a worker may read in the ComfyUI folder: its code and models, entry by entry, without
    PRIVATE_ENTRIES, hidden entries (.git, venvs, run_dir) and the top-level folders of any pack."""
    root = os.path.realpath(comfy_dir)
    skip = set(PRIVATE_ENTRIES)
    for pack in packs:
        rel = os.path.relpath(os.path.realpath(pack), root)
        if not rel.startswith(".."):
            skip.add(rel.split(os.sep, 1)[0])
    entries = sorted(os.listdir(comfy_dir))
    return [os.path.join(comfy_dir, e) for e in entries if not e.startswith(".") and e not in skip]


# folder_paths keys that are not model folders: not made readable for a worker by model_read_paths
NON_MODEL_KEYS = {"custom_nodes", "datasets"}


def model_paths(folder_paths: Any) -> dict[str, Any]:
    """ComfyUI's resolved model folders, as the worker applies them (worker.apply_model_paths):
    base_path, models_dir and every folder_names_and_paths entry (extensions as a sorted list)."""
    folders = {
        str(k): [[str(p) for p in v[0]], sorted(str(e) for e in v[1])]
        for k, v in folder_paths.folder_names_and_paths.items()
    }
    return {"base_path": str(folder_paths.base_path), "models_dir": str(folder_paths.models_dir), "folders": folders}


def _within(path: str, folder: str) -> bool:
    return path == folder or path.startswith(folder.rstrip(os.sep) + os.sep)


def model_read_paths(
    paths: dict[str, Any], hidden: list[str], private: list[str], granted: list[str] | None = None
) -> list[str]:
    """Existing model folders a worker may read: models_dir and every folder_names_and_paths path
    (NON_MODEL_KEYS aside), except those inside ``granted`` (already readable). A folder is refused
    (with a warning) if it holds one of ``hidden`` (e.g. the ComfyUI folder, its base directory,
    user data) or lies inside one of ``private``."""
    hidden = [os.path.realpath(h) for h in hidden]
    private = [os.path.realpath(p) for p in private]
    granted = [os.path.realpath(g) for g in granted or []]
    wanted = [paths["models_dir"]]
    for key, (folders, _exts) in paths["folders"].items():
        if key not in NON_MODEL_KEYS:
            wanted += folders
    out: list[str] = []
    for path in dict.fromkeys(os.path.realpath(p) for p in wanted):
        if not os.path.isdir(path) or any(_within(path, g) for g in granted):
            continue
        if any(_within(h, path) for h in hidden) or any(_within(path, p) for p in private):
            log.warning("nodecage: model folder %s holds or is in private files; not readable by workers", path)
            continue
        out.append(path)
    return out


class IsolatedPack:
    """One worker process (a nodecage service plugin) and its client connection."""

    def __init__(
        self,
        host: Host,
        name: str,
        args: dict[str, Any],
        permissions: dict[str, Any],
        temp_mirror: tuple[str, str] | None = None,
        env: dict[str, str] | None = None,
        *,
        call_timeout: float = 0.0,
        interrupted: Callable[[], bool] | None = None,
        interrupt_grace: float = INTERRUPT_GRACE,
    ) -> None:
        """``call_timeout`` > 0: a call that takes longer kills the worker (it restarts).
        ``interrupted()`` true (ComfyUI's cancel button) during a call: the worker is asked to stop
        (SIGUSR1 sets its interrupt flag) and killed if it has not stopped after ``interrupt_grace`` s."""
        self.host, self.name = host, name
        self.call_timeout, self.interrupted, self.interrupt_grace = call_timeout, interrupted, interrupt_grace
        self.temp_mirror, self._mirrored = temp_mirror, {}
        host.spawn(
            name,
            WORKER,
            args=args,
            service=True,
            permissions=permissions,
            policy=RestartPolicy(start_timeout=300.0, health_timeout=30.0),
            env=env,
        )
        self._lock = threading.Lock()
        self._client: rpc.Client | None = None
        self._pid: int | None = None
        self._dead_pid: int | None = None

    def _connect(self) -> rpc.Client:
        if self._client is None:
            self._pid = self.host.wait_ready(self.name, timeout=300, not_pid=self._dead_pid)
            self._client = rpc.Client.connect(self.host.service_address(self.name))
        return self._client

    def call(self, op: str, payload: dict[str, Any] | None = None) -> Any:
        with self._lock:
            client = self._connect()
            done = threading.Event()
            why: list[str] = []
            watch = None
            if self.call_timeout > 0 or self.interrupted is not None:
                watch = threading.Thread(target=self._watch, args=(done, why), name=f"nodecage-watch-{self.name}")
                watch.start()
            try:
                return client.call({"op": op, **(payload or {})}, timeout=None, copy=True).value
            except rpc.RpcClosed:
                self._client, self._dead_pid = None, self._pid
                client.close()
                if why and why[0] == "interrupted":
                    raise _interrupt_exception() from None
                if why:
                    raise RuntimeError(
                        f"nodecage: {op} in the isolated pack {self.name!r} took longer than "
                        f"{self.call_timeout:g} s; the worker was stopped and is being restarted"
                    ) from None
                tail = "\n".join(self.host.tail(self.name, 15))
                raise RuntimeError(
                    f"nodecage: the isolated pack {self.name!r} crashed during {op}; it is being restarted. "
                    f"Last log lines:\n{tail}"
                ) from None
            except rpc.RemoteError as exc:
                if exc.remote_type == "InterruptProcessingException":
                    raise _interrupt_exception() from None
                raise RuntimeError(f"{exc}\n--- in isolated pack {self.name!r}:\n{exc.remote_traceback}") from None
            finally:
                done.set()
                if watch is not None:
                    watch.join()
                if self.temp_mirror and op == "run":
                    try:
                        mirror(*self.temp_mirror, self._mirrored)
                    except OSError as exc:
                        log.warning("nodecage: could not mirror temp files of %s: %s", self.name, exc)

    def _watch(self, done: threading.Event, why: list[str]) -> None:
        """During one call: enforce call_timeout, pass ComfyUI's interrupt on, kill a worker that hangs."""
        pid = self._pid
        start = time.monotonic()
        asked = 0.0
        while not done.wait(0.05):
            now = time.monotonic()
            if self.call_timeout > 0 and now - start > self.call_timeout:
                why.append("timeout")
                break
            if self.interrupted is not None and not asked and self.interrupted():
                asked = now
                _signal(pid, signal.SIGUSR1)
            if asked and now - asked > self.interrupt_grace:
                why.append("interrupted")
                break
        else:
            return
        log.warning("nodecage: stopping the worker of %s (%s)", self.name, why[0])
        _signal(pid, signal.SIGKILL, group=True)  # the host starts each worker in its own session


def _ours(pid: int) -> bool:
    """Whether pid is still this process's child (not a reused pid after the worker was reaped)."""
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
    except OSError:
        return sys.platform != "linux"  # no /proc: trust the pid; on Linux a missing entry means gone
    return int(stat.rsplit(")", 1)[1].split()[1]) == os.getpid()


def _signal(pid: int | None, sig: int, group: bool = False) -> None:
    # a process group id is not reused while any member lives, so the group signal needs no check
    if pid and (group or _ours(pid)):
        try:
            os.killpg(pid, sig) if group else os.kill(pid, sig)
        except ProcessLookupError:
            pass


def _interrupt_exception() -> BaseException:
    try:
        import comfy.model_management as mm

        return mm.InterruptProcessingException()
    except ImportError:  # outside ComfyUI (tests)
        return InterruptedError("interrupted")


def _pack_name(path: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]", "_", os.path.basename(os.path.normpath(path)))[:64]


def fingerprint(pack: str) -> str:
    """Changes when the pack's code changes: path + (name, size, mtime) of its source files."""
    h = hashlib.sha256(os.path.realpath(pack).encode())
    skip = {".git", "__pycache__", "node_modules", ".venv", "venv"}
    for folder, dirs, files in os.walk(pack):
        dirs[:] = sorted(d for d in dirs if d not in skip)
        for f in sorted(files):
            if f.endswith((".py", ".toml", ".txt", ".json", ".cfg")):
                try:
                    st = os.stat(os.path.join(folder, f))
                except OSError:
                    continue
                h.update(f"{os.path.relpath(os.path.join(folder, f), pack)}:{st.st_size}:{st.st_mtime_ns}".encode())
    return h.hexdigest()[:24]


class _Summary:
    """What `python -m nodecage_comfy status` shows: per pack nodes, skipped model nodes, errors."""

    def __init__(self, path: str) -> None:
        self.path = path
        self.data: dict[str, Any] = {"names": {}, "packs": {}}
        self._lock = threading.Lock()

    def set(self, name: str, pack_path: str, **info: Any) -> None:
        with self._lock:
            self.data["names"][os.path.realpath(pack_path)] = name
            self.data["packs"].setdefault(name, {}).update(info)
            tmp = self.path + ".tmp"
            with open(tmp, "w") as fh:
                json.dump(self.data, fh, indent=1)
            os.replace(tmp, self.path)


def _register(  # type: ignore[no-untyped-def]
    descs: list[dict[str, Any]],
    pack: IsolatedPack,
    classes: dict[str, type],
    names: dict[str, str],
    taken: Callable[[str], bool] = lambda _: False,
):
    """Proxy nodes for a pack's description. A worker may be hostile: a node whose class_type is
    already registered (ComfyUI's own nodes, other packs) is refused, so it cannot replace them."""
    skipped: list[str] = []
    registered = 0
    for desc in descs if isinstance(descs, list) else []:
        ct = desc.get("class_type") if isinstance(desc, dict) else None
        if not isinstance(ct, str) or not ct or len(ct) > 200:
            log.warning("nodecage: %s described a node without a valid class_type (skipped)", pack.name)
            continue
        if ct in classes or taken(ct):
            log.warning("nodecage: %s: %s is already a registered node; not replaced (skipped)", pack.name, ct)
            skipped.append(ct)
            continue
        try:
            blocked = blocking_types(desc)
            if blocked:
                log.warning("nodecage: %s needs %s objects; not isolated (skipped)", ct, ", ".join(blocked))
                skipped.append(ct)
                continue
            classes[ct] = make_proxy(desc, pack.call)
        except Exception as exc:  # a malformed description skips that node only
            log.warning("nodecage: %s: cannot register %s: %r (skipped)", pack.name, ct, exc)
            skipped.append(ct)
            continue
        names[ct] = str(desc.get("display_name") or ct)
        registered += 1
    return registered, skipped


def load(config_path: str | None = None, comfy_dir: str | None = None) -> tuple[dict[str, type], dict[str, str]]:
    """Start the configured packs; return (NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS)."""
    import folder_paths
    from comfy.cli_args import args as comfy_args

    comfy_dir = comfy_dir or os.path.dirname(os.path.abspath(str(folder_paths.__file__)))
    config_path = config_path or os.environ.get("NODECAGE_COMFY_CONFIG") or os.path.join(comfy_dir, "nodecage.toml")
    if not os.path.exists(config_path):
        log.info("nodecage: no config at %s; nothing isolated", config_path)
        return {}, {}
    with open(config_path, "rb") as fh:
        cfg = tomllib.load(fh)
    rd = default_run_dir(Path(comfy_dir), cfg)
    rd.mkdir(parents=True, exist_ok=True)
    host = Host(rd, sandbox=cfg.get("sandbox", "auto"), sandbox_fs=cfg.get("sandbox_fs", "auto"))
    atexit.register(host.close)
    summary = _Summary(str(host.run_dir / SUMMARY))
    cache_dir = host.run_dir / "describe-cache"
    cache_dir.mkdir(exist_ok=True)
    use_cache = cfg.get("describe_cache", True)
    out_dir, in_dir, tmp_dir = (
        folder_paths.get_output_directory(),
        folder_paths.get_input_directory(),
        folder_paths.get_temp_directory(),
    )
    for d in (out_dir, in_dir, tmp_dir):  # a sandbox rule needs an existing path; ComfyUI creates these lazily
        os.makedirs(d, exist_ok=True)
    flags = ["--cpu"] if getattr(comfy_args, "cpu", False) else []
    worker_env = {str(k): str(v) for k, v in cfg.get("worker_env", WORKER_ENV).items()}
    if os.environ.get("NODECAGE_COMFY_WORKER_ENV") is not None:  # benchmarks
        worker_env = json.loads(os.environ["NODECAGE_COMFY_WORKER_ENV"])
    import nodes as comfy_nodes

    try:
        from comfy.model_management import processing_interrupted as interrupted
    except ImportError:  # older ComfyUI
        interrupted = None
    pack_paths = [os.path.join(comfy_dir, spec["path"]) for spec in cfg.get("packs", [])]
    comfy_read = comfy_read_paths(comfy_dir, pack_paths)
    models = model_paths(folder_paths)
    user_dir = folder_paths.get_user_directory()
    private = [user_dir, str(host.run_dir), *(os.path.join(comfy_dir, e) for e in PRIVATE_ENTRIES), *pack_paths]
    private += folder_paths.get_folder_paths("custom_nodes")
    hidden = [comfy_dir, models["base_path"], user_dir, str(host.run_dir)]
    model_read = model_read_paths(models, hidden, private, [*comfy_read, out_dir, in_dir])
    default_timeout = float(cfg.get("call_timeout", 0))
    packs = []
    for spec in cfg.get("packs", []):
        path = os.path.join(comfy_dir, spec["path"])
        name = _pack_name(path)
        worker_tmp = os.path.join(host.run_dir, "comfy_temp", name)  # mirrored into ComfyUI's temp
        shutil.rmtree(worker_tmp, ignore_errors=True)  # temp files do not outlive a ComfyUI run
        os.makedirs(worker_tmp)
        args = {
            "comfy_dir": comfy_dir,
            "pack": path,
            "output_dir": out_dir,
            "input_dir": in_dir,
            "temp_dir": worker_tmp,
            "comfy_args": flags,
            "model_paths": models,
        }
        perms = {
            "fs_read": [*comfy_read, *model_read, path, in_dir, *spec.get("fs_read", [])],
            "fs_list": [comfy_dir],  # the import system lists it; the names only, not other files
            "fs_write": [out_dir, worker_tmp, *spec.get("fs_write", [])],
            "network": spec.get("network", "none"),
        }
        pack = IsolatedPack(  # all start in parallel
            host,
            name,
            args,
            perms,
            (worker_tmp, tmp_dir),
            worker_env,
            call_timeout=float(spec.get("call_timeout", default_timeout)),
            interrupted=interrupted,
        )
        packs.append((pack, path))
    classes: dict[str, type] = {}
    names: dict[str, str] = {}
    already = set(comfy_nodes.NODE_CLASS_MAPPINGS)  # ComfyUI's nodes and packs loaded before this one

    def taken(class_type: str) -> bool:
        return class_type in already

    for pack, path in packs:
        key = fingerprint(path) if use_cache else ""
        cache = cache_dir / f"{pack.name}.json"
        cached = None
        if use_cache and cache.exists():
            try:
                c = json.loads(cache.read_text())
                cached = c["descs"] if c.get("key") == key else None
            except (OSError, ValueError, KeyError):
                cached = None
        if cached is not None:  # register now, let the worker boot while ComfyUI starts
            n, skipped = _register(cached, pack, classes, names, taken)
            summary.set(pack.name, path, nodes=n, skipped=skipped, error=None, cached=True)
            threading.Thread(target=_check_cache, args=(pack, path, cached, cache, key, summary), daemon=True).start()
            log.info("nodecage: %s isolated (%d nodes from cache; worker starting)", pack.name, n)
            continue
        try:
            descs = pack.call("describe")
        except Exception as exc:
            log.error("nodecage: pack %s did not start: %s\n%s", pack.name, exc, "\n".join(host.tail(pack.name, 30)))
            summary.set(pack.name, path, nodes=0, skipped=[], error=str(exc).splitlines()[0][:300])
            continue
        if use_cache:
            cache.write_text(json.dumps({"key": key, "descs": descs}))
        n, skipped = _register(descs, pack, classes, names, taken)
        summary.set(pack.name, path, nodes=n, skipped=skipped, error=None, cached=False)
        log.info("nodecage: %s isolated (%d nodes, log %s)", pack.name, n, host.log_path(pack.name))
    return classes, names


def _check_cache(pack: IsolatedPack, path: str, cached: Any, cache: Any, key: str, summary: _Summary) -> None:
    """Once the worker is up: compare its description with the cached one used at startup."""
    try:
        descs = pack.call("describe")
    except Exception as exc:
        log.error("nodecage: pack %s did not start: %s", pack.name, exc)
        summary.set(pack.name, path, error=str(exc).splitlines()[0][:300])
        return
    if descs != cached:
        cache.write_text(json.dumps({"key": key, "descs": descs}))
        log.warning("nodecage: %s changed since its description was cached; restart ComfyUI to apply", pack.name)
        summary.set(pack.name, path, error="description changed since the cache; restart ComfyUI")
