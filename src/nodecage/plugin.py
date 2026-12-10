# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2026 muskec06
"""Plugin side runtime: subscribe -> process -> publish, in its own process.

Started by the host as ``python -m nodecage.plugin -`` (config JSON on stdin). The entry
point is ``"package.module:function"`` or ``"/path/to/file.py:function"`` and is
called once per frame with a :class:`Context`. It returns ``False`` to skip
publishing that frame; anything else publishes every output slot it was given.

Current limit: at most one input topic. A plugin without inputs is a source and
is called in a loop; one without outputs is a sink.
"""

from __future__ import annotations

import importlib
import importlib.util
import json
import os
import signal
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .broker import BrokerClient
from .bus import Bus, BusTimeout, Frame, Publisher, Subscription
from .descriptor import Descriptor
from .pool import BufferPool, SlotState

STATUS_INTERVAL = 0.2
# the status thread and the main thread both write the status file; with one shared temporary
# name, one thread's os.replace could find the other's temporary file already moved
_STATUS_LOCK = threading.Lock()


def _write_status_file(path: Path, status: dict[str, Any]) -> None:
    tmp = path.with_suffix(".tmp")
    with _STATUS_LOCK:
        tmp.write_text(json.dumps(status))
        os.replace(tmp, path)


class Context:
    """What one call of the entry point sees."""

    def __init__(
        self,
        args: dict[str, Any],
        input_topic: str | None = None,
        output_specs: dict[str, dict[str, Any]] | None = None,
        input_spec: dict[str, Any] | None = None,
    ) -> None:
        self.args = args
        self.input_topic = input_topic
        self.input_spec = input_spec  # expected shape/dtype from the manifest, if declared
        self.output_specs = output_specs or {}
        self.frame: Frame | None = None
        self.seq = 0  # input seq for filters/sinks, call counter for sources
        self._slots: dict[str, tuple[BufferPool, int]] = {}
        self.stopping = False

    @property
    def input(self) -> Any:
        """Torch view of the input frame (no copy). Valid only during this call."""
        if self.frame is None:
            raise RuntimeError("this plugin has no input")
        return self.frame.tensor()

    def input_bytes(self) -> memoryview:
        if self.frame is None:
            raise RuntimeError("this plugin has no input")
        return self.frame.bytes()

    def output(self, topic: str) -> Any:
        pool, slot = self._slots[topic]
        return pool.tensor(slot)

    def output_bytes(self, topic: str) -> memoryview:
        pool, slot = self._slots[topic]
        return pool.buffer(slot)


def load_entry(entry: str) -> Callable[[Context], Any]:
    target, sep, attr = entry.rpartition(":")
    if not sep or not target or not attr:
        raise ValueError(f"entry must be 'module:function' or 'file.py:function', got {entry!r}")
    if target.endswith(".py"):
        path = Path(target).resolve()
        spec = importlib.util.spec_from_file_location(f"nodecage_plugin_{path.stem}", path)
        if spec is None or spec.loader is None:
            raise ImportError(f"cannot load {path}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    else:
        module = importlib.import_module(target)
    fn = getattr(module, attr)
    if not callable(fn):
        raise TypeError(f"{entry} is not callable")
    return fn


class PluginDataError(RuntimeError):
    """Data does not match what the manifest declared."""


def check_input(topic: str, desc: Descriptor, spec: dict[str, Any]) -> None:
    want_shape, want_dtype = tuple(spec["shape"]), spec["dtype"]
    if desc.shape != want_shape or desc.dtype != want_dtype:
        raise PluginDataError(
            f"input {topic!r}: received {list(desc.shape)} {desc.dtype}, "
            f"but the manifest declares {list(want_shape)} {want_dtype}"
        )


def _cuda_available() -> bool:
    try:
        import torch
    except ImportError:
        return False
    return torch.cuda.is_available()


class Runtime:
    def __init__(self, cfg: dict[str, Any]) -> None:
        self.cfg = cfg
        self.name: str = cfg["name"]
        self.bus = Bus(cfg["run_dir"])
        self.status_path = Path(cfg["status_path"])
        self.inputs: list[str] = cfg.get("inputs", [])
        if len(self.inputs) > 1:
            raise ValueError("at most one input topic is supported for now")
        self.stop = threading.Event()
        self.frames_in = 0
        self.frames_out = 0
        self.pools: dict[str, BufferPool] = {}
        self.pubs: dict[str, Publisher] = {}
        self.sub: Subscription | None = None
        self.broker: BrokerClient | None = None
        self.loaded = False
        self.loads = 0
        self.unloads = 0
        self.last_load_s: float | None = None
        self.load_s_total = 0.0
        self._load_hook: Callable[[Context], Any] | None = None
        self._unload_hook: Callable[[Context], Any] | None = None
        self._ctx: Context | None = None

    # ------------------------------------------------------------------ status

    def _status(self) -> dict[str, Any]:
        outs = {}
        for topic, pub in list(self.pubs.items()):
            pool = self.pools[topic]
            free = sum(pool.state(i) in (SlotState.EMPTY, SlotState.FREE) for i in range(pool.slots))
            outs[topic] = {
                "free": free,
                "in_flight": pub.in_flight,
                "slots": pool.slots,
                "subscribers": pub.subscribers,
                "dropped": pub.dropped,
            }
        return {
            "pid": os.getpid(),
            "time": time.time(),
            "frames_in": self.frames_in,
            "frames_out": self.frames_out,
            "outputs": outs,
            "loaded": self.loaded,
            "loads": self.loads,
            "unloads": self.unloads,
            "last_load_s": self.last_load_s,
            "load_s_total": round(self.load_s_total, 3),
            "sandbox": self.cfg.get("sandbox_applied"),
        }

    def _write_status(self) -> None:
        _write_status_file(self.status_path, self._status())

    def _status_loop(self) -> None:
        while not self.stop.wait(STATUS_INTERVAL):
            try:
                self._write_status()
            except Exception as exc:  # status must never kill the plugin
                print(f"nodecage: status write failed: {exc}", file=sys.stderr, flush=True)

    # -------------------------------------------------------------------- run

    def _subscribe(self) -> Subscription | None:
        topic = self.inputs[0]
        while not self.stop.is_set():
            try:
                return self.bus.subscribe(topic, timeout=0.5)
            except BusTimeout:
                continue
        return None

    def _next_frame(self) -> Frame | None:
        while not self.stop.is_set():
            if self.sub is None:
                self.sub = self._subscribe()
                if self.sub is None:
                    return None
                print(f"nodecage: subscribed to {self.inputs[0]}", flush=True)
            self._maybe_unload()
            try:
                frame = self.sub.recv(timeout=0.05 if self.broker else 0.2)
            except BusTimeout:
                if self.broker is not None and self.loaded:
                    self.broker.idle()  # no input: others may have our memory
                continue
            if frame is None:  # upstream went away (restart?): reconnect
                print(f"nodecage: {self.inputs[0]} closed, resubscribing", flush=True)
                self.sub.close()
                self.sub = None
                continue
            return frame
        return None

    # ---------------------------------------------------------- load / unload

    def _load(self) -> None:
        if self.loaded:
            return
        t0 = time.perf_counter()
        if self._load_hook is not None and self._ctx is not None:
            self._load_hook(self._ctx)
        self.last_load_s = round(time.perf_counter() - t0, 3)
        self.load_s_total += self.last_load_s
        self.loaded = True
        self.loads += 1

    def _unload(self) -> None:
        if not self.loaded:
            return
        if self._unload_hook is not None and self._ctx is not None:
            self._unload_hook(self._ctx)
        torch = sys.modules.get("torch")
        if torch is not None and torch.cuda.is_available() and torch.cuda.is_initialized():
            torch.cuda.empty_cache()  # give the memory back to the device, not to torch's cache
        self.loaded = False
        self.unloads += 1

    def _maybe_unload(self) -> None:
        if self.broker is not None and self.loaded and self.broker.unload_requested():
            self._unload()
            self.broker.released()

    def _ensure_loaded(self) -> bool:
        if self.loaded:
            return True
        if self.broker is not None and not self.broker.acquire(self.stop):
            return False
        self._load()
        return True

    def _acquire_outputs(self, ctx: Context) -> bool:
        ctx._slots.clear()
        for topic, pub in self.pubs.items():
            while True:
                if self.stop.is_set():
                    for t, (_, slot) in ctx._slots.items():
                        self.pubs[t].abandon(slot)
                    ctx._slots.clear()
                    return False
                try:
                    ctx._slots[topic] = (self.pools[topic], pub.acquire(timeout=0.05 if self.broker else 0.2))
                    break
                except BusTimeout:
                    # downstream is slow; it may be waiting for the memory we hold (VRAM broker)
                    if self.broker is not None and self.loaded:
                        self.broker.idle()
                    self._maybe_unload()
                    continue
        return True

    def run(self, fn: Callable[[Context], Any]) -> int:
        signal.signal(signal.SIGTERM, lambda *_: self.stop.set())
        signal.signal(signal.SIGINT, lambda *_: self.stop.set())
        for topic, spec in self.cfg.get("outputs", {}).items():
            backend = spec.get("backend", "shm")
            if backend == "auto":
                backend = "cuda" if _cuda_available() else "shm"
            pool = BufferPool(tuple(spec["shape"]), spec.get("dtype", "uint8"), spec.get("slots", 4), backend)
            self.pools[topic] = pool
            self.pubs[topic] = self.bus.publisher(topic, pool, policy=spec.get("policy", "block"))
        self._write_status()
        threading.Thread(target=self._status_loop, name="nodecage-status", daemon=True).start()
        input_topic = self.inputs[0] if self.inputs else None
        ctx = Context(
            self.cfg.get("args", {}),
            input_topic,
            self.cfg.get("outputs", {}),
            self.cfg.get("input_specs", {}).get(input_topic) if input_topic else None,
        )
        self._ctx = ctx
        self._load_hook = getattr(fn, "load_hook", None)
        self._unload_hook = getattr(fn, "unload_hook", None)
        broker_path, vram_mb = self.cfg.get("broker"), int(self.cfg.get("vram_mb", 0))
        if broker_path and vram_mb > 0:
            self.broker = BrokerClient(broker_path, self.name, vram_mb)
            print(f"nodecage: registered with VRAM broker ({vram_mb} MB, lazy load)", flush=True)
        else:
            self._load()  # no broker: load once, up front
        print(f"nodecage: plugin {self.name} pid {os.getpid()} running", flush=True)
        try:
            while not self.stop.is_set():
                self._maybe_unload()
                frame = None
                if self.inputs:
                    frame = self._next_frame()
                    if frame is None:
                        break
                    self.frames_in += 1
                    ctx.seq = frame.seq
                    if ctx.input_spec is not None:
                        check_input(self.inputs[0], frame.desc, ctx.input_spec)
                else:
                    ctx.seq += 1
                if not self._acquire_outputs(ctx):
                    if frame is not None:
                        frame.ack()
                    break
                if not self._ensure_loaded():
                    for topic, (_, slot) in ctx._slots.items():
                        self.pubs[topic].abandon(slot)
                    ctx._slots.clear()
                    if frame is not None:
                        frame.ack()
                    break
                ctx.frame = frame
                ctx.stopping = self.stop.is_set()
                try:
                    keep = fn(ctx)
                finally:
                    ctx.frame = None
                    if frame is not None:
                        frame.ack()
                if self.broker is not None:
                    self.broker.used()
                for topic, (_, slot) in ctx._slots.items():
                    if keep is False:
                        self.pubs[topic].abandon(slot)
                    else:
                        self.pubs[topic].publish(slot)
                        self.frames_out += 1
                ctx._slots.clear()
        finally:
            self.stop.set()
            self.close()
        print(f"nodecage: plugin {self.name} stopped", flush=True)
        return 0

    def close(self) -> None:
        try:
            self._unload()
        except Exception as exc:
            print(f"nodecage: unload failed at exit: {exc}", file=sys.stderr, flush=True)
        if self.broker is not None:
            self.broker.close()
            self.broker = None
        if self.sub is not None:
            self.sub.close()
            self.sub = None
        for pub in self.pubs.values():
            pub.close()
        for pool in self.pools.values():
            pool.close()
        try:
            self._write_status()
        except Exception:
            pass


def service_address(run_dir: str | os.PathLike[str], name: str) -> str:
    path = os.path.join(os.fspath(run_dir), f"{name}.rpc.sock")
    if len(path.encode()) > 100:  # sun_path limit
        raise ValueError(f"socket path too long ({len(path)} bytes): use a shorter run_dir")
    return path


class ServiceRuntime:
    """A request/response plugin: ``entry(args)`` returns a handler served over nodecage.rpc.

    The status file is written from the start (``ready`` false while the handler is
    being built), so a slow start-up (e.g. importing ComfyUI) is not taken for a hang.
    """

    def __init__(self, cfg: dict[str, Any]) -> None:
        self.cfg = cfg
        self.name: str = cfg["name"]
        self.status_path = Path(cfg["status_path"])
        self.address = service_address(cfg["run_dir"], self.name)
        self.stop = threading.Event()
        self.ready = False
        self.server: Any = None
        self.started = time.time()

    def _status(self) -> dict[str, Any]:
        return {
            "pid": os.getpid(),
            "time": time.time(),
            "service": self.address,
            "ready": self.ready,
            "calls": self.server.calls if self.server is not None else 0,
            "sandbox": self.cfg.get("sandbox_applied"),
        }

    def _write_status(self) -> None:
        _write_status_file(self.status_path, self._status())

    def _status_loop(self) -> None:
        while not self.stop.wait(STATUS_INTERVAL):
            try:
                self._write_status()
            except Exception as exc:
                print(f"nodecage: status write failed: {exc}", file=sys.stderr, flush=True)

    def run(self, factory: Callable[[dict[str, Any]], Callable[[Any], Any]]) -> int:
        from . import connector
        from .rpc import Server

        def on_signal(*_: object) -> None:
            self.stop.set()
            if self.server is not None:
                self.server.stop()

        signal.signal(signal.SIGTERM, on_signal)
        signal.signal(signal.SIGINT, on_signal)
        self._write_status()
        threading.Thread(target=self._status_loop, name="nodecage-status", daemon=True).start()
        handler = factory(self.cfg.get("args", {}))
        self.server = Server(connector.listen(self.address), handler)  # type: ignore[arg-type]
        self.ready = True
        self._write_status()
        print(f"nodecage: service {self.name} pid {os.getpid()} ready at {self.address}", flush=True)
        try:
            self.server.serve_forever()
        finally:
            self.stop.set()
            try:
                self._write_status()
            except Exception:
                pass
        return 0


def _watch_host(host_pid: int, interval: float = 0.2) -> None:
    """Die with the host: if it goes away (SIGKILL, SIGTERM without cleanup, crash), the plugin and
    its own children (one process group: the host starts plugins in a new session) are killed.
    Polling instead of PR_SET_PDEATHSIG, which fires when the spawning *thread* exits."""

    def loop() -> None:
        while os.getppid() == host_pid:
            time.sleep(interval)
        try:
            os.killpg(0, signal.SIGKILL)
        finally:
            os._exit(70)

    if os.getppid() != host_pid:  # host gone before we got here
        os._exit(70)
    threading.Thread(target=loop, name="nodecage-host-watch", daemon=True).start()


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 1:
        print("usage: python -m nodecage.plugin <config.json | ->", file=sys.stderr)
        return 2
    if argv[0] == "-":  # from the host: the config arrives on stdin, never through run_dir
        cfg = json.loads(sys.stdin.buffer.read())
        sys.stdin.close()
    else:
        cfg = json.loads(Path(argv[0]).read_text())
    for p in reversed(cfg.get("pythonpath", [])):
        sys.path.insert(0, p)
    box = cfg.get("sandbox")
    if box:  # before any plugin code is imported; cannot be undone
        from nodecage import sandbox

        policy = sandbox.Policy(
            read=box["read"],
            write=box["write"],
            network=box["network"],
            mode=box["mode"],
            fs_method=box.get("fs_method", "auto"),
            protect_pids=box.get("protect_pids", []),
            unix_sockets=box.get("unix_sockets", False),
            list_dirs=box.get("list", []),
        )
        try:
            cfg["sandbox_applied"] = sandbox.apply(policy).as_dict()
        except sandbox.SandboxError as exc:
            print(f"nodecage: {exc}", file=sys.stderr, flush=True)
            return 78  # EX_CONFIG: host.EXIT_SANDBOX_REFUSED
    if cfg.get("connector_fd") is not None:  # sandboxed: Unix sockets come from the host
        from . import connector

        connector.install(int(cfg["connector_fd"]))
    if cfg.get("host_pid"):
        _watch_host(int(cfg["host_pid"]))
    fn = load_entry(cfg["entry"])
    if cfg.get("service"):
        return ServiceRuntime(cfg).run(fn)  # type: ignore[arg-type]  # a service entry is a handler factory
    return Runtime(cfg).run(fn)


if __name__ == "__main__":
    sys.exit(main())
