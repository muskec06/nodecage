# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2026 muskec06
"""Plugin manifest (``plugin.toml``): what a plugin needs, declared before it runs.

Example::

    [plugin]
    name = "transform"
    version = "0.1.0"
    entry = "plugin.py:transform"   # file relative to this manifest, or "package.module:function"
    vram_mb = 512                   # budget for the VRAM broker

    [[inputs]]
    topic = "frames"
    shape = [3, 256, 256]
    dtype = "float32"

    [[outputs]]
    topic = "processed"
    shape = [3, 256, 256]
    dtype = "float32"
    slots = 4                       # optional, default 4
    policy = "block"                # or "drop_oldest"
    backend = "auto"                # "auto" (cuda if available), "cuda" or "shm"

    [permissions]                   # enforced by nodecage.sandbox (Linux)
    fs_read = ["."]                 # paths relative to the manifest; "." = own folder
    fs_write = []
    network = "none"                # "none" | "local" | "open"
    env = []                        # extra environment variables passed on (default: a safe allowlist)

    [args]                          # free-form, passed to the plugin as ctx.args
    period = 0.01

Unknown keys are errors (a typo must not silently change behaviour).
"""

from __future__ import annotations

import re
import tomllib
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from . import dtypes
from .bus import _TOPIC, POLICIES

MANIFEST_NAME = "plugin.toml"
VERSION = re.compile(r"^\d+\.\d+\.\d+(?:[-+][0-9A-Za-z.-]+)?$")
NETWORK = ("none", "local", "open")
BACKENDS = ("auto", "cuda", "shm")
MAX_SLOTS = 0xFFFF


class ManifestError(ValueError):
    def __init__(self, source: str, problems: list[str]) -> None:
        self.source = source
        self.problems = problems
        super().__init__(f"{source}:\n  " + "\n  ".join(problems))


@dataclass(frozen=True)
class TopicSpec:
    topic: str
    shape: tuple[int, ...]
    dtype: str


@dataclass(frozen=True)
class OutputSpec(TopicSpec):
    slots: int = 4
    policy: str = "block"
    backend: str = "auto"

    def pool_spec(self) -> dict[str, Any]:
        return {
            "shape": list(self.shape),
            "dtype": self.dtype,
            "slots": self.slots,
            "policy": self.policy,
            "backend": self.backend,
        }


@dataclass(frozen=True)
class Permissions:
    fs_read: tuple[str, ...] = (".",)
    fs_write: tuple[str, ...] = ()
    network: str = "none"
    env: tuple[str, ...] = ()
    unix_sockets: bool = False  # may open Unix sockets itself (e.g. NVIDIA MPS); see nodecage.sandbox


@dataclass(frozen=True)
class Manifest:
    name: str
    version: str
    entry: str
    path: Path  # the plugin.toml this came from (or a virtual path)
    inputs: tuple[TopicSpec, ...] = ()
    outputs: tuple[OutputSpec, ...] = ()
    vram_mb: int = 0
    permissions: Permissions = field(default_factory=Permissions)
    args: dict[str, Any] = field(default_factory=dict)

    @property
    def root(self) -> Path:
        return self.path.parent

    def resolved_entry(self) -> str:
        """Entry with a file path made absolute (relative to the manifest folder)."""
        target, _, attr = self.entry.rpartition(":")
        if target.endswith(".py"):
            return f"{(self.root / target).resolve()}:{attr}"
        return self.entry

    def with_overrides(
        self,
        *,
        shape: tuple[int, ...] | None = None,
        backend: str | None = None,
        args: dict[str, Any] | None = None,
    ) -> Manifest:
        """Copy with every topic's shape and/or every output's backend replaced, and args merged."""
        ins = tuple(replace(t, shape=shape) if shape else t for t in self.inputs)
        outs = tuple(
            replace(o, **({"shape": shape} if shape else {}), **({"backend": backend} if backend else {}))
            for o in self.outputs
        )
        return replace(self, inputs=ins, outputs=outs, args={**self.args, **(args or {})})


# ---------------------------------------------------------------------- parsing


class _Checker:
    def __init__(self) -> None:
        self.problems: list[str] = []

    def err(self, where: str, msg: str) -> None:
        self.problems.append(f"{where}: {msg}")

    def table(self, data: Any, where: str, required: set[str], optional: set[str]) -> dict[str, Any]:
        if not isinstance(data, dict):
            self.err(where, "must be a table")
            return {}
        for key in sorted(set(data) - required - optional):
            self.err(where, f"unknown key {key!r}")
        for key in sorted(required - set(data)):
            self.err(where, f"missing key {key!r}")
        return data

    def typed(self, data: dict[str, Any], key: str, where: str, kind: type | tuple[type, ...], default: Any) -> Any:
        if key not in data:
            return default
        value = data[key]
        if not isinstance(value, kind) or (kind is int and isinstance(value, bool)):
            self.err(f"{where}.{key}", f"must be {getattr(kind, '__name__', kind)}, got {type(value).__name__}")
            return default
        return value

    def topic_spec(self, data: Any, where: str, output: bool) -> TopicSpec | OutputSpec | None:
        optional = {"slots", "policy", "backend"} if output else set()
        t = self.table(data, where, {"topic", "shape", "dtype"}, optional)
        if not t:
            return None
        n_before = len(self.problems)
        topic = self.typed(t, "topic", where, str, "")
        if topic and not _TOPIC.match(topic):
            self.err(f"{where}.topic", f"bad topic name {topic!r} (letters, digits, _ . -; at most 64)")
        shape = self.typed(t, "shape", where, list, [])
        if not shape or not all(isinstance(d, int) and not isinstance(d, bool) and d > 0 for d in shape):
            self.err(f"{where}.shape", "must be a non-empty list of positive integers")
        dtype = self.typed(t, "dtype", where, str, "")
        if dtype and dtype not in dtypes.DTYPES:
            self.err(f"{where}.dtype", f"unknown dtype {dtype!r}; known: {', '.join(dtypes.DTYPES)}")
        if not output:
            return None if len(self.problems) > n_before else TopicSpec(topic, tuple(shape), dtype)
        slots = self.typed(t, "slots", where, int, 4)
        if not 1 <= slots <= MAX_SLOTS:
            self.err(f"{where}.slots", f"must be in 1..{MAX_SLOTS}")
        policy = self.typed(t, "policy", where, str, "block")
        if policy not in POLICIES:
            self.err(f"{where}.policy", f"must be one of {POLICIES}")
        backend = self.typed(t, "backend", where, str, "auto")
        if backend not in BACKENDS:
            self.err(f"{where}.backend", f"must be one of {BACKENDS}")
        if len(self.problems) > n_before:
            return None
        return OutputSpec(topic, tuple(shape), dtype, slots, policy, backend)


def parse(data: dict[str, Any], path: Path) -> Manifest:
    """Validate a decoded manifest. Raises ManifestError listing every problem."""
    c = _Checker()
    top = c.table(data, "manifest", {"plugin"}, {"inputs", "outputs", "permissions", "args"})
    plug = c.table(top.get("plugin", {}), "plugin", {"name", "version", "entry"}, {"vram_mb", "description"})
    name = c.typed(plug, "name", "plugin", str, "")
    if name and not _TOPIC.match(name):
        c.err("plugin.name", f"bad name {name!r} (letters, digits, _ . -; at most 64)")
    version = c.typed(plug, "version", "plugin", str, "")
    if version and not VERSION.match(version):
        c.err("plugin.version", f"{version!r} is not MAJOR.MINOR.PATCH")
    entry = c.typed(plug, "entry", "plugin", str, "")
    if entry:
        target, sep, attr = entry.rpartition(":")
        if not sep or not target or not attr.isidentifier():
            c.err("plugin.entry", "must be 'file.py:function' or 'package.module:function'")
        elif target.endswith(".py") and not (path.parent / target).is_file():
            c.err("plugin.entry", f"file {target!r} not found next to the manifest")
    vram_mb = c.typed(plug, "vram_mb", "plugin", int, 0)
    if vram_mb < 0:
        c.err("plugin.vram_mb", "must be >= 0")

    def specs(key: str, output: bool) -> list[Any]:
        raw = top.get(key, [])
        if not isinstance(raw, list):
            c.err(key, f"must be an array of tables ([[{key}]])")
            return []
        found = [c.topic_spec(item, f"{key}[{i}]", output) for i, item in enumerate(raw)]
        return [s for s in found if s is not None]

    inputs = specs("inputs", False)
    outputs = specs("outputs", True)
    if len(inputs) > 1:
        c.err("inputs", "at most one input topic is supported for now")
    seen: set[str] = set()
    for s in [*inputs, *outputs]:
        if s.topic in seen:
            c.err("topics", f"topic {s.topic!r} listed twice")
        seen.add(s.topic)

    perm_keys = {"fs_read", "fs_write", "network", "env", "unix_sockets"}
    perm = c.table(top.get("permissions", {}), "permissions", set(), perm_keys)
    fs_read = c.typed(perm, "fs_read", "permissions", list, ["."])
    fs_write = c.typed(perm, "fs_write", "permissions", list, [])
    for key, paths in (("fs_read", fs_read), ("fs_write", fs_write)):
        if not all(isinstance(p, str) and p for p in paths):
            c.err(f"permissions.{key}", "must be a list of non-empty strings")
    env = c.typed(perm, "env", "permissions", list, [])
    if not all(isinstance(x, str) and x for x in env):
        c.err("permissions.env", "must be a list of variable names")
    network = c.typed(perm, "network", "permissions", str, "none")
    if network not in NETWORK:
        c.err("permissions.network", f"must be one of {NETWORK}")
    unix_sockets = c.typed(perm, "unix_sockets", "permissions", bool, False)
    args = c.typed(top, "args", "manifest", dict, {})

    if c.problems:
        raise ManifestError(str(path), c.problems)
    return Manifest(
        name=name,
        version=version,
        entry=entry,
        path=path,
        inputs=tuple(inputs),
        outputs=tuple(outputs),
        vram_mb=vram_mb,
        permissions=Permissions(tuple(fs_read), tuple(fs_write), network, tuple(env), unix_sockets),
        args=dict(args),
    )


def load(path: str | Path) -> Manifest:
    """Load a plugin.toml file (or a folder containing one)."""
    p = Path(path)
    if p.is_dir():
        p = p / MANIFEST_NAME
    try:
        data = tomllib.loads(p.read_text())
    except FileNotFoundError:
        raise ManifestError(str(p), ["file not found"]) from None
    except tomllib.TOMLDecodeError as exc:
        raise ManifestError(str(p), [f"invalid TOML: {exc}"]) from None
    return parse(data, p.resolve())


def discover(folder: str | Path) -> list[Manifest]:
    """Every ``plugin.toml`` in ``folder`` and its direct subfolders, sorted by name."""
    root = Path(folder)
    if not root.is_dir():
        raise ManifestError(str(root), ["not a folder"])
    paths = sorted({*root.glob(MANIFEST_NAME), *root.glob(f"*/{MANIFEST_NAME}")})
    if not paths:
        raise ManifestError(str(root), [f"no {MANIFEST_NAME} found (looked in the folder and its subfolders)"])
    errors: list[str] = []
    found: list[Manifest] = []
    for p in paths:
        try:
            found.append(load(p))
        except ManifestError as exc:
            errors += [f"{exc.source}: {msg}" for msg in exc.problems]
    if errors:
        raise ManifestError(str(root), errors)
    return sorted(found, key=lambda m: m.name)


def check_chain(manifests: list[Manifest]) -> list[str]:
    """Check how plugins fit together. Raises on errors, returns warnings."""
    errors: list[str] = []
    warnings: list[str] = []
    names: dict[str, Manifest] = {}
    publishers: dict[str, tuple[Manifest, OutputSpec]] = {}
    for m in manifests:
        if m.name in names:
            errors.append(f"plugin name {m.name!r} used twice ({names[m.name].path}, {m.path})")
        names[m.name] = m
        for o in m.outputs:
            if o.topic in publishers:
                errors.append(f"topic {o.topic!r} has two publishers: {publishers[o.topic][0].name}, {m.name}")
            publishers[o.topic] = (m, o)
    subscribed: set[str] = set()
    for m in manifests:
        for i in m.inputs:
            subscribed.add(i.topic)
            pub = publishers.get(i.topic)
            if pub is None:
                warnings.append(f"{m.name}: input {i.topic!r} has no publisher in this chain")
                continue
            o = pub[1]
            if (o.shape, o.dtype) != (i.shape, i.dtype):
                errors.append(
                    f"{m.name}: input {i.topic!r} expects {list(i.shape)} {i.dtype}, "
                    f"{pub[0].name} publishes {list(o.shape)} {o.dtype}"
                )
    for topic, (m, _) in publishers.items():
        if topic not in subscribed:
            warnings.append(f"{m.name}: output {topic!r} has no subscriber in this chain")
    if errors:
        raise ManifestError("chain", errors)
    return warnings
