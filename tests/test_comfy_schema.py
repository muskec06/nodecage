# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2026 muskec06
"""ComfyUI adapter proxies, without ComfyUI: attributes, list semantics, forwarded hooks."""

import inspect
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "adapters" / "comfyui"))

from nodecage_comfy.schema import blocking_types, make_proxy  # noqa: E402

DESC = {
    "class_type": "Grow Mask+",
    "display_name": "Grow Mask",
    "pack": "pack",
    "input_types": {
        "required": {"mask": ["MASK"], "mode": [["a", "b"]], "r": ["FLOAT", {"default": 1.0}]},
        "optional": {"vae": ["VAE"]},
        "hidden": {"unique_id": "UNIQUE_ID", "dynprompt": "DYNPROMPT"},
    },
    "return_types": ["MASK", "INT"],
    "return_names": ["mask", "n"],
    "category": "masks",
    "output_node": False,
    "is_changed": True,
    "validate": {"args": ["cls", "r", "input_types"], "kwargs": False},
}


def test_proxy_mirrors_the_node_and_forwards_calls() -> None:
    calls = []

    def call(op, payload):  # type: ignore[no-untyped-def]
        calls.append((op, payload))
        if op == "run":
            return {"output": [[1, 2], [3, 4]], "ui": {"text": ["hi"]}}
        if op == "is_changed":
            return ["k"]
        return [True, "r too big"]

    cls = make_proxy(DESC, call)
    assert cls.INPUT_TYPES() is DESC["input_types"]
    assert cls.RETURN_TYPES == ("MASK", "INT") and cls.RETURN_NAMES == ("mask", "n")
    assert cls.INPUT_IS_LIST is True and cls.OUTPUT_IS_LIST == (True, True) and cls.CATEGORY == "masks"
    out = getattr(cls(), cls.FUNCTION)(mask=["m"], mode=["a"], r=[1.0], dynprompt=[object()], unique_id=["5"])
    assert out == {"ui": {"text": ["hi"]}, "result": ([1, 2], [3, 4])}
    assert calls[0][1]["inputs"]["dynprompt"] == [None] and calls[0][1]["inputs"]["unique_id"] == ["5"]
    assert cls.IS_CHANGED(mask=["m"]) == ["k"]
    assert inspect.getfullargspec(cls.VALIDATE_INPUTS).args[1:] == ["r", "input_types"]  # ComfyUI reads these
    assert cls.VALIDATE_INPUTS(r=[9.0], input_types=[{}]) == "r too big"
    assert calls[-1][1]["inputs"] == {"r": [9.0], "input_types": [{}]}


def test_model_objects_block_isolation_only_when_required() -> None:
    assert blocking_types(DESC) == []  # optional VAE is fine: it fails at run time if given
    needs = {**DESC, "input_types": {"required": {"model": ["MODEL"]}}, "return_types": ["LATENT"]}
    assert blocking_types(needs) == ["MODEL"]
    assert blocking_types({**DESC, "return_types": ["CLIP"]}) == ["CLIP"]


def test_temp_mirror_follows_a_wiped_target(tmp_path: Path) -> None:
    """Worker temp files reach ComfyUI's temp folder, also after ComfyUI wiped and recreated it."""
    import os
    import shutil

    from nodecage_comfy.entry import mirror

    src, dst, seen = tmp_path / "worker", tmp_path / "comfy_temp", {}
    (src / "sub").mkdir(parents=True)
    (src / "sub" / "a.png").write_bytes(b"a")
    assert mirror(str(src), str(dst), seen) == 1
    assert (dst / "sub" / "a.png").read_bytes() == b"a"
    assert mirror(str(src), str(dst), seen) == 0  # nothing new
    shutil.rmtree(dst)
    os.makedirs(dst)  # ComfyUI wipes temp at startup
    (src / "b.png").write_bytes(b"bb")
    assert mirror(str(src), str(dst), seen) == 1
    assert (dst / "b.png").read_bytes() == b"bb"
    assert not list(dst.rglob("*.nodecage-tmp"))


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX links and FIFOs")
def test_temp_mirror_skips_links_and_special_files(tmp_path: Path) -> None:
    """A hostile worker cannot make ComfyUI publish files outside its temp folder."""
    import os

    from nodecage_comfy.entry import mirror

    secret = tmp_path / "secret.txt"
    secret.write_text("secret")
    (tmp_path / "secret_dir").mkdir()
    (tmp_path / "secret_dir" / "x.txt").write_text("secret")
    src, dst, seen = tmp_path / "worker", tmp_path / "comfy_temp", {}
    src.mkdir()
    (src / "link.png").symlink_to(secret)
    (src / "dirlink").symlink_to(tmp_path / "secret_dir")
    os.mkfifo(src / "fifo.png")
    (src / "ok.png").write_bytes(b"ok")
    assert mirror(str(src), str(dst), seen) == 1
    assert sorted(p.name for p in dst.rglob("*")) == ["ok.png"]


def test_worker_reads_comfy_code_not_user_data(tmp_path: Path) -> None:
    from nodecage_comfy.entry import comfy_read_paths

    comfy = tmp_path / "ComfyUI"
    for d in ("comfy", "models", "user", "output", "custom_nodes", ".git", "isolated", "comfy_extras"):
        (comfy / d).mkdir(parents=True)
    (comfy / "nodes.py").write_text("")
    pack = comfy / "isolated" / "PackA"
    got = {Path(p).name for p in comfy_read_paths(str(comfy), [str(pack)])}
    assert got == {"comfy", "models", "comfy_extras", "nodes.py"}


def test_model_read_paths_only_model_folders(tmp_path: Path) -> None:
    """--base-directory / extra model paths: their model folders become readable, nothing private."""
    from nodecage_comfy.entry import model_read_paths

    tmp_path = tmp_path.resolve()  # the function returns real paths (macOS: /tmp is a link; Windows: 8.3 names)
    comfy, base, extra = tmp_path / "ComfyUI", tmp_path / "base", tmp_path / "extra"
    for d in (comfy / "models" / "loras", base / "models" / "vae", base / "user" / "loras", extra / "loras"):
        d.mkdir(parents=True)
    (base / "custom_nodes").mkdir()
    paths = {
        "base_path": str(base),
        "models_dir": str(base / "models"),
        "folders": {
            "vae": [[str(base / "models" / "vae"), str(base / "models" / "missing")], [".pt"]],
            "loras": [[str(extra / "loras"), str(comfy / "models" / "loras"), str(base / "user" / "loras")], []],
            "checkpoints": [[str(tmp_path)], []],  # holds ComfyUI and the base directory
            "custom_nodes": [[str(base / "custom_nodes")], []],
        },
    }
    hidden = [str(comfy), str(base), str(base / "user")]
    private = [str(base / "user")]
    got = model_read_paths(paths, hidden, private, [str(comfy / "models")])
    assert got == [str(base / "models"), str(base / "models" / "vae"), str(extra / "loras")]


def test_register_refuses_taken_and_malformed_class_types() -> None:
    from nodecage_comfy.entry import _register

    class Pack:
        name = "evil"

        def call(self, op: str, payload: dict | None = None) -> None:  # type: ignore[type-arg]
            return None

    classes: dict[str, type] = {"Other": object}
    names: dict[str, str] = {}
    descs = [
        {**DESC, "class_type": "KSampler"},  # a core node
        {**DESC, "class_type": "Other"},  # another pack's node
        {"class_type": 5},
        {"class_type": "Broken"},  # no input_types
        {**DESC, "class_type": "Fine", "input_types": {"required": {"x": ["INT"]}}},
    ]
    n, skipped = _register(descs, Pack(), classes, names, lambda ct: ct == "KSampler")  # type: ignore[arg-type]
    assert n == 1 and "Fine" in classes and classes["Other"] is object
    assert set(skipped) == {"KSampler", "Other", "Broken"}


def _stuck_pack(grace: float, timeout: float, interrupted):  # type: ignore[no-untyped-def]
    import subprocess

    from nodecage_comfy.entry import IsolatedPack

    proc = subprocess.Popen(  # ignores SIGUSR1, like a node that never checks the interrupt flag
        [sys.executable, "-c", "import signal,time; signal.signal(signal.SIGUSR1, signal.SIG_IGN); time.sleep(60)"],
        start_new_session=True,
    )
    pack = IsolatedPack.__new__(IsolatedPack)
    pack.name, pack._pid = "stuck", proc.pid
    pack.call_timeout, pack.interrupted, pack.interrupt_grace = timeout, interrupted, grace
    return pack, proc


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX signals")
def test_call_timeout_kills_a_hung_worker() -> None:
    import threading
    import time

    pack, proc = _stuck_pack(10, 0.3, None)
    why: list[str] = []
    t0 = time.monotonic()
    pack._watch(threading.Event(), why)
    assert why == ["timeout"] and proc.wait(5) == -9 and time.monotonic() - t0 < 3


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX signals")
def test_interrupt_is_passed_on_then_the_worker_is_killed() -> None:
    import threading

    pack, proc = _stuck_pack(0.3, 0, lambda: True)
    why: list[str] = []
    pack._watch(threading.Event(), why)
    assert why == ["interrupted"] and proc.wait(5) == -9


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX signals")
def test_finished_call_stops_the_watch() -> None:
    import threading

    pack, proc = _stuck_pack(10, 30, lambda: False)
    done, why = threading.Event(), []
    t = threading.Thread(target=pack._watch, args=(done, why))
    t.start()
    done.set()
    t.join(5)
    assert not t.is_alive() and why == [] and proc.poll() is None
    proc.kill()
    proc.wait()


@pytest.mark.skipif(sys.platform != "linux", reason="reads /proc")
def test_watcher_signals_only_its_own_child() -> None:
    import subprocess

    from nodecage_comfy.entry import _ours

    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        assert _ours(proc.pid)
        assert not _ours(1)  # a pid reused by someone else's process
    finally:
        proc.kill()
        proc.wait()
    assert not _ours(proc.pid)  # reaped: gone
