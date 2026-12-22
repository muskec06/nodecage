# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2026 muskec06
import os
import signal
import sys
import time
from pathlib import Path

import pytest

from nodecage.host import Host, HostError, PluginState, RestartPolicy

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="needs AF_UNIX sockets (Linux target)")


pytest.importorskip("torch")

HERE = Path(__file__).resolve().parent
PLUGINS = HERE / "chain_plugins.py"
FRAME = {"shape": [2], "dtype": "int64", "slots": 4}


def entry(name: str) -> str:
    return f"{PLUGINS}:{name}"


def wait_for(cond, timeout: float = 60.0, what: str = "condition"):  # type: ignore[no-untyped-def]
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        v = cond()
        if v:
            return v
        time.sleep(0.05)
    raise AssertionError(f"timed out waiting for {what}")


def sink_values(path: Path) -> list[str]:
    return path.read_text().split() if path.exists() else []


def test_crash_in_middle_of_chain(tmp_path: Path) -> None:
    out = tmp_path / "sink.txt"
    with Host(tmp_path / "run") as host:
        src = host.spawn("source", entry("source"), outputs={"src": FRAME})
        mid = host.spawn(
            "middle",
            entry("middle"),
            inputs=["src"],
            outputs={"mid": FRAME},
            args={"crash_at": 60, "marker": str(tmp_path / "crashed")},
        )
        snk = host.spawn("sink", entry("sink"), inputs=["mid"], args={"out": str(out)})
        for name in ("source", "middle", "sink"):
            host.wait_running(name)
        src_pid, snk_pid, mid_pid = src.pid, snk.pid, mid.pid

        # The middle plugin dies on frame 60; the stream must go on past it.
        wait_for(lambda: mid.restarts >= 1, what="middle restart")
        host.wait_running("middle")
        wait_for(lambda: len(sink_values(out)) > 0 and int(sink_values(out)[-1]) > 200, what="stream to continue")

        assert mid.last_reason == "exit code 1"
        assert any("crashing on frame" in line for line in mid.crash_tail)
        assert mid.pid != mid_pid
        assert src.pid == src_pid and snk.pid == snk_pid  # neighbours untouched
        assert src.state is PluginState.RUNNING and snk.state is PluginState.RUNNING

        values = sink_values(out)
        assert not [v for v in values if v.startswith("ERR")]
        nums = [int(v) for v in values]
        assert nums == sorted(set(nums))  # in order, no duplicates (frames around the crash may be lost)

        # No slot leak: once the only subscriber of "src" is gone, every slot is free.
        assert host.stop("middle") == 0
        wait_for(
            lambda: (s := host.status("source")) and s["outputs"]["src"]["subscribers"] == 0,
            what="source to see no subscribers",
        )
        st = wait_for(lambda: (s := host.status("source")) and s["outputs"]["src"]["in_flight"] == 0 and s, what="free")
        assert st["outputs"]["src"]["free"] >= st["outputs"]["src"]["slots"] - 1  # at most the one being written
        assert host.stop("source") == 0
        assert host.stop("sink") == 0
    assert "plugin middle stopped" in "\n".join(host.tail("middle"))


def test_frozen_plugin_is_restarted(tmp_path: Path) -> None:
    pol = RestartPolicy(health_timeout=1.0, backoff_base=0.05)
    with Host(tmp_path) as host:
        p = host.spawn("source", entry("source"), outputs={"src": FRAME}, policy=pol)
        host.wait_running("source")
        pid = p.pid
        assert pid is not None
        os.kill(pid, signal.SIGSTOP)
        wait_for(lambda: p.restarts >= 1, timeout=20, what="restart after freeze")
        assert p.last_reason.startswith("no heartbeat")
        host.wait_running("source")
        assert p.pid != pid


def test_backoff_and_give_up(tmp_path: Path) -> None:
    pol = RestartPolicy(backoff_base=0.2, backoff_max=0.4, max_restarts=3)
    with Host(tmp_path) as host:
        t0 = time.monotonic()
        p = host.spawn("bad", entry("always_crash"), outputs={"o": FRAME}, policy=pol)
        wait_for(lambda: p.state is PluginState.FAILED, timeout=60, what="FAILED")
        elapsed = time.monotonic() - t0
        assert p.restarts == 3 and p.last_exit == 3
        assert elapsed >= 0.2 + 0.4 + 0.4  # 0.2, 0.4, then capped at 0.4
        assert "about to crash" in "\n".join(p.crash_tail)
        with pytest.raises(HostError, match="already published"):  # one publisher per topic
            host.spawn("thief", entry("always_crash"), outputs={"o": FRAME})


@pytest.mark.skipif(sys.platform != "linux", reason="Linux target; counts /dev/shm")
def test_crash_loop_does_not_leak_shared_memory(tmp_path: Path) -> None:
    """A plugin that dies right after creating its output pool, 10 times: /dev/shm stays the same."""
    before = set(os.listdir("/dev/shm"))
    pol = RestartPolicy(backoff_base=0.05, backoff_max=0.05, max_restarts=10)
    with Host(tmp_path) as host:
        p = host.spawn("bad", entry("always_crash"), outputs={"o": {**FRAME, "shape": [1 << 20]}}, policy=pol)
        wait_for(lambda: p.state is PluginState.FAILED, timeout=120, what="FAILED")
        assert p.restarts == 10

        def settled() -> bool:  # the dead plugin's resource tracker unlinks its blocks shortly after
            return not (set(os.listdir("/dev/shm")) - before)

        wait_for(settled, timeout=10, what=f"/dev/shm back to before: {set(os.listdir('/dev/shm')) - before}")


def test_clean_exit_is_not_restarted(tmp_path: Path) -> None:
    with Host(tmp_path) as host:
        p = host.spawn("finite", entry("finite"), outputs={"o": FRAME})
        wait_for(lambda: p.state is PluginState.EXITED, timeout=30, what="EXITED")
        time.sleep(0.3)
        assert p.restarts == 0 and p.last_exit == 0


def test_sigterm_stops_cleanly(tmp_path: Path) -> None:
    with Host(tmp_path) as host:
        host.spawn("source", entry("source"), outputs={"src": FRAME})
        host.wait_running("source")
        assert host.stop("source", timeout=5) == 0
        assert host.plugins["source"].state is PluginState.STOPPED
        assert not (tmp_path / "t" / "src.sock").exists()


ORPHAN_HOST = """
import sys, time
from nodecage.host import Host
with Host(sys.argv[1], pythonpath=[sys.argv[2]]) as host:
    host.spawn("svc", "service_plugins:make", service=True, permissions=None if sys.argv[3] == "open" else {})
    host.wait_ready("svc", timeout=60)
    print(host.plugins["svc"].proc.pid, flush=True)
    time.sleep(600)
"""


@pytest.mark.skipif(sys.platform != "linux", reason="Linux target; the check reads /proc")
@pytest.mark.parametrize("sig", ["SIGKILL", "SIGTERM"])
@pytest.mark.parametrize("perm", ["open", "sandboxed"])
def test_plugins_die_with_the_host(tmp_path: Path, sig: str, perm: str) -> None:
    """A host killed without cleanup (SIGKILL, or SIGTERM with Python's default handler) leaves no plugin behind."""
    import subprocess

    env = {**os.environ, "PYTHONPATH": str(HERE.parent / "src")}
    host = subprocess.Popen(
        [sys.executable, "-c", ORPHAN_HOST, str(tmp_path / "run"), str(HERE), perm],
        stdout=subprocess.PIPE,
        text=True,
        env=env,
    )
    try:
        assert host.stdout is not None
        pid = int(host.stdout.readline())
        os.kill(pid, 0)  # alive
        host.send_signal(getattr(signal, sig))
        host.wait(10)

        def gone() -> bool:
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                return True
            try:  # a zombie reparented to init counts as gone
                return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] == "Z"
            except (FileNotFoundError, ProcessLookupError):  # reaped in between (ESRCH while reading)
                return True

        wait_for(gone, timeout=5, what="plugin exit after host death")
    finally:
        host.kill()
