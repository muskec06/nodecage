# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2026 muskec06
"""Service plugins: request/response through the host, with restart after a crash."""

import sys
import time
from pathlib import Path

import pytest

from nodecage import rpc
from nodecage.host import Host, RestartPolicy

torch = pytest.importorskip("torch")
pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="needs AF_UNIX sockets (Linux target)")
TESTS = str(Path(__file__).resolve().parent)


def test_service_call_crash_and_restart(tmp_path: Path) -> None:
    # generous heartbeat limit: a slow CI runner can stall the restarted plugin while torch imports
    pol = RestartPolicy(backoff_base=0.1, backoff_max=0.2, health_timeout=30.0)
    with Host(tmp_path, pythonpath=[TESTS]) as host:
        p = host.spawn("svc", "service_plugins:make", args={"factor": 3, "startup_s": 1.0}, service=True, policy=pol)
        first = host.wait_ready("svc", timeout=60)
        addr = host.service_address("svc")
        with rpc.Client.connect(addr) as c:
            with c.call({"x": torch.arange(4)}) as r:
                assert r.value["y"].tolist() == [0, 3, 6, 9]
            pid = c.call({"op": "pid"}).value
            with pytest.raises(rpc.RpcClosed):
                c.call({"op": "crash"})
        assert host.wait_ready("svc", timeout=60, not_pid=first) != first  # no stale "ready" from the dead one
        assert p.restarts == 1
        with rpc.Client.connect(addr) as c:
            assert c.call({"op": "pid"}).value != pid
            assert c.call({"x": 2}).value == {"y": 6}
        deadline = time.monotonic() + 5  # the status file trails by up to one interval
        while (host.status("svc") or {}).get("calls") != 2:
            assert time.monotonic() < deadline, host.status("svc")
            time.sleep(0.05)


def test_service_that_never_gets_ready_fails(tmp_path: Path) -> None:
    """A service that dies while booting is never 'stable', however long the boot: FAILED, not endless restarts."""
    from nodecage.host import PluginState

    pol = RestartPolicy(backoff_base=0.01, backoff_max=0.02, max_restarts=3, stable_after=0.1)
    with Host(tmp_path, pythonpath=[TESTS]) as host:
        p = host.spawn(
            "svc", "service_plugins:make", args={"startup_s": 0.5, "fail_start": True}, service=True, policy=pol
        )
        deadline = time.monotonic() + 60
        while p.state is not PluginState.FAILED:
            assert time.monotonic() < deadline, (p.state, p.restarts)
            time.sleep(0.05)
        assert p.restarts == 3
