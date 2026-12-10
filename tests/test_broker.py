# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2026 muskec06
import sys
import threading
import time
from pathlib import Path

import pytest

from nodecage.broker import Broker, BrokerClient, BrokerError, Residency

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="needs AF_UNIX sockets (Linux target)")
HERE = Path(__file__).resolve().parent


def wait_until(cond, timeout: float = 10.0) -> bool:  # type: ignore[no-untyped-def]
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if cond():
            return True
        time.sleep(0.01)
    return False


@pytest.fixture
def broker(tmp_path: Path):  # type: ignore[no-untyped-def]
    b = Broker(str(tmp_path / "broker.sock"), 100, context_mb=10, quantum_s=0.1)
    yield b
    b.close()


def test_refuses_what_can_never_fit(broker: Broker) -> None:
    with pytest.raises(BrokerError, match="can never fit"):
        BrokerClient(broker.path, "huge", 95)  # 95 + 10 context > 100
    BrokerClient(broker.path, "ok", 80)
    with pytest.raises(BrokerError, match="can never fit"):
        BrokerClient(broker.path, "second", 81)  # 2 contexts (20) + 81 > 100


def test_evicts_lru_after_use_and_quantum(broker: Broker) -> None:
    stop = threading.Event()
    a = BrokerClient(broker.path, "a", 50)
    b = BrokerClient(broker.path, "b", 50)  # 20 context + 50 + 50 > 100: never both
    assert a.acquire(stop)
    got_b = threading.Event()
    threading.Thread(target=lambda: b.acquire(stop) and got_b.set(), daemon=True).start()
    time.sleep(0.3)
    assert not got_b.is_set()  # a has not processed a frame yet: it may not be evicted
    assert not a.unload_requested()
    a.used()
    assert wait_until(a.unload_requested)
    assert not got_b.is_set()  # b waits until a really released the memory
    a.released()
    assert got_b.wait(5)
    snap = broker.snapshot()
    assert snap["plugins"]["a"]["state"] == Residency.UNLOADED
    assert snap["plugins"]["b"]["state"] == Residency.LOADED
    assert broker.stats.peak_reserved_mb <= 100
    stop.set()


def test_fifo_no_overtaking(broker: Broker) -> None:
    stop = threading.Event()
    clients = {n: BrokerClient(broker.path, n, 40) for n in "abc"}  # 30 context, room for one 40 MB model
    order: list[str] = []
    assert clients["a"].acquire(stop)
    clients["a"].used()

    def want(n: str) -> None:
        if clients[n].acquire(stop):
            order.append(n)

    tb = threading.Thread(target=want, args=("b",), daemon=True)
    tb.start()
    time.sleep(0.05)
    tc = threading.Thread(target=want, args=("c",), daemon=True)
    tc.start()
    assert wait_until(clients["a"].unload_requested)
    clients["a"].released()
    assert wait_until(lambda: order == ["b"])
    clients["b"].used()
    assert wait_until(clients["b"].unload_requested)
    clients["b"].released()
    assert wait_until(lambda: order == ["b", "c"])
    stop.set()


def test_disconnect_frees_reservation(broker: Broker) -> None:
    stop = threading.Event()
    a = BrokerClient(broker.path, "a", 70)
    assert a.acquire(stop)
    assert broker.reserved_mb() == 80
    a.close()
    assert wait_until(lambda: broker.reserved_mb() == 0)
    b = BrokerClient(broker.path, "b", 80)
    assert b.acquire(stop)


def test_two_models_that_do_not_fit_share_the_budget(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    from nodecage.host import Host

    ledger, out = tmp_path / "ledger.txt", tmp_path / "sink.txt"
    spec = {"shape": [64], "dtype": "float32", "slots": 4}
    args = {"ledger": str(ledger), "load_s": 0.05}
    # budget 100: 3 x 10 MB context (a, b and the source... only a and b register) + one 60 MB model
    with Host(tmp_path / "run", vram_budget_mb=100, context_mb=10, quantum_s=0.2) as host:
        host.spawn("src", f"{HERE / 'vram_plugins.py'}:source", outputs={"frames": spec})
        host.spawn(
            "a", f"{HERE / 'vram_plugins.py'}:big_a", inputs=["frames"], outputs={"a_out": spec}, args=args, vram_mb=60
        )
        host.spawn(
            "b", f"{HERE / 'vram_plugins.py'}:big_b", inputs=["a_out"], outputs={"b_out": spec}, args=args, vram_mb=60
        )
        host.spawn("sink", f"{HERE / 'vram_plugins.py'}:sink", inputs=["b_out"], args={"out": str(out)})
        assert wait_until(lambda: out.exists() and len(out.read_text().split("\n")) > 40, timeout=90), (
            host.tail("a"),
            host.tail("b"),
            host.broker.snapshot() if host.broker else None,
        )
        assert host.broker is not None
        assert host.broker.stats.peak_reserved_mb <= 100
        assert host.broker.stats.evictions >= 2  # they really took turns
    events = ledger.read_text().split()
    loaded: set[str] = set()
    for e in events:  # file order is causal: unload is written before the broker grants the other
        name = e[1:]
        if e[0] == "+":
            loaded.add(name)
            assert len(loaded) == 1, f"both models loaded at once: {events}"
        else:
            loaded.discard(name)
    assert events.count("+a") >= 2 and events.count("+b") >= 2  # evicted plugins reload when work comes
    rows = [line.split() for line in out.read_text().splitlines()]
    assert all(ok == "1" for _, ok in rows)
    vals = [float(v) for v, _ in rows]
    assert vals == sorted(vals)  # in order through both models


def test_idle_holder_is_evicted_before_quantum(tmp_path: Path) -> None:
    b = Broker(str(tmp_path / "b.sock"), 100, context_mb=10, quantum_s=60)
    try:
        stop = threading.Event()
        a = BrokerClient(b.path, "a", 50)
        c = BrokerClient(b.path, "c", 50)
        assert a.acquire(stop)
        a.used()
        t = threading.Thread(target=lambda: c.acquire(stop), daemon=True)
        t.start()
        time.sleep(0.2)
        assert not a.unload_requested()  # busy and inside its 60 s quantum
        a.idle()
        assert wait_until(a.unload_requested, timeout=5)
        stop.set()
        t.join(5)
    finally:
        b.close()


def test_vram_bench_cpu(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    import json
    import subprocess

    out = tmp_path / "v.json"
    cmd = [
        sys.executable,
        str(HERE.parent / "bench" / "vram_bench.py"),
        "--device",
        "cpu",
        "--frames",
        "12",
        "--budget-mb",
        "1200",
        "--out",
        str(out),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300, check=False)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    r = json.loads(out.read_text())["results"]
    assert r["unlimited"]["broker"]["evictions"] == 0
    assert r["budget"]["broker"]["evictions"] >= 2 and r["budget"]["broker"]["peak_reserved_mb"] <= 1200


def test_bad_hellos_and_messages_do_not_stop_the_broker(broker: Broker) -> None:
    from multiprocessing.connection import Client

    for hello in [
        ("hello", "a", -5),
        ("hello", "b", 10**9),
        ("hello", "c", "10"),
        ("hello", 3, 10),
        (),
        "x",
        ("hello",),
    ]:
        with Client(broker.path, family="AF_UNIX") as c:
            c.send(hello)
            assert c.recv()[0] == "refused"
    with Client(broker.path, family="AF_UNIX") as raw:
        raw.send(("hello", "rude", 10))
        assert raw.recv()[0] == "welcome"
        raw.send(())  # malformed message: only this plugin is dropped
        assert wait_until(lambda: "rude" not in broker.snapshot()["plugins"])
    ok = BrokerClient(broker.path, "ok", 10)
    assert "ok" in broker.snapshot()["plugins"]
    ok.close()


def test_attached_connection_is_bound_to_its_plugin(broker: Broker) -> None:
    from multiprocessing.connection import Connection

    sock = broker.attach("alice")
    with pytest.raises(OSError):
        broker.attach("alice")  # one pending connection per plugin
    with Connection(sock.detach()) as c:
        c.send(("hello", "bob", 10))  # posing as another plugin
        assert c.recv()[0] == "refused"
    with pytest.raises(BrokerError, match="through the host"):
        BrokerClient(broker.path, "alice", 10)  # reserved name over the plain socket
    with Connection(broker.attach("alice").detach()) as c:
        c.send(("hello", "alice", 10))
        assert c.recv()[0] == "welcome"
        assert wait_until(lambda: "alice" in broker.snapshot()["plugins"])


def test_a_plugin_that_never_reads_cannot_freeze_the_broker(broker: Broker) -> None:
    from multiprocessing.connection import Connection

    c = Connection(broker.attach("evil").detach())
    c.send(("hello", "evil", 10))
    assert c.recv()[0] == "welcome"

    def flood() -> None:
        try:
            for _ in range(100_000):
                c.send(("acquire",))  # never reads the replies: the broker's send buffer fills
        except OSError:
            pass

    threading.Thread(target=flood, daemon=True).start()
    time.sleep(1.5)
    t = threading.Thread(target=broker.reserve, args=("other",), daemon=True)
    t.start()
    t.join(5)
    assert not t.is_alive()  # the broker dropped the plugin instead of blocking under its lock
    assert wait_until(lambda: "evil" not in broker.snapshot()["plugins"])
    c.close()
