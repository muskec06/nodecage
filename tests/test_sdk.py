# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2026 muskec06
import sys
import time
from pathlib import Path
from typing import Any

import pytest

torch = pytest.importorskip("torch")

from nodecage.descriptor import Descriptor  # noqa: E402
from nodecage.plugin import Context, PluginDataError, check_input  # noqa: E402
from nodecage.pool import BufferPool  # noqa: E402
from nodecage.sdk import plugin  # noqa: E402

HERE = Path(__file__).resolve().parent


class FakeCtx(Context):
    """A Context with a fixed input tensor and real output slots."""

    def __init__(self, inp: Any, input_topic: str | None, outputs: dict[str, BufferPool], args: Any = None) -> None:
        super().__init__(
            args or {},
            input_topic,
            {t: {"shape": list(p.shape), "dtype": p.dtype} for t, p in outputs.items()},
        )
        self._inp = inp
        for topic, pool in outputs.items():
            self._slots[topic] = (pool, pool.acquire())

    @property
    def input(self) -> Any:
        return self._inp


@pytest.fixture
def pool():  # type: ignore[no-untyped-def]
    with BufferPool((2, 3), "float32", slots=2) as p:
        yield p


def test_return_value_is_copied_into_slot(pool: BufferPool) -> None:
    @plugin.on("a", out="b")
    def double(x):
        return x * 2

    ctx = FakeCtx(torch.ones(2, 3), "a", {"b": pool})
    assert double(ctx) is True
    assert torch.equal(ctx.output("b"), torch.full((2, 3), 2.0))


def test_write_in_place(pool: BufferPool) -> None:
    seen = {}

    @plugin.on("a", out="b")
    def inc(x, out):
        seen["ptr"] = out.data_ptr()
        torch.add(x, 1, out=out)

    ctx = FakeCtx(torch.zeros(2, 3), "a", {"b": pool})
    assert inc(ctx) is True
    assert seen["ptr"] == ctx.output("b").data_ptr()  # the real slot, no copy
    assert torch.equal(ctx.output("b"), torch.ones(2, 3))


def test_skip(pool: BufferPool) -> None:
    @plugin.on("a", out="b")
    def drop(x):
        return plugin.SKIP

    assert drop(FakeCtx(torch.zeros(2, 3), "a", {"b": pool})) is False


@pytest.mark.parametrize(
    "result, words",
    [
        (lambda: torch.zeros(3, 2), "returned [3, 2] float32"),
        (lambda: torch.zeros(2, 3, dtype=torch.float64), "returned [2, 3] float64"),
    ],
)
def test_wrong_return_says_what_manifest_wants(pool: BufferPool, result: Any, words: str) -> None:
    @plugin.on("a", out="b")
    def bad(x):
        return result()

    with pytest.raises(PluginDataError) as exc:
        bad(FakeCtx(torch.zeros(2, 3), "a", {"b": pool}))
    assert words in str(exc.value) and "manifest declares [2, 3] float32" in str(exc.value)


def test_source_and_sink(pool: BufferPool) -> None:
    @plugin.source("b")
    def make(out, ctx):
        out.fill_(ctx.seq)

    ctx = FakeCtx(None, None, {"b": pool})
    ctx.seq = 7
    assert make(ctx) is True and float(ctx.output("b")[0, 0]) == 7.0

    got = []

    @plugin.on("b")
    def show(x, ctx):
        got.append((float(x.sum()), ctx.args["k"]))

    assert show(FakeCtx(torch.ones(2, 3), "b", {}, {"k": 1})) is True
    assert got == [(6.0, 1)]


def test_wiring_mismatch(pool: BufferPool) -> None:
    @plugin.on("a", out="b")
    def f(x):
        return x

    with pytest.raises(PluginDataError, match="handles input 'a'"):
        f(FakeCtx(torch.zeros(2, 3), "other", {"b": pool}))
    with pytest.raises(PluginDataError, match="declares outputs"):
        f(FakeCtx(torch.zeros(2, 3), "a", {}))


def test_signature_errors() -> None:
    with pytest.raises(TypeError):
        plugin.on("a")(lambda ctx: None)
    with pytest.raises(TypeError):
        plugin.source("a")(lambda ctx: None)
    with pytest.raises(ValueError):
        plugin.on("a", framework="jax")(lambda x: None)


def test_numpy_views_share_memory(pool: BufferPool) -> None:
    np = pytest.importorskip("numpy")

    @plugin.on("a", out="b", framework="numpy")
    def f(x, out):
        assert isinstance(x, np.ndarray) and isinstance(out, np.ndarray)
        np.multiply(x, 3, out=out)

    ctx = FakeCtx(torch.ones(2, 3), "a", {"b": pool})
    f(ctx)
    assert torch.equal(ctx.output("b"), torch.full((2, 3), 3.0))

    @plugin.on("a", out="b", framework="numpy")
    def g(x):
        return x + 1  # numpy result goes back through DLPack

    ctx = FakeCtx(torch.ones(2, 3), "a", {"b": pool})
    g(ctx)
    assert torch.equal(ctx.output("b"), torch.full((2, 3), 2.0))


def test_check_input_message() -> None:
    d = Descriptor(pool=1, slot=0, shape=(4,), dtype="uint8", seq=1)
    check_input("t", d, {"shape": [4], "dtype": "uint8"})
    with pytest.raises(PluginDataError, match=r"received \[4\] uint8, but the manifest declares \[5\] uint8"):
        check_input("t", d, {"shape": [5], "dtype": "uint8"})


@pytest.mark.skipif(sys.platform == "win32", reason="needs AF_UNIX sockets (Linux target)")
def test_mismatched_input_fails_with_clear_log(tmp_path: Path) -> None:
    from nodecage.host import Host, PluginState, RestartPolicy

    with Host(tmp_path) as host:
        host.spawn(
            "src", f"{HERE / 'sdk_plugins.py'}:counter", outputs={"t": {"shape": [4], "dtype": "uint8", "slots": 2}}
        )
        p = host.spawn(
            "dst",
            f"{HERE / 'sdk_plugins.py'}:consume",
            inputs=["t"],
            input_specs={"t": {"shape": [5], "dtype": "uint8"}},
            policy=RestartPolicy(max_restarts=0),
        )
        deadline = time.monotonic() + 60
        while p.state is not PluginState.FAILED and time.monotonic() < deadline:
            time.sleep(0.05)
        assert p.state is PluginState.FAILED
        assert "manifest declares [5] uint8" in "\n".join(p.crash_tail)
