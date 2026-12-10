# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2026 muskec06
import subprocess
import sys
from pathlib import Path

import pytest

from nodecage.cli import main as cli_main
from nodecage.manifest import ManifestError, check_chain, discover, load

ROOT = Path(__file__).resolve().parent.parent
CHAIN = ROOT / "examples" / "chain"

GOOD = """
[plugin]
name = "p"
version = "1.2.3"
entry = "plugin.py:run"
vram_mb = 100

[[inputs]]
topic = "a"
shape = [2, 3]
dtype = "float32"

[[outputs]]
topic = "b"
shape = [4]
dtype = "uint8"
slots = 2
policy = "drop_oldest"
backend = "shm"

[permissions]
fs_read = [".", "/data"]
network = "local"

[args]
k = 1
"""


def write(folder: Path, text: str, name: str = "p") -> Path:
    d = folder / name
    d.mkdir(parents=True, exist_ok=True)
    (d / "plugin.py").write_text("def run(ctx):\n    pass\n")
    (d / "plugin.toml").write_text(text)
    return d


def problems(tmp_path: Path, text: str) -> str:
    with pytest.raises(ManifestError) as exc:
        load(write(tmp_path, text))
    return str(exc.value)


def test_load_good(tmp_path: Path) -> None:
    m = load(write(tmp_path, GOOD))
    assert (m.name, m.version, m.vram_mb) == ("p", "1.2.3", 100)
    assert m.inputs[0].shape == (2, 3) and m.outputs[0].policy == "drop_oldest"
    assert m.permissions.network == "local" and m.permissions.fs_read == (".", "/data")
    assert m.args == {"k": 1}
    assert m.resolved_entry() == f"{(tmp_path / 'p' / 'plugin.py').resolve()}:run"
    assert m.outputs[0].pool_spec() == {
        "shape": [4],
        "dtype": "uint8",
        "slots": 2,
        "policy": "drop_oldest",
        "backend": "shm",
    }


@pytest.mark.parametrize(
    "change, expected",
    [
        (('version = "1.2.3"', 'version = "1.2"'), "plugin.version"),
        (("vram_mb = 100", "vram_mb = 100\nvram = 1"), "unknown key 'vram'"),
        (('dtype = "uint8"', 'dtype = "u8"'), "outputs[0].dtype"),
        (("shape = [4]", "shape = [0]"), "outputs[0].shape"),
        (('policy = "drop_oldest"', 'policy = "newest"'), "outputs[0].policy"),
        (('network = "local"', 'network = "lan"'), "permissions.network"),
        (('entry = "plugin.py:run"', 'entry = "missing.py:run"'), "not found"),
        (('entry = "plugin.py:run"', 'entry = "plugin.py"'), "plugin.entry"),
        (('topic = "b"', 'topic = "a"'), "listed twice"),
        (('name = "p"\n', ""), "missing key 'name'"),
        (("slots = 2", "slots = true"), "outputs[0].slots"),
        (("[args]", "[extra]"), "unknown key 'extra'"),
    ],
)
def test_rejects(tmp_path: Path, change: tuple[str, str], expected: str) -> None:
    assert change[0] in GOOD
    assert expected in problems(tmp_path, GOOD.replace(change[0], change[1], 1))


def test_reports_all_problems_at_once(tmp_path: Path) -> None:
    text = GOOD.replace('version = "1.2.3"', 'version = "x"').replace('network = "local"', 'network = "?"')
    msg = problems(tmp_path, text)
    assert "plugin.version" in msg and "permissions.network" in msg


def test_invalid_toml(tmp_path: Path) -> None:
    assert "invalid TOML" in problems(tmp_path, "[plugin\n")


def test_example_chain_is_valid() -> None:
    manifests = discover(CHAIN)
    assert [m.name for m in manifests] == ["sink", "source", "transform"]
    assert check_chain(manifests) == []


def _chain(tmp_path: Path, a_out: str, b_in: str) -> list:
    pub = f'[plugin]\nname = "a"\nversion = "0.1.0"\nentry = "plugin.py:run"\n[[outputs]]\n{a_out}'
    sub = f'[plugin]\nname = "b"\nversion = "0.1.0"\nentry = "plugin.py:run"\n[[inputs]]\n{b_in}'
    write(tmp_path, pub, "a")
    write(tmp_path, sub, "b")
    return discover(tmp_path)


def test_chain_shape_mismatch_is_error(tmp_path: Path) -> None:
    ms = _chain(tmp_path, 'topic = "t"\nshape = [4]\ndtype = "uint8"', 'topic = "t"\nshape = [5]\ndtype = "uint8"')
    with pytest.raises(ManifestError, match="expects"):
        check_chain(ms)


def test_chain_without_publisher_warns(tmp_path: Path) -> None:
    ms = _chain(tmp_path, 'topic = "t"\nshape = [4]\ndtype = "uint8"', 'topic = "u"\nshape = [4]\ndtype = "uint8"')
    warnings = check_chain(ms)
    assert any("no publisher" in w for w in warnings) and any("no subscriber" in w for w in warnings)


def test_chain_two_publishers_is_error(tmp_path: Path) -> None:
    out = 'topic = "t"\nshape = [4]\ndtype = "uint8"'
    write(tmp_path, f'[plugin]\nname = "a"\nversion = "0.1.0"\nentry = "plugin.py:run"\n[[outputs]]\n{out}', "a")
    write(tmp_path, f'[plugin]\nname = "b"\nversion = "0.1.0"\nentry = "plugin.py:run"\n[[outputs]]\n{out}', "b")
    with pytest.raises(ManifestError, match="two publishers"):
        check_chain(discover(tmp_path))


def test_cli_check(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    assert cli_main(["check", str(CHAIN)]) == 0
    assert "3 plugin(s)" in capsys.readouterr().out
    write(tmp_path, GOOD.replace('version = "1.2.3"', 'version = "bad"'))
    assert cli_main(["check", str(tmp_path)]) == 2
    assert "plugin.version" in capsys.readouterr().err


@pytest.mark.skipif(sys.platform == "win32", reason="needs AF_UNIX sockets (Linux target)")
def test_cli_run_example_chain(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    cmd = [sys.executable, "-m", "nodecage.cli", "run", str(CHAIN), "--duration", "4", "--run-dir", str(tmp_path / "r")]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120, check=False)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    last = proc.stdout.strip().splitlines()[-1]
    assert "sink[running" in last and "in=0 " not in last.split("sink[")[1].split("]")[0]
    log = (tmp_path / "r" / "logs" / "sink.log").read_text()
    assert "BAD" not in log  # the status line above already shows frames reached the sink
