# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2026 muskec06
"""Sandbox: a manifest plugin can reach only what its [permissions] allow."""

import errno
import json
import os
import socket
import stat
import subprocess
import sys
import textwrap
import threading
import time
from pathlib import Path

import pytest

from nodecage import sandbox
from nodecage.host import Host
from nodecage.manifest import load

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="sandbox is Linux-only")
needs_landlock = pytest.mark.skipif(sandbox.landlock_abi() == 0, reason="Landlock unavailable on this kernel")
FS_METHODS = [
    pytest.param("landlock", marks=needs_landlock),
    pytest.param(
        "namespace",
        marks=pytest.mark.skipif(not sandbox.namespace_available(), reason="mount namespaces unavailable"),
    ),
]

PROBE = """
import ctypes, json, os, socket, tempfile
from nodecage import connector
from nodecage.sdk import plugin

_libc = ctypes.CDLL(None, use_errno=True)

def sys_call(*args):
    if _libc.syscall(*args) == -1:
        raise OSError(ctypes.get_errno(), "syscall")

def ptrace_attach(pid):  # PTRACE_SEIZE (does not stop the tracee); syscall 101 on x86_64, 117 on aarch64
    sys_call(101 if os.uname().machine == "x86_64" else 117, 0x4206, pid, 0, 0)

def vm_read(pid):
    buf = ctypes.create_string_buffer(8)
    class IoVec(ctypes.Structure):
        _fields_ = [("base", ctypes.c_void_p), ("len", ctypes.c_size_t)]
    local = IoVec(ctypes.addressof(buf), 8)
    remote = IoVec(ctypes.addressof(buf), 8)  # any address: the call is refused before it is read
    nr = 310 if os.uname().machine == "x86_64" else 270
    sys_call(nr, pid, ctypes.byref(local), 1, ctypes.byref(remote), 1, 0)

def uring_setup():  # io_uring_setup(4, params): IORING_OP_SOCKET would bypass the socket() filter
    params = ctypes.create_string_buffer(120)
    fd = _libc.syscall(425, 4, params)
    if fd == -1:
        raise OSError(ctypes.get_errno(), "io_uring_setup")
    os.close(fd)

def x32_getpid():  # x32 ABI number (bit 30) for getpid: must not reach the kernel's x32 table
    if os.uname().machine != "x86_64":
        return
    sys_call(0x40000000 | 39)

def path_connect(path):  # like the session D-Bus at /run/user/<uid>/bus
    s = socket.socket(socket.AF_UNIX)
    try:
        s.connect(path)
    finally:
        s.close()

def seqpacket_connect(path):  # what CUDA may create; cannot reach a SOCK_STREAM daemon
    s = socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET | socket.SOCK_CLOEXEC)
    try:
        s.connect(path)
    finally:
        s.close()

def abstract_connect(name):
    s = socket.socket(socket.AF_UNIX)
    try:
        s.connect("\\0" + name)
    finally:
        s.close()

def open_host_fd(pid):  # any of the host's descriptors (its pools are memfds there)
    for n in range(3, 64):
        try:
            os.close(os.open(f"/proc/{pid}/fd/{n}", os.O_RDONLY))
            return
        except FileNotFoundError:
            continue

def tkill(tid):  # the thread-signal call kill()'s pid filter does not see
    nr = {"x86_64": 200, "aarch64": 130}[os.uname().machine]
    sys_call(nr, tid, 0)

def setown(pid):  # SIGIO delivery to another process: F_SETOWN, then any I/O on the socket
    import fcntl
    x, y = socket.socketpair()
    try:
        fcntl.fcntl(x, fcntl.F_SETOWN, pid)
    finally:
        x.close(); y.close()

def ioctl_setown(pid):  # the same through FIOSETOWN
    import fcntl, struct
    x, y = socket.socketpair()
    try:
        fcntl.ioctl(x, 0x8901, struct.pack("i", pid))
    finally:
        x.close(); y.close()

def nr(x86, arm):
    return x86 if os.uname().machine == "x86_64" else arm

def prlimit(pid):  # read-only query: refused before the kernel looks at the limits
    import resource
    resource.prlimit(pid, resource.RLIMIT_CPU)

def shm_attach(shmid):
    _libc.shmat.restype = ctypes.c_void_p
    p = _libc.shmat(shmid, None, 0o10000)  # SHM_RDONLY
    if p in (None, ctypes.c_void_p(-1).value):
        raise OSError(ctypes.get_errno(), "shmat")

def make_block_node():
    import stat
    path = tempfile.mktemp()
    os.mknod(path, 0o600 | stat.S_IFBLK, os.makedev(7, 7))
    os.unlink(path)

def subprocess_echo():  # /dev/null, /dev/stdout and inherited descriptors in a child
    import subprocess
    out = subprocess.run(["sh", "-c", "echo hi > /dev/null; echo hi > /dev/fd/1"], capture_output=True)
    if out.stdout.strip() != b"hi":
        raise OSError(5, str(out))

def set_own_limits():
    import resource
    resource.setrlimit(resource.RLIMIT_CORE, resource.getrlimit(resource.RLIMIT_CORE))
    os.sched_setaffinity(0, os.sched_getaffinity(0))
    os.setpriority(os.PRIO_PROCESS, 0, os.getpriority(os.PRIO_PROCESS, 0))

def caps():
    return [line.split()[1] for line in open("/proc/self/status") if line.startswith("CapEff")][0]

def family(fam):
    socket.socket(fam, socket.SOCK_STREAM if fam != 16 else socket.SOCK_RAW).close()

def attempt(fn):
    try:
        fn()
        return "ok"
    except OSError as exc:
        return f"denied:{exc.errno}"

def write(path):
    with open(path, "w") as fh:
        fh.write("x")

@plugin.source("probe")
def probe(out, ctx):
    if ctx.seq == 1:
        a = ctx.args
        res = {
            "read_own": attempt(lambda: open(os.path.join(os.path.dirname(__file__), "plugin.toml")).read()),
            "read_secret": attempt(lambda: open(a["secret"]).read()),
            "read_allowed": attempt(lambda: open(a["allowed"]).read()),
            "write_home": attempt(lambda: write(a["home_file"])),
            "write_allowed": attempt(lambda: write(a["out_file"])),
            "write_tmp": attempt(lambda: tempfile.NamedTemporaryFile().close()),
            "inet": attempt(lambda: socket.socket(socket.AF_INET, socket.SOCK_STREAM).close()),
            "inet6": attempt(lambda: socket.socket(socket.AF_INET6, socket.SOCK_DGRAM).close()),
            "unix": attempt(lambda: socket.socket(socket.AF_UNIX).close()),
            "socketpair": attempt(lambda: [x.close() for x in socket.socketpair()]),
            "path_socket": attempt(lambda: path_connect(a["dbus"])),
            "seqpacket_socket": attempt(lambda: seqpacket_connect(a["dbus"])),
            "dgram_socket": attempt(lambda: socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM).close()),
            "unwired_topic": attempt(lambda: connector.connect(a["unwired"]).close()),
            "write_run_dir": attempt(lambda: write(a["run_file"])),
            "write_other_plugin": attempt(lambda: write(a["other_status"])),
            "remove_other_socket": attempt(lambda: os.unlink(a["unwired"])),
            "host_environ": attempt(lambda: open(f"/proc/{os.getppid()}/environ", "rb").read()),
            "host_cmdline": attempt(lambda: open(f"/proc/{os.getppid()}/cmdline", "rb").read()),
            "host_fds": attempt(lambda: os.listdir(f"/proc/{os.getppid()}/fd")),
            "host_fd_open": attempt(lambda: open_host_fd(os.getppid())),
            "own_status": attempt(lambda: open("/proc/self/status").read()),
            "cpuinfo": attempt(lambda: open("/proc/cpuinfo").read()),
            "signal_host": attempt(lambda: os.kill(os.getppid(), 0)),
            "signal_everyone": attempt(lambda: os.kill(-1, 0)),
            "signal_self": attempt(lambda: os.kill(os.getpid(), 0)),
            "tkill_host": attempt(lambda: tkill(os.getppid())),
            "setown_host": attempt(lambda: setown(os.getppid())),
            "ioctl_setown_host": attempt(lambda: ioctl_setown(os.getppid())),
            "prlimit_host": attempt(lambda: prlimit(os.getppid())),
            "prlimit_host_thread": attempt(lambda: prlimit(a["host_tid"])),
            "renice_host": attempt(lambda: os.setpriority(os.PRIO_PROCESS, os.getppid(), 0)),
            "renice_user": attempt(lambda: os.setpriority(os.PRIO_USER, 0, 19)),
            "affinity_host": attempt(lambda: os.sched_setaffinity(os.getppid(), {0})),
            "own_limits": attempt(set_own_limits),
            "sysv_shm": attempt(lambda: shm_attach(a["shmid"])),
            "keyring": attempt(lambda: sys_call(nr(250, 219), 0, -4, 0)),  # KEYCTL_GET_KEYRING_ID, user
            "mknod_block": attempt(make_block_node),
            "raw_device": attempt(lambda: open(a["raw_device"], "rb").close()),
            "terminals": attempt(lambda: os.listdir("/dev/pts")),
            "dev_null": attempt(lambda: write("/dev/null")),
            "urandom": attempt(lambda: open("/dev/urandom", "rb").read(4)),
            "subprocess": attempt(subprocess_echo),
            "caps": caps(),
            "vsock": attempt(lambda: family(40)),
            "packet": attempt(lambda: family(17)),
            "netlink": attempt(lambda: family(16)),
            "ptrace_host": attempt(lambda: ptrace_attach(os.getppid())),
            "vm_read_host": attempt(lambda: vm_read(os.getppid())),
            "io_uring": attempt(uring_setup),
            "x32": attempt(x32_getpid),
            "abstract_unix": attempt(lambda: abstract_connect(a["abstract"])),
            "read_host_cwd": attempt(lambda: open(a["cwd_secret"]).read()),
            "env_secret": os.environ.get("NODECAGE_TEST_API_KEY", "absent"),
            "env_extra": os.environ.get("NC_TEST_EXTRA", "absent"),
            "env_omp": os.environ.get("OMP_NUM_THREADS", "absent"),
        }
        if a.get("cuda"):
            import torch
            res["cuda"] = "ok" if float((torch.ones(4, device="cuda") * 2).sum()) == 8.0 else "wrong"
            res["out_device"] = str(out.device)
        with open(a["report"] + ".tmp", "w") as fh:
            json.dump(res, fh)
        os.replace(a["report"] + ".tmp", a["report"])
    out.fill_(1)
"""


def _make(tmp_path: Path, network: str = "none", backend: str = "shm") -> tuple[Path, dict[str, str]]:
    folder = tmp_path / "probe"
    folder.mkdir(parents=True)
    secret = tmp_path / "secret.txt"
    secret.write_text("secret")
    allowed_dir = tmp_path / "data"
    allowed_dir.mkdir()
    (allowed_dir / "in.txt").write_text("data")
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    paths = {
        "secret": str(secret),
        "allowed": str(allowed_dir / "in.txt"),
        "home_file": str(tmp_path / "home_file.txt"),  # outside every writable path, like $HOME
        "out_file": str(out_dir / "o.txt"),
        "cwd_secret": str(tmp_path / "home" / "id_rsa"),
        "abstract": f"nodecage-test-{os.getpid()}-{tmp_path.name}",
        "dbus": str(tmp_path / "bus"),
        "unwired": str(tmp_path / "run" / "other.sock"),
        "run_file": str(tmp_path / "run" / "planted.json"),
        "other_status": str(tmp_path / "run" / "p" / "other" / "status.json"),
    }
    (tmp_path / "home").mkdir()
    (tmp_path / "home" / "id_rsa").write_text("key")
    (folder / "plugin.py").write_text(PROBE)
    (folder / "plugin.toml").write_text(
        textwrap.dedent(f"""
        [plugin]
        name = "probe"
        version = "0.1.0"
        entry = "plugin.py:probe"

        [[outputs]]
        topic = "probe"
        shape = [4]
        dtype = "float32"
        slots = 2
        backend = "{backend}"

        [permissions]
        fs_read = [".", "../data"]
        fs_write = ["../out"]
        network = "{network}"
        env = ["NC_TEST_EXTRA"]
        """)
    )
    return folder, paths


def _raw_device() -> str:
    """A device node a plugin has no business with (opened read-only by the probe, never read)."""
    return next((p for p in ("/dev/loop7", "/dev/ptmx", "/dev/kmsg") if os.path.exists(p)), "/dev/absent")


def _run(
    tmp_path: Path,
    mode: str = "require",
    network: str = "none",
    backend: str = "shm",
    fs_method: str = "auto",
) -> tuple[dict[str, str], dict]:
    pytest.importorskip("torch")
    folder, paths = _make(tmp_path, network, backend)
    if backend == "cuda":
        paths["cuda"] = "1"
    run_dir = tmp_path / "run"
    report = run_dir / "p" / "probe" / "report.json"  # the plugin's own writable dir
    run_dir.mkdir()
    (run_dir / "other.sock").write_text("")  # stands for another plugin's socket
    m = load(folder / "plugin.toml").with_overrides(args={**paths, "report": str(report)})
    import ctypes

    libc = ctypes.CDLL(None, use_errno=True)
    shmid = libc.shmget(0, 4096, 0o1600)  # IPC_PRIVATE | IPC_CREAT: a segment of the host
    extra = {"shmid": shmid, "host_tid": threading.get_native_id(), "raw_device": _raw_device()}
    m = m.with_overrides(args={**paths, "report": str(report), **extra})
    env = {"NODECAGE_TEST_API_KEY": "sk-secret", "NC_TEST_EXTRA": "extra", "OMP_NUM_THREADS": "2"}
    old = {k: os.environ.get(k) for k in env}
    os.environ.update(env)
    cwd = os.getcwd()
    dbus = socket.socket(socket.AF_UNIX)
    dbus.bind(paths["dbus"])
    dbus.listen(4)
    listener = socket.socket(socket.AF_UNIX)
    listener.bind("\0" + paths["abstract"])  # like D-Bus or X11 on an abstract address
    listener.listen(4)
    os.chdir(tmp_path / "home")  # a host started from $HOME must not expose it via sys.path[0]
    try:
        return _run_host(run_dir, report, m, mode, fs_method)
    finally:
        libc.shmctl(shmid, 0, None)  # IPC_RMID
        os.chdir(cwd)
        listener.close()
        dbus.close()
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _run_host(run_dir: Path, report: Path, m, mode: str, fs_method: str) -> tuple[dict[str, str], dict]:  # type: ignore[no-untyped-def]
    with Host(run_dir, sandbox=mode, sandbox_fs=fs_method) as host:
        host.spawn_manifest(m)
        deadline = time.monotonic() + 60
        while not report.exists():
            assert time.monotonic() < deadline, "\n".join(host.tail("probe", 60))
            time.sleep(0.05)
        status = None
        while not (status and status.get("frames_out")):
            assert time.monotonic() < deadline, "\n".join(host.tail("probe", 60))
            status = host.status("probe")
            time.sleep(0.05)
        return json.loads(report.read_text()), status


@pytest.mark.parametrize("fs_method", FS_METHODS)
def test_denies_what_is_not_permitted(tmp_path: Path, fs_method: str) -> None:
    res, status = _run(tmp_path, fs_method=fs_method)
    eacces = f"denied:{13}"
    # Landlock answers EACCES; the namespace view hides the path (ENOENT) or is read-only (EROFS)
    file_denied = {eacces} if fs_method == "landlock" else {"denied:2", "denied:30"}
    assert res["read_secret"] in file_denied
    assert res["write_home"] in file_denied
    assert res["inet"] == eacces
    assert res["inet6"] == eacces
    assert not (tmp_path / "home_file.txt").exists()
    # permitted access keeps working
    assert res["read_own"] == "ok"
    assert res["read_allowed"] == "ok"
    assert res["write_allowed"] == "ok"
    assert res["write_tmp"] == "ok"
    # no Unix sockets of its own (D-Bus, docker.sock ...); its bus sockets come from the host,
    # and only for its own wiring
    assert res["unix"] == eacces
    assert res["path_socket"] == eacces
    assert res["dgram_socket"] == eacces
    # created (CUDA needs it) but reaches no stream daemon; on the namespace path the file is not there
    assert res["seqpacket_socket"] in (f"denied:{errno.EPROTOTYPE}", f"denied:{errno.ENOENT}")
    assert res["socketpair"] == "ok"
    assert res["unwired_topic"] == eacces
    assert status["sandbox"]["unix"] == "seccomp"
    # run_dir belongs to the host; a plugin writes only its own p/<name>/
    assert res["write_run_dir"] in file_denied
    assert res["write_other_plugin"] in file_denied | {"denied:2"}
    assert res["remove_other_socket"] in file_denied
    assert (tmp_path / "run" / "other.sock").exists()
    assert status["sandbox"]["fs"].startswith("landlock-abi" if fs_method == "landlock" else "namespace")
    assert status["sandbox"]["net"].startswith("seccomp")
    # the host process: no signals, no reading its /proc files (environ holds API keys)
    assert res["host_environ"] == eacces
    if fs_method == "landlock":  # the namespace path closes environ/maps/mem, not world-readable cmdline
        assert res["host_cmdline"] == eacces
    # the host's descriptors (memfd pools among them) cannot be opened through /proc; listing
    # their numbers is possible (Landlock grants directory listing under /proc)
    assert res["host_fd_open"].startswith("denied"), res["host_fd_open"]
    assert res["signal_host"] == "denied:1"
    assert res["signal_everyone"] == "denied:1"
    assert res["signal_self"] == "ok"
    assert res["own_status"] == "ok"
    assert res["cpuinfo"] == "ok"
    assert status["sandbox"]["signals"].startswith("seccomp")
    # the second review: tkill and SIGIO ownership reached the host past the kill() filter
    assert res["tkill_host"] == "denied:1"
    assert res["setown_host"] == "denied:1"
    assert res["ioctl_setown_host"] == "denied:1"
    # limits, priority and CPU set of the host: same-uid calls that signal rules do not see
    # (RLIMIT_CPU kills the host); by thread id too. The plugin's own stay adjustable.
    assert res["prlimit_host"] == "denied:1"
    assert res["prlimit_host_thread"] == "denied:1"
    assert res["renice_host"] == "denied:1"
    assert res["renice_user"] == "denied:1"
    assert res["affinity_host"] == "denied:1"
    assert res["own_limits"] == "ok"
    # objects guarded by uid only: System V shared memory, kernel keyrings
    assert res["sysv_shm"] == "denied:1"
    assert res["keyring"] == "denied:1"
    # devices: no nodes of its own, no disks or terminals; what programs need stays
    assert res["mknod_block"].startswith("denied")
    assert res["raw_device"].startswith("denied")
    assert res["terminals"].startswith("denied") or fs_method == "landlock"  # names may be listed there
    assert res["dev_null"] == "ok" and res["urandom"] == "ok"
    assert res["subprocess"] == "ok"
    # a plugin started by root holds no capability (but DAC_OVERRIDE = bit 1 under Landlock)
    assert int(res["caps"], 16) & ~(2 if fs_method == "landlock" else 0) == 0
    # socket families are an allow-list (vsock, packet ...); netlink stays for libc/CUDA queries
    assert res["vsock"] == eacces
    assert res["packet"] == eacces
    assert res["netlink"] in ("ok", "denied:93", "denied:1")  # allowed by seccomp; kernel may refuse raw
    # no debugger-style access to the host's memory
    assert res["ptrace_host"] == "denied:1"
    assert res["vm_read_host"] == "denied:1"
    assert status["sandbox"]["trace"] == "seccomp"
    # bypasses found in the 0.1 review: io_uring sockets, x32 syscall numbers, the host's cwd
    assert res["io_uring"] == "denied:1"
    assert res["x32"] in ("ok", "denied:13")  # "ok" only off x86_64 (no x32 there)
    if os.uname().machine == "x86_64":
        assert res["x32"] == "denied:13"
    assert res["read_host_cwd"] in file_denied
    assert res["abstract_unix"] == eacces  # seccomp first; Landlock's scope (ABI 6) is a second layer
    if fs_method == "landlock" and sandbox.landlock_abi() >= 4:
        assert status["sandbox"]["net"] == "seccomp+landlock"
    # environment: allowlist + permissions.env; secret-looking names never pass
    assert res["env_secret"] == "absent"
    assert res["env_extra"] == "extra"
    assert res["env_omp"] == "2"


@pytest.mark.parametrize("fs_method", FS_METHODS)
def test_network_open_and_sandbox_off(tmp_path: Path, fs_method: str) -> None:
    res, status = _run(tmp_path / "a", network="open", fs_method=fs_method)
    assert res["inet"] == "ok"
    assert res["read_secret"].startswith("denied")
    assert status["sandbox"]["net"] == "open"
    assert res["ptrace_host"] == "denied:1"  # the seccomp filter stays on with the network open
    assert status["sandbox"]["trace"] == "seccomp"
    res, status = _run(tmp_path / "b", mode="off")
    assert res["read_secret"] == "ok" and res["inet"] == "ok"
    assert status["sandbox"] is None


@pytest.mark.parametrize("fs_method", FS_METHODS)
@pytest.mark.gpu
def test_cuda_plugin_works_sandboxed(tmp_path: Path, fs_method: str) -> None:
    """GPU device files and CUDA IPC pools stay usable while files and network are denied."""
    res, status = _run(tmp_path, backend="cuda", fs_method=fs_method)
    assert res["cuda"] == "ok"
    assert res["out_device"].startswith("cuda")
    assert res["read_secret"].startswith("denied") and res["inet"].startswith("denied")
    assert status["frames_out"] > 0


def test_unsupported_kernel_auto_warns_require_refuses(tmp_path: Path) -> None:
    """Simulate a kernel without Landlock: auto runs with a warning, require refuses."""
    code = textwrap.dedent("""
        import sys
        from nodecage import sandbox
        sandbox.landlock_abi = lambda: 0
        if sys.argv[2] == "nons":
            def blocked(*_):
                raise OSError(1, "blocked")
            sandbox._namespace_view = blocked
        mode = sys.argv[1]
        try:
            a = sandbox.apply(sandbox.Policy(network="open", mode=mode))
            print("APPLIED", a.fs)
        except sandbox.SandboxError as exc:
            print("REFUSED", exc)
    """)
    env = {**os.environ, "PYTHONPATH": str(Path(sandbox.__file__).parents[1])}
    run = [sys.executable, "-c", code]
    auto = subprocess.run([*run, "auto", "ns"], capture_output=True, text=True, env=env, check=True)
    if sandbox.namespace_available():
        assert "APPLIED namespace" in auto.stdout  # the fallback takes over
    else:
        assert "APPLIED unavailable" in auto.stdout
        assert "running WITHOUT it" in auto.stderr
    req = subprocess.run([*run, "require", "nons"], capture_output=True, text=True, env=env, check=True)
    assert "REFUSED" in req.stdout


def test_bad_mode() -> None:
    with pytest.raises(sandbox.SandboxError):
        sandbox.apply(sandbox.Policy(mode="maybe"))


def test_refused_sandbox_is_not_restarted(tmp_path: Path) -> None:
    """A plugin that cannot get the sandbox it requires fails once; it is not restarted in a loop."""
    from nodecage.host import PluginState

    with Host(tmp_path / "run", sandbox="require") as host:
        p = host.spawn("x", "nodecage.plugin:main", permissions={"network": "bogus"})
        deadline = time.monotonic() + 30
        while p.state is not PluginState.FAILED:
            assert time.monotonic() < deadline, host.tail("x")
            time.sleep(0.05)
        time.sleep(0.5)
        assert p.restarts == 0
        assert "sandbox" in (p.last_reason or "")


@pytest.mark.parametrize("fs_method", FS_METHODS)
def test_own_proc_writable_rest_of_proc_not(fs_method: str) -> None:
    """Drivers write their own /proc/<pid> files (CUDA fails without it); /proc/sys and other pids stay closed."""
    code = textwrap.dedent("""
        import sys
        from nodecage import sandbox
        sandbox.apply(sandbox.Policy(network="open", mode="require", fs_method=sys.argv[1]))
        def w(p):
            try:
                with open(p, "w") as f:
                    f.write("nc")
                return "ok"
            except OSError as e:
                return "denied"
        print(w("/proc/self/comm"), w("/proc/thread-self/comm"), w("/proc/sys/kernel/hostname"), w("/proc/1/comm"))
    """)
    env = {**os.environ, "PYTHONPATH": str(Path(sandbox.__file__).parents[1])}
    out = subprocess.run([sys.executable, "-c", code, fs_method], capture_output=True, text=True, env=env, check=True)
    assert out.stdout.split() == ["ok", "ok", "denied", "denied"], out.stdout + out.stderr


def _victim_host(tmp_path: Path) -> Host:
    return Host(tmp_path / "run", sandbox="off")


def test_host_does_not_follow_planted_log_symlink(tmp_path: Path) -> None:
    """A plugin can write run_dir: a symlink at its log must not make the host write elsewhere."""
    pytest.importorskip("torch")
    victim = tmp_path / "victim"  # e.g. ~/.bashrc
    victim.write_text("original\n")
    plugins = Path(__file__).parent / "chain_plugins.py"
    with _victim_host(tmp_path) as host:
        os.symlink(victim, host.log_dir / "x.log")
        host.spawn("x", f"{plugins}:always_crash", outputs={"o": {"shape": [2], "dtype": "int64", "slots": 4}})
        time.sleep(1.0)
        assert victim.read_text() == "original\n"
        assert not (host.log_dir / "x.log").is_symlink()
        missing = tmp_path / "created-by-host"
        (host.log_dir / "y.log").symlink_to(missing)
        host.spawn("y", f"{plugins}:always_crash", outputs={"p": {"shape": [2], "dtype": "int64", "slots": 4}})
        time.sleep(0.5)
        assert not missing.exists()


def test_host_status_ignores_fifo_and_garbage(tmp_path: Path) -> None:
    with _victim_host(tmp_path) as host:
        for n in "xyz":
            host.plugin_dir(n).mkdir(parents=True)
        os.mkfifo(host.plugin_dir("x") / "status.json")
        t = time.monotonic()
        assert host.status("x") is None  # a FIFO would block a plain read forever
        assert time.monotonic() - t < 1.0
        (host.plugin_dir("y") / "status.json").write_text("[1, 2]")
        assert host.status("y") is None
        (host.plugin_dir("z") / "status.json").write_text('{"time": "soon"}')
        assert host.status("z") is None
        assert stat.S_ISFIFO(os.lstat(host.plugin_dir("x") / "status.json").st_mode)


def test_plugin_dir_is_wiped_at_start(tmp_path: Path) -> None:
    """p/<name>/tmp becomes the plugin's cwd (sys.path[0]): whatever the last process left there
    (a symlink to $HOME, a FIFO) is gone at the next start, and nothing outside is touched."""
    pytest.importorskip("torch")
    home = tmp_path / "home"
    home.mkdir()
    (home / "keep").write_text("x")
    plugins = Path(__file__).parent / "chain_plugins.py"
    with _victim_host(tmp_path) as host:
        own = host.plugin_dir("x")
        own.mkdir(parents=True)
        (own / "tmp").symlink_to(home)
        os.mkfifo(own / "status.json")
        host.spawn("x", f"{plugins}:always_crash", outputs={"o": {"shape": [2], "dtype": "int64", "slots": 4}})
        assert not (own / "tmp").is_symlink() and (own / "tmp").is_dir()
        assert (home / "keep").exists()


@pytest.mark.parametrize("fs_method", FS_METHODS)
def test_plugin_cannot_kill_host_with_cpu_limit(tmp_path: Path, fs_method: str) -> None:
    """RLIMIT_CPU = 1 s on another process makes the kernel SIGKILL it: a throw-away victim here."""
    victim = subprocess.Popen([sys.executable, "-c", "while True: pass"])
    try:
        code = textwrap.dedent("""
            import resource, sys
            from nodecage import sandbox
            sandbox.apply(sandbox.Policy(mode="require", fs_method=sys.argv[1], protect_pids=[1]))
            try:
                resource.prlimit(int(sys.argv[2]), resource.RLIMIT_CPU, (1, 1))
            except PermissionError:
                sys.exit(42)
        """)
        out = subprocess.run(
            [sys.executable, "-c", code, fs_method, str(victim.pid)], capture_output=True, cwd=tmp_path
        )
        assert out.returncode == 42, out.stderr.decode()
        time.sleep(2)
        assert victim.poll() is None
    finally:
        victim.kill()
        victim.wait()
