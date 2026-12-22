# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2026 muskec06
"""Process sandbox for plugins (Linux): Landlock for files, seccomp for the network.

Applied by the plugin process to itself, after start-up and before the plugin's
code is imported; it cannot be lifted afterwards (also not by children).

Files: Landlock (kernel >= 5.13, unprivileged) where the kernel has it, else a
mount namespace: a new root that holds only the permitted paths, read-only
or writable bind mounts, the old root detached, all capabilities dropped (so the
view cannot be undone). Either way everything is denied except
* read: the Python installation and import path, system libraries (/usr, /lib*,
  /etc, /opt), /proc, /sys, the plugin's own folder and the extra paths in
  ``permissions.fs_read``;
* GPU and basic device files (``device_paths``; ioctls allowed, so CUDA works);
* read + write: the run directory (sockets, status), /dev/shm (shared buffer
  pools), the plugin's private temp dir and ``permissions.fs_write``.

Network (seccomp filter): ``network = "none"`` makes socket() fail with EACCES
for AF_INET, AF_INET6 and AF_PACKET; Unix sockets (the bus) keep working.
``"local"`` cannot be limited to loopback without a network namespace yet, so it
is enforced like ``"none"`` (stricter) with a warning. ``"open"`` adds nothing.

Host processes (``protect_pids``): a seccomp rule makes kill/tgkill/sigqueue/pidfd_open aimed at
them, their process groups or everyone (-1) fail with EPERM; Landlock ABI >= 6 also scopes all
signals to the sandbox. Under Landlock, other processes' /proc/<pid> files are not readable (only
listable), so the host's environ/cmdline/maps stay private; the namespace path gets the same from
dropping all capabilities.

Always (whatever the network setting): ptrace, process_vm_readv/writev and pidfd_getfd fail with
EPERM, so a plugin cannot read or change another process's memory or descriptors, also where
neither Landlock nor a user namespace is in force (same uid, see SECURITY.md). So do prlimit on
another process (RLIMIT_CPU kills it), setpriority on another process, System V IPC, POSIX message
queues and the kernel keyrings: the kernel guards these by uid only, not by path or signal rules.

Devices: only GPU device files and the harmless ones (null, zero, random ...), not all of /dev.
Capabilities are dropped on both file paths, so a plugin started by root is not a root process.

Denials read EACCES under Landlock; under the namespace a hidden path is ENOENT
and a read-only one EROFS. If neither works (e.g. a container that blocks both),
mode ``"auto"`` prints a warning and runs without
that part; mode ``"require"`` refuses to start. What was applied is returned and
shown in the plugin's status file.
"""

from __future__ import annotations

import ctypes
import errno
import os
import platform
import struct
import sys
from dataclasses import dataclass, field

# --- Landlock (uapi/linux/landlock.h); syscall numbers are the same on every architecture
SYS_CREATE_RULESET, SYS_ADD_RULE, SYS_RESTRICT_SELF = 444, 445, 446
CREATE_RULESET_VERSION = 1
RULE_PATH_BENEATH = 1
FS_EXECUTE = 1 << 0
FS_WRITE_FILE = 1 << 1
FS_READ_FILE = 1 << 2
FS_READ_DIR = 1 << 3
FS_REMOVE_DIR = 1 << 4
FS_REMOVE_FILE = 1 << 5
FS_MAKE_CHAR = 1 << 6
FS_MAKE_DIR = 1 << 7
FS_MAKE_REG = 1 << 8
FS_MAKE_SOCK = 1 << 9
FS_MAKE_FIFO = 1 << 10
FS_MAKE_BLOCK = 1 << 11
FS_MAKE_SYM = 1 << 12
FS_REFER = 1 << 13  # ABI 2
FS_TRUNCATE = 1 << 14  # ABI 3
FS_IOCTL_DEV = 1 << 15  # ABI 5
_FILE_RIGHTS = FS_EXECUTE | FS_WRITE_FILE | FS_READ_FILE | FS_TRUNCATE | FS_IOCTL_DEV

# --- seccomp
PR_SET_NO_NEW_PRIVS = 38
PR_SET_SECCOMP = 22
SECCOMP_MODE_FILTER = 2
SECCOMP_RET_ALLOW = 0x7FFF0000
SECCOMP_RET_ERRNO = 0x00050000
_ARCH = {  # machine -> (AUDIT_ARCH_*, __NR_socket)
    "x86_64": (0xC000003E, 41),
    "aarch64": (0xC00000B7, 198),
}
# syscalls whose first argument names the process (group) that receives a signal:
# kill, tgkill, rt_sigqueueinfo, rt_tgsigqueueinfo, pidfd_open
_SIGNAL_NRS = {
    "x86_64": (62, 234, 129, 297, 434),
    "aarch64": (129, 131, 138, 240, 434),
}
# tkill names a thread id, which the host's /proc/<pid>/task lists: denied outright (glibc and
# Python use tgkill). fcntl F_SETOWN/F_SETOWN_EX and ioctl FIOSETOWN/SIOCSPGRP would make the
# kernel signal any process (SIGIO, or any signal with F_SETSIG) on I/O: denied too.
_TKILL_NR = {"x86_64": 200, "aarch64": 130}
_FCNTL_NR = {"x86_64": 72, "aarch64": 25}
_IOCTL_NR = {"x86_64": 16, "aarch64": 29}
F_SETOWN, F_SETOWN_EX = 8, 15
FIOSETOWN, SIOCSPGRP = 0x8901, 0x8902
AF_NETLINK = 16
NR_PIDFD_SEND_SIGNAL = 424  # same on both
# reading or changing another process's memory or file descriptors: ptrace, process_vm_readv,
# process_vm_writev, pidfd_getfd. Landlock and a user namespace already stop these towards the host;
# a mount namespace without one (privileged container, same uid, no capabilities) does not.
_TRACE_NRS = {
    "x86_64": (101, 310, 311, 438),
    "aarch64": (117, 270, 271, 438),
}
# System V IPC (shmget shmat shmctl, semget semop semctl semtimedop, msgget msgsnd msgrcv msgctl),
# mq_open, and the keyrings (add_key, request_key, keyctl): objects of every process with this uid,
# outside the file system, so neither Landlock nor the mount namespace covers them.
_IPC_NRS = {
    "x86_64": (29, 30, 31, 64, 65, 66, 220, 68, 69, 70, 71, 240, 248, 249, 250),
    "aarch64": (194, 196, 195, 190, 193, 191, 192, 186, 189, 188, 187, 180, 217, 218, 219),
}
# prlimit64(pid, ...): RLIMIT_CPU or RLIMIT_NOFILE on the host kills or breaks it, by any of its
# thread ids too, so only pid 0 (the caller; what setrlimit uses) is allowed. setpriority likewise.
_PRLIMIT_NR = {"x86_64": 302, "aarch64": 261}
_SETPRIORITY_NR = {"x86_64": 141, "aarch64": 140}
PRIO_USER = 2
# sched_setaffinity, sched_setscheduler, sched_setparam, sched_setattr: pthread functions pass the
# caller's own thread ids, so these are refused for the protected pids only.
_SCHED_NRS = {
    "x86_64": (203, 144, 142, 314),
    "aarch64": (122, 119, 118, 274),
}
# io_uring_setup/enter/register: IORING_OP_SOCKET/CONNECT/... run outside the socket() filter,
# so io_uring would bypass the network rule. Python, PyTorch and CUDA do not use it.
_URING_NRS = (425, 426, 427)  # same on x86_64 and aarch64
X32_SYSCALL_BIT = 0x40000000  # x32 ABI: AUDIT_ARCH_X86_64 with this bit set in the number
LANDLOCK_SCOPE_ABSTRACT_UNIX_SOCKET = 1 << 0  # ABI 6
LANDLOCK_SCOPE_SIGNAL = 1 << 1  # ABI 6
NET_BIND_TCP, NET_CONNECT_TCP = 1 << 0, 1 << 1  # ABI 4
AF_UNIX, AF_INET, AF_INET6, AF_PACKET = 1, 2, 10, 17
SOCK_SEQPACKET = 5

MODES = ("auto", "require", "off")
FS_METHODS = ("auto", "landlock", "namespace")
NETWORK = ("none", "local", "open")


class SandboxError(RuntimeError):
    pass


@dataclass
class Policy:
    read: list[str] = field(default_factory=list)
    write: list[str] = field(default_factory=list)
    network: str = "none"
    mode: str = "auto"
    fs_method: str = "auto"  # "auto" (Landlock, else namespace) | "landlock" | "namespace"
    protect_pids: list[int] = field(default_factory=list)  # e.g. the host: no signals to these
    # creating Unix sockets would reach any socket on the machine (session D-Bus, docker.sock, X11):
    # denied; the plugin's own sockets come from the host (nodecage.connector). True only for
    # plugins that must talk to a local daemon themselves (e.g. NVIDIA MPS), at that cost.
    unix_sockets: bool = False
    # directories whose entries may be listed but not read (Landlock READ_DIR); paths beneath them
    # are readable only if in ``read``. On the namespace path only the bound entries exist anyway.
    list_dirs: list[str] = field(default_factory=list)


@dataclass
class Applied:
    fs: str = "off"  # "landlock-abiN" | "unavailable: ..." | "off"
    net: str = "off"  # "seccomp" | "open" | "unavailable: ..." | "off"
    signals: str = "off"  # "seccomp" | "seccomp+landlock-scope" | "unavailable: ..." | "off"
    unix: str = "off"  # "seccomp" (no new Unix sockets) | "open" | "unavailable: ..." | "off"
    trace: str = "off"  # "seccomp" | "unavailable: ..." | "off"
    warnings: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, object]:
        return {
            "fs": self.fs,
            "net": self.net,
            "signals": self.signals,
            "trace": self.trace,
            "unix": self.unix,
            "warnings": self.warnings,
        }


_libc_handle: ctypes.CDLL | None = None


def _libc() -> ctypes.CDLL:
    global _libc_handle
    if _libc_handle is None:  # lazy: CDLL(None) does not exist on Windows
        _libc_handle = ctypes.CDLL(None, use_errno=True)
        _libc_handle.syscall.restype = ctypes.c_long
        _libc_handle.prctl.restype = ctypes.c_int
        _libc_handle.mount.argtypes = [
            ctypes.c_char_p,
            ctypes.c_char_p,
            ctypes.c_char_p,
            ctypes.c_ulong,
            ctypes.c_char_p,
        ]
    return _libc_handle


def _syscall(*args: object) -> int:
    r = _libc().syscall(*args)
    if r < 0:
        e = ctypes.get_errno()
        raise OSError(e, os.strerror(e))
    return r


def landlock_abi() -> int:
    """Landlock ABI version of the running kernel, 0 if unavailable."""
    if sys.platform != "linux":
        return 0
    try:
        return _syscall(SYS_CREATE_RULESET, None, ctypes.c_size_t(0), ctypes.c_uint32(CREATE_RULESET_VERSION))
    except OSError:
        return 0


def _fs_rights(abi: int) -> int:
    rights = (1 << 13) - 1  # ABI 1
    if abi >= 2:
        rights |= FS_REFER
    if abi >= 3:
        rights |= FS_TRUNCATE
    if abi >= 5:
        rights |= FS_IOCTL_DEV
    return rights


def default_read_paths() -> list[str]:
    paths = ["/usr", "/lib", "/lib32", "/lib64", "/libx32", "/etc", "/opt", "/proc", "/sys", "/bin", "/sbin"]
    paths += [sys.prefix, sys.base_prefix, sys.exec_prefix, os.path.dirname(os.path.realpath(sys.executable))]
    paths += [p for p in sys.path if p]
    return paths


# Device files a plugin gets. Not all of /dev: a plugin started by root could open raw disks, and
# any plugin the user's terminals, cameras, microphones or input devices.
_DEVICES = ("null", "zero", "full", "random", "urandom", "tty", "dri", "kfd", "dxg", "nvmap")
_DEVICE_PREFIXES = ("nvidia", "nvhost", "nvgpu")  # nvidia0, nvidiactl, nvidia-uvm, nvidia-caps/ ...
_DEV_LINKS = ("/dev/fd", "/dev/stdin", "/dev/stdout", "/dev/stderr")  # -> /proc/self/fd...


def device_paths() -> list[str]:
    try:
        names = sorted(os.listdir("/dev"))
    except OSError:
        return []
    return [f"/dev/{n}" for n in names if n in _DEVICES or n.startswith(_DEVICE_PREFIXES)]


def _no_new_privs() -> None:
    if _libc().prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0:
        e = ctypes.get_errno()
        raise OSError(e, os.strerror(e))


def _proc_paths() -> list[str]:
    """What a Landlock-restricted process may read in /proc: everything except other processes'
    directories (their environ, cmdline, maps, ... would leak the host's secrets)."""
    keep = []
    for e in os.listdir("/proc"):
        if not e.isdigit() and e not in ("self", "thread-self"):
            keep.append(f"/proc/{e}")
    return [*keep, f"/proc/{os.getpid()}"]


def _landlock(
    read: list[str],
    write: list[str],
    devices: list[str],
    abi: int,
    list_only: tuple[str, ...] = (),
    no_inet: bool = False,
) -> None:
    handled = _fs_rights(abi)
    # no_inet: TCP bind/connect handled with no rule = denied, a second layer under seccomp
    net = NET_BIND_TCP | NET_CONNECT_TCP if no_inet and abi >= 4 else 0
    if abi >= 6:  # handled_access_fs, handled_access_net, scoped
        attr = struct.pack("<QQQ", handled, net, LANDLOCK_SCOPE_SIGNAL | LANDLOCK_SCOPE_ABSTRACT_UNIX_SOCKET)
    elif abi >= 4:
        attr = struct.pack("<QQ", handled, net)
    else:
        attr = struct.pack("<Q", handled)
    buf = ctypes.create_string_buffer(attr, len(attr))
    ruleset = _syscall(SYS_CREATE_RULESET, buf, ctypes.c_size_t(len(attr)), ctypes.c_uint32(0))
    read_rights = FS_EXECUTE | FS_READ_FILE | FS_READ_DIR
    write_rights = handled & ~(FS_MAKE_BLOCK | FS_MAKE_CHAR)  # no device nodes (root: raw disks)
    try:
        for paths, rights in (
            (list(list_only), FS_READ_DIR),
            (read, read_rights),
            (write, write_rights),
            (devices, read_rights | FS_WRITE_FILE | (FS_IOCTL_DEV if abi >= 5 else 0)),
        ):
            for path in dict.fromkeys(os.path.realpath(p) for p in paths):
                try:
                    fd = os.open(path, os.O_PATH | os.O_CLOEXEC)
                except OSError:
                    continue  # missing path: nothing to allow
                try:
                    allowed = rights & handled
                    if not os.path.isdir(path):
                        allowed &= _FILE_RIGHTS
                    rule = ctypes.create_string_buffer(struct.pack("<Qi", allowed, fd), 12)  # packed struct
                    _syscall(
                        SYS_ADD_RULE, ctypes.c_int(ruleset), ctypes.c_int(RULE_PATH_BENEATH), rule, ctypes.c_uint32(0)
                    )
                finally:
                    os.close(fd)
        _no_new_privs()
        _syscall(SYS_RESTRICT_SELF, ctypes.c_int(ruleset), ctypes.c_uint32(0))
    finally:
        os.close(ruleset)


class _SockFilter(ctypes.Structure):
    _fields_ = [("code", ctypes.c_uint16), ("jt", ctypes.c_uint8), ("jf", ctypes.c_uint8), ("k", ctypes.c_uint32)]


class _SockFprog(ctypes.Structure):
    _fields_ = [("len", ctypes.c_ushort), ("filter", ctypes.POINTER(_SockFilter))]


def _seccomp(no_inet: bool, protect: list[int], no_trace: bool = True, no_unix: bool = False) -> None:
    """One filter: socket() for AF_INET/AF_INET6/AF_PACKET fails with EACCES (``no_inet``), for
    AF_UNIX too (``no_unix``; socketpair and SOCK_SEQPACKET stay allowed: see below); signals
    to the ``protect`` pids, their process groups and kill(-1) fail with EPERM, as does
    pidfd_send_signal (a pidfd can come from opening /proc/<pid>); io_uring and x32 syscalls are
    always denied (both would bypass the rules above), as are System V IPC, mq_open, the keyrings,
    and prlimit/setpriority on any process but the caller; ``no_trace``: ptrace,
    process_vm_readv/writev and pidfd_getfd fail with EPERM (debuggers inside the plugin too)."""
    machine = platform.machine()
    if machine not in _ARCH:
        raise OSError(errno.ENOSYS, f"seccomp filter not written for {machine}")
    audit_arch, nr_socket = _ARCH[machine]
    ld_w_abs, jeq_k, jset_k, ret_k, alu_and_k = 0x20, 0x15, 0x45, 0x06, 0x54
    eacces, eperm = SECCOMP_RET_ERRNO | errno.EACCES, SECCOMP_RET_ERRNO | errno.EPERM
    targets = sorted({x & 0xFFFFFFFF for p in protect for x in (p, -p)} | {0xFFFFFFFF}) if protect else []
    # tiny assembler: (op, jt_label, jf_label, k); labels resolve to forward offsets
    prog: list[tuple[int, str | None, str | None, int]] = []
    labels: dict[str, int] = {}

    def emit(op: int, k: int, jt: str | None = None, jf: str | None = None) -> None:
        prog.append((op, jt, jf, k))

    emit(ld_w_abs, 4)  # A = arch
    emit(jeq_k, audit_arch, None, "eacces")  # other ABI (x32/compat): deny everything
    emit(ld_w_abs, 0)  # A = syscall nr
    if machine == "x86_64":
        emit(jset_k, X32_SYSCALL_BIT, "eacces")  # x32 numbers carry the native arch: deny them too
    for nr in (*_URING_NRS, *_IPC_NRS[machine]):
        emit(jeq_k, nr, "eperm")
    emit(jeq_k, _PRLIMIT_NR[machine], "prlimit")
    emit(jeq_k, _SETPRIORITY_NR[machine], "setpriority")
    if no_inet or no_unix:
        emit(jeq_k, nr_socket, "socket")
    if targets:
        for nr in (*_SIGNAL_NRS[machine], *_SCHED_NRS[machine]):
            emit(jeq_k, nr, "pid")
        emit(jeq_k, NR_PIDFD_SEND_SIGNAL, "eperm")
        emit(jeq_k, _TKILL_NR[machine], "eperm")
        emit(jeq_k, _FCNTL_NR[machine], "fcntl")
        emit(jeq_k, _IOCTL_NR[machine], "ioctl")
    if no_trace:
        for nr in _TRACE_NRS[machine]:
            emit(jeq_k, nr, "eperm")
    emit(ret_k, SECCOMP_RET_ALLOW)
    if no_inet or no_unix:
        labels["socket"] = len(prog)
        emit(ld_w_abs, 16)  # A = args[0] (low 32 bits): address family
        emit(jeq_k, AF_UNIX, "unix" if no_unix else "allow")
        if no_inet:  # an allow-list: AF_VSOCK, AF_XDP, Bluetooth, CAN ... would reach out as well
            emit(jeq_k, AF_NETLINK, "allow")  # interface lookups (getifaddrs); no packets out
            emit(ret_k, eacces)
        else:
            emit(ret_k, SECCOMP_RET_ALLOW)
    if no_unix:
        # the CUDA driver (580) opens an AF_UNIX SOCK_SEQPACKET socket in cuInit and fails without
        # it. A SEQPACKET socket can only connect to SEQPACKET listeners; D-Bus, docker.sock, X11
        # and nodecage's own sockets are SOCK_STREAM (connect fails with EPROTOTYPE).
        labels["unix"] = len(prog)
        emit(ld_w_abs, 24)  # A = args[1] (low 32 bits): type | SOCK_CLOEXEC | SOCK_NONBLOCK
        emit(alu_and_k, 0xF)
        emit(jeq_k, SOCK_SEQPACKET, None, "eacces")
        emit(ret_k, SECCOMP_RET_ALLOW)
    if targets:
        labels["pid"] = len(prog)
        emit(ld_w_abs, 16)  # A = args[0] (low 32 bits): pid_t
        for t in targets:
            emit(jeq_k, t, "eperm")
        emit(ret_k, SECCOMP_RET_ALLOW)
        labels["fcntl"] = len(prog)
        emit(ld_w_abs, 24)  # A = args[1]: cmd
        emit(jeq_k, F_SETOWN, "eperm")
        emit(jeq_k, F_SETOWN_EX, "eperm")
        emit(ret_k, SECCOMP_RET_ALLOW)
        labels["ioctl"] = len(prog)
        emit(ld_w_abs, 24)  # A = args[1]: request
        emit(jeq_k, FIOSETOWN, "eperm")
        emit(jeq_k, SIOCSPGRP, "eperm")
        emit(ret_k, SECCOMP_RET_ALLOW)
    labels["prlimit"] = len(prog)
    emit(ld_w_abs, 16)  # A = args[0]: pid
    emit(jeq_k, 0, "allow", "eperm")
    labels["setpriority"] = len(prog)
    emit(ld_w_abs, 16)  # A = args[0]: which
    emit(jeq_k, PRIO_USER, "eperm")  # who = 0 would mean every process of this user
    emit(ld_w_abs, 24)  # A = args[1]: who
    emit(jeq_k, 0, "allow", "eperm")
    labels["allow"] = len(prog)
    emit(ret_k, SECCOMP_RET_ALLOW)
    labels["eacces"] = len(prog)
    emit(ret_k, eacces)
    labels["eperm"] = len(prog)
    emit(ret_k, eperm)

    def off(i: int, label: str | None) -> int:
        if label is None:
            return 0
        d = labels[label] - i - 1
        if not 0 <= d <= 255:
            raise OSError(errno.E2BIG, "seccomp program too long")
        return d

    code = [_SockFilter(op, off(i, jt), off(i, jf), k) for i, (op, jt, jf, k) in enumerate(prog)]
    filters = (_SockFilter * len(code))(*code)
    fprog = _SockFprog(len(code), ctypes.cast(filters, ctypes.POINTER(_SockFilter)))
    _no_new_privs()
    if _libc().prctl(PR_SET_SECCOMP, SECCOMP_MODE_FILTER, ctypes.byref(fprog), 0, 0) != 0:
        e = ctypes.get_errno()
        raise OSError(e, os.strerror(e))


# --- mount namespace fallback
CLONE_NEWNS, CLONE_NEWUSER = 0x00020000, 0x10000000
MS_RDONLY, MS_NOSUID, MS_NODEV, MS_NOEXEC = 1, 2, 4, 8
MS_REMOUNT, MS_BIND, MS_REC, MS_PRIVATE = 32, 4096, 16384, 1 << 18
MS_NOATIME, MS_NODIRATIME, MS_RELATIME = 1024, 2048, 1 << 21
MNT_DETACH = 2
_SYS_PIVOT_ROOT = {"x86_64": 155, "aarch64": 41}
# statvfs f_flag bit -> mount flag that must be repeated on a read-only remount (locked flags)
_KEEP = [(2, MS_NOSUID), (4, MS_NODEV), (8, MS_NOEXEC), (1024, MS_NOATIME), (2048, MS_NODIRATIME), (4096, MS_RELATIME)]
PR_CAPBSET_DROP = 24
_CAP_V3 = 0x20080522
CAP_DAC_OVERRIDE = 1


def _check(r: int) -> None:
    if r != 0:
        e = ctypes.get_errno()
        raise OSError(e, os.strerror(e))


def _mount(src: str | None, dst: str, fstype: str | None, flags: int, data: str | None = None) -> None:
    libc = _libc()

    def enc(x: str | None) -> bytes | None:
        return x.encode() if x is not None else None

    _check(libc.mount(enc(src), enc(dst), enc(fstype), ctypes.c_ulong(flags), enc(data)))


def _write_file(path: str, text: str) -> None:
    fd = os.open(path, os.O_WRONLY)
    try:
        os.write(fd, text.encode())
    finally:
        os.close(fd)


def _keep_memlock() -> None:
    """Root locks memory through CAP_IPC_LOCK, not RLIMIT_MEMLOCK (often 64 KiB-8 MiB in containers);
    raise the limit before the capability goes, so the driver's pinned memory keeps working."""
    import resource

    soft, hard = resource.getrlimit(resource.RLIMIT_MEMLOCK)
    for limit in ((resource.RLIM_INFINITY, resource.RLIM_INFINITY), (hard, hard)):
        try:
            resource.setrlimit(resource.RLIMIT_MEMLOCK, limit)
            return
        except (OSError, ValueError):
            continue


def _drop_capabilities(keep: int = 0) -> None:
    """Drop every capability except those in the ``keep`` bit mask (of the ones held)."""
    libc = _libc()
    _keep_memlock()
    for cap in range(64):
        if keep >> cap & 1:
            continue
        libc.prctl(PR_CAPBSET_DROP, cap, 0, 0, 0)  # EINVAL past the last capability: ignore

    class Header(ctypes.Structure):
        _fields_ = [("version", ctypes.c_uint32), ("pid", ctypes.c_int)]

    class Data(ctypes.Structure):
        _fields_ = [("effective", ctypes.c_uint32), ("permitted", ctypes.c_uint32), ("inheritable", ctypes.c_uint32)]

    data = (Data * 2)()
    if keep:
        _check(libc.capget(ctypes.byref(Header(_CAP_V3, 0)), data))
        held = data[0].permitted & keep  # only low capabilities (< 32) are ever kept
        data = (Data * 2)()
        data[0].effective = data[0].permitted = held
    _check(libc.capset(ctypes.byref(Header(_CAP_V3, 0)), data))
    _no_new_privs()


def _namespace_view(
    read: list[str],
    write: list[str],
    devices: list[str],
    root: str | None = None,
    user_ns: bool = True,
    drop_caps: bool = True,  # False only for diagnostics: without it the view can be undone
) -> str:
    """Replace the file system view of this process by the permitted paths only. Single-threaded callers only."""
    machine = platform.machine()
    if machine not in _SYS_PIVOT_ROOT:
        raise OSError(errno.ENOSYS, f"pivot_root not wired for {machine}")
    libc = _libc()
    uid, gid = os.getuid(), os.getgid()
    if user_ns and libc.unshare(CLONE_NEWUSER | CLONE_NEWNS) == 0:
        kind = "namespace-user"
        _write_file("/proc/self/setgroups", "deny")
        _write_file("/proc/self/uid_map", f"{uid} {uid} 1")
        _write_file("/proc/self/gid_map", f"{gid} {gid} 1")
    else:  # user namespaces blocked: a privileged container may still allow a mount namespace
        _check(libc.unshare(CLONE_NEWNS))
        kind = "namespace"
    _mount(None, "/", None, MS_REC | MS_PRIVATE)
    import tempfile

    root = root or tempfile.mkdtemp(prefix=".nc-root-")
    _mount("tmpfs", root, "tmpfs", MS_NOSUID | MS_NODEV, "mode=755")
    binds: dict[str, bool] = {}  # real path -> writable
    links: dict[str, str] = {}  # path -> symlink target (e.g. /lib64 -> usr/lib64), recreated in the view
    for paths, writable in ((read, False), (write, True), (devices, True)):
        for p in paths:
            p = os.path.abspath(p)
            if os.path.islink(p) and (os.path.dirname(p) == "/" or p in _DEV_LINKS):
                links[p] = os.readlink(p)
                if p in _DEV_LINKS:  # the target (own /proc entries) is bound with /proc
                    continue
            real = os.path.realpath(p)
            if os.path.exists(real):
                binds[real] = binds.get(real, False) or writable
    # a read-only path inside a writable one is covered by it (rights are a union, as in Landlock);
    # binding it again read-only would take write access away (e.g. the plugin's cwd in run_dir)
    for real in [r for r, w in binds.items() if not w]:
        if any(w and real.startswith(other.rstrip("/") + "/") for other, w in binds.items()):
            del binds[real]
    for real in sorted(binds, key=lambda x: x.count("/")):  # parents before children
        target = root + real
        if os.path.isdir(real):
            os.makedirs(target, exist_ok=True)
        else:
            os.makedirs(os.path.dirname(target), exist_ok=True)
            if not os.path.exists(target):
                open(target, "w").close()  # noqa: SIM115 - mount point for a file
        _mount(real, target, None, MS_BIND | MS_REC)
    for real, writable in binds.items():
        if not writable:
            keep = 0
            vfs = os.statvfs(real).f_flag
            for bit, flag in _KEEP:
                if vfs & bit:
                    keep |= flag
            _mount(None, root + real, None, MS_REMOUNT | MS_BIND | MS_RDONLY | keep)
    for link, dest in links.items():
        if not os.path.lexists(root + link):
            os.makedirs(os.path.dirname(root + link), exist_ok=True)
            os.symlink(dest, root + link)
    cwd = os.getcwd()
    old = root + "/.old-root"
    os.mkdir(old)
    _check(libc.syscall(_SYS_PIVOT_ROOT[machine], root.encode(), old.encode()))
    os.chdir("/")
    _check(libc.umount2(b"/.old-root", MNT_DETACH))
    os.rmdir("/.old-root")
    _mount(None, "/", None, MS_REMOUNT | MS_BIND | MS_RDONLY | MS_NOSUID | MS_NODEV)  # the skeleton itself
    try:
        os.chdir(cwd)
    except OSError:
        os.chdir("/")
    if drop_caps:
        _drop_capabilities()  # no caps: no mount, umount or remount, so the view stays
    return kind


def namespace_available() -> bool:
    """Whether this process could build the mount namespace view (tried in a throwaway child)."""
    if sys.platform != "linux" or platform.machine() not in _SYS_PIVOT_ROOT:
        return False
    import tempfile

    # a full trial: unshare alone can succeed where mounting then fails (e.g. Ubuntu's AppArmor
    # restriction on unprivileged user namespaces)
    root = tempfile.mkdtemp(prefix=".nc-root-probe-")
    try:
        pid = os.fork()
        if pid == 0:  # pragma: no cover - child
            code = 1
            try:
                _namespace_view(default_read_paths(), [], [], root=root)
                code = 0
            except BaseException:
                pass
            os._exit(code)
        return os.waitpid(pid, 0)[1] == 0
    finally:
        os.rmdir(root)


def apply(policy: Policy) -> Applied:
    """Restrict the calling process for good. Raises SandboxError in mode 'require' if a part is unavailable."""
    out = Applied()
    if policy.mode == "off":
        return out
    if policy.mode not in MODES:
        raise SandboxError(f"mode must be one of {MODES}")
    if policy.network not in NETWORK:
        raise SandboxError(f"network must be one of {NETWORK}")

    def missing(part: str, why: str) -> str:
        msg = f"sandbox: {part} restriction unavailable ({why}); running WITHOUT it"
        if policy.mode == "require":
            raise SandboxError(msg.replace("; running WITHOUT it", ""))
        out.warnings.append(msg)
        return f"unavailable: {why}"

    # network and signals first: the seccomp filter does not depend on file access
    no_inet = policy.network != "open"
    if policy.network == "local":
        out.warnings.append("sandbox: network 'local' is not enforceable yet; blocking like 'none'")
    try:  # always: ptrace and friends are never needed by a plugin
        _seccomp(no_inet, policy.protect_pids, no_unix=not policy.unix_sockets)
        out.net = "seccomp" if no_inet else "open"
        out.unix = "open" if policy.unix_sockets else "seccomp"
        out.signals = "seccomp" if policy.protect_pids else "off"
        out.trace = "seccomp"
    except OSError as exc:
        why = exc.strerror or str(exc)
        out.net = missing("network", why) if no_inet else "open"
        if policy.protect_pids:
            out.signals = missing("signal", why)
        out.trace = missing("ptrace", why)
        out.unix = "open" if policy.unix_sockets else missing("unix socket", why)

    if policy.fs_method not in FS_METHODS:
        raise SandboxError(f"fs_method must be one of {FS_METHODS}")
    read = [*default_read_paths(), *policy.read]
    # a process may write its own /proc/<pid> files (any user can); drivers do: CUDA's cuInit fails
    # with "OS call failed" when /proc/self is read-only. /proc/sys and other processes stay read-only.
    write = [*policy.write, "/dev/shm", f"/proc/{os.getpid()}"]
    abi = landlock_abi() if policy.fs_method in ("auto", "landlock") else 0
    why = []
    if abi:
        try:
            ll_read = [p for p in read if os.path.realpath(p) != "/proc"] + _proc_paths()
            _landlock(ll_read, write, device_paths(), abi, ("/proc", "/dev", *policy.list_dirs), no_inet)
            # root keeps only its right to use files of other users (e.g. a bind-mounted output
            # folder); Landlock still decides which files those are
            _drop_capabilities(keep=1 << CAP_DAC_OVERRIDE)
            out.fs = f"landlock-abi{abi}"
            if no_inet and abi >= 4 and out.net == "seccomp":
                out.net = "seccomp+landlock"
            if abi >= 6 and out.signals == "seccomp":
                out.signals = "seccomp+landlock-scope"
        except OSError as exc:
            why.append(f"Landlock: {exc.strerror or exc}")
    elif policy.fs_method != "namespace":
        why.append("Landlock: not supported by this kernel or blocked in this container")
    if not out.fs.startswith("landlock") and policy.fs_method != "landlock":
        try:
            out.fs = _namespace_view(read, write, [*device_paths(), *_DEV_LINKS])
        except OSError as exc:
            why.append(f"namespace: {exc.strerror or exc}")
    if out.fs == "off":
        out.fs = missing("file", "; ".join(why))
    for w in out.warnings:
        print(w, file=sys.stderr, flush=True)
    return out
