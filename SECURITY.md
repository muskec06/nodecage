# Security

Nodecage runs each plugin (for example a ComfyUI custom node pack) in its own process and, on
Linux, restricts what that process can reach. This page says what the restriction guarantees,
what it does not, and how to report a problem.

## Threat model

**Protects against:** a plugin that is buggy or malicious *in ordinary ways*: it crashes, leaks
memory, reads files it should not (SSH keys, browser profiles, `.env` files), sends data to the
internet, reads API keys from the environment, or signals, traces or inspects the host process.

**Assumes:** the Linux kernel, the GPU driver, PyTorch and the host process (the application that
starts the plugins) are trusted. The plugin's declared permissions (`plugin.toml`) are reviewed by
the person who installs it.

**Does not protect against:** kernel or GPU driver exploits, side channels, denial of service by
using up the GPU, CPU or disk the plugin is allowed to use, or a plugin whose *declared*
permissions are already too broad (for example `network = "open"`).

## How the restriction is applied

The plugin process restricts itself after start-up and before any plugin code is imported. The
restriction cannot be lifted afterwards, also not by child processes. `nodecage` picks one of two
paths for files:

| Path | Needs | Files | Denial reads |
|---|---|---|---|
| Landlock | kernel ≥ 5.13 with Landlock enabled | allow-list of paths; capabilities dropped (root keeps `CAP_DAC_OVERRIDE`, within the allowed paths) | `EACCES` |
| Mount namespace | unprivileged user namespaces | a new root holding only the permitted paths; capabilities dropped | `ENOENT` / `EROFS` |

Network, signal and tracing rules use seccomp on both paths. The plugin's status file
(`sandbox` field) records what was applied. With `sandbox = "auto"` (default) a missing part is
a printed warning; with `sandbox = "require"` the plugin refuses to start.

## What is blocked

Each item has a test in `tests/test_sandbox.py` or `tests/test_host.py`, run on both paths.

- **Files:** everything except the Python installation and import path, system libraries
  (`/usr`, `/lib*`, `/etc`, `/opt`), `/proc`, `/sys`, the plugin's own folder and
  `permissions.fs_read` (read); the plugin's own directory in the run directory (status file
  and private temp dir, emptied at every start), `/dev/shm` and `permissions.fs_write`
  (read + write). The rest of the run directory (sockets, logs, other plugins) is not writable.
- **Devices:** only GPU device files (`/dev/nvidia*`, `/dev/dri`, `/dev/kfd`, ...) and `null`, `zero`,
  `full`, `random`, `urandom`, `tty`. Disks, terminals, cameras, microphones and input devices are
  not reachable, and a plugin cannot create device nodes, also when it is started by root. A plugin
  that needs another device lists it in `fs_write`.
- **Network** (`network = "none"`): `socket()` is an allow-list: only Unix sockets (rules
  below) and netlink (interface lookups by libc and the driver) can be created; IPv4, IPv6,
  packet, vsock, Bluetooth, XDP and every other family fail. With Landlock ABI 4+ TCP
  bind/connect is denied as well. `io_uring` (which can open sockets on its
  own) and x32 system call numbers are always denied.
- **Unix sockets:** a plugin cannot create stream or datagram Unix sockets, so it cannot reach
  the session D-Bus, `docker.sock`, X11 or other local daemons. `socketpair` and `SOCK_SEQPACKET`
  sockets stay allowed: the CUDA driver needs the latter at start-up, and they connect only to
  SEQPACKET listeners, which these daemons are not. The sockets of its own
  wiring (output topics, service socket, input topics, VRAM broker) are opened by the host and
  handed over; the host checks they are real sockets, not links planted in the run directory.
  `permissions.unix_sockets = true` lifts this for plugins that need a local daemon, at that
  cost. (NVIDIA MPS clients connect to `/tmp/nvidia-mps` with a SEQPACKET socket; whether a
  sandboxed plugin works under MPS without this permission is not measured yet.)
- **Environment:** only an allow-list of variables (locale, threading, CUDA settings, …) plus
  `permissions.env` is passed; names that look like secrets (`*KEY*`, `*TOKEN*`, `*SECRET*`,
  `*PASSWORD*`, …) are never passed.
- **Host process:** signals to the host, its process group and `kill(-1)` fail; so do `tkill`
  and asking for SIGIO/SIGURG delivery to another process (`fcntl` `F_SETOWN`/`F_SETOWN_EX`,
  `ioctl` `FIOSETOWN`/`SIOCSPGRP`); under Landlock
  the host's `/proc/<pid>` files cannot be read; on the namespace path `environ`, `maps` and
  `mem` cannot be read.
- **Limits and priority of other processes:** `prlimit` (a CPU time limit on the host would kill it)
  and `setpriority` work on the plugin's own process only; the host's CPU affinity and scheduling
  policy cannot be changed through its process id.
- **Objects guarded by user id only:** System V shared memory, semaphores and message queues, POSIX
  message queues and the kernel keyrings are refused, whatever the network setting.
- **Tracing:** `ptrace`, `process_vm_readv`, `process_vm_writev` and `pidfd_getfd` always fail,
  whatever the network setting. This also covers a host that runs without a user namespace
  (same uid, for example a privileged container), where the kernel itself would allow them.
- **Code execution through messages:** tensors travel as JSON references; the few pickled
  control messages (pool handles, handshakes) are read with a restricted unpickler that resolves
  only nodecage's handle type. A CUDA IPC handle travels as plain data (numbers, bytes); the
  receiver calls torch's rebuild function itself, after checking it.
- **Shared memory pools (Linux):** anonymous memfds, not files in `/dev/shm`, handed over as
  file descriptors to the processes wired to them only. They are sealed against resizing, and a
  receiver maps only sealed memfds and refuses handles that name a `/dev/shm` file, so a peer
  cannot truncate a pool under a reader (SIGBUS). A
  sandboxed plugin cannot open another process's descriptors through `/proc` (it can list their
  numbers).
- **Protocol abuse against the host:** a peer may have at most 32 live pools (4096 per
  connection) and cannot reuse a pool id; refused descriptors are closed. A malformed hello or
  message to the VRAM broker drops that plugin only; `vram_mb` must be a positive integer that
  fits the budget. The host hands each plugin a broker connection bound to its name, so a plugin
  cannot register or act as another; a plugin that stops reading the broker's replies is dropped
  after 0.5 s instead of blocking the broker. A topic has one publisher: a second plugin cannot
  take over its socket, and topic sockets live apart from service and broker sockets. A CUDA pool
  handle must be well-typed plain data that matches the pool's shape and dtype, and the bytes it covers must lie inside the device allocation
  it maps (checked with `cuMemGetAddressRange`). An RPC reply that arrives after its call timed out
  is released and skipped.
- **Crashes and orphans:** the host survives a plugin crash; plugins exit when the host dies;
  shared memory is released after crash loops.

## What is not blocked (known limitations)

- **GPU memory.** Plugins share the GPU. A plugin can use up VRAM within its budget, and a GPU
  driver bug could expose another process's memory. Tensors handed to a plugin are shared, not
  copied: a plugin can read (and, while it holds them, write) the buffers it receives.
- **`network = "local"`** is enforced like `"none"` (stricter), with a warning. Allowing only
  loopback would need a network namespace, but a new namespace has its *own* loopback, so it
  would not reach services on the host's `localhost` either.
- **Subscribers share a pool and its generation counters:** a subscriber holds a writable
  mapping of its publisher's pool and generation block, so it can disturb other subscribers of
  the same topic (not other topics, the publisher's process or the host).
- **Child processes and their own `/proc`.** Under Landlock a child process started by the
  plugin cannot read or write its own `/proc/self` files; on the namespace path it can read
  them but not write them. Most tools are unaffected; a tool that writes to `/proc/self`
  (for example to set `oom_score_adj`) gets a permission error.
- **CPU affinity of single host threads.** The affinity and scheduling calls are refused for the
  host's process id, not for the ids of its other threads (thread libraries use these calls on
  their own threads). A plugin can slow such a thread down, not stop it.
- **Device files that appear later.** The device list is taken when the plugin starts: load the GPU
  driver's modules (`nvidia-smi` does) before starting plugins.
- **Host command line on the namespace path.** `/proc/<host-pid>/cmdline` is world-readable
  and stays readable there; do not put secrets on the command line.
- **A CUDA IPC handle is opened by the driver.** Beyond the checks above, the driver, not
  nodecage, decides what a handle maps; a forged handle can at worst map another allocation that
  the sending process could already reach.
- **Abstract SEQPACKET sockets below Landlock ABI 6.** On the namespace path and on kernels
  whose Landlock cannot scope abstract sockets (ABI < 6), a plugin may connect to an abstract-namespace SEQPACKET listener on the host;
  stream and datagram ones stay closed. Few daemons listen that way.
- **Results are data, not code, but still untrusted.** A plugin can return wrong or hostile
  values (huge strings, odd shapes within the slot); the host checks bounds and dtypes, the
  application must check the rest.
- **Other platforms.** On macOS and Windows plugins still run in separate processes, but no
  sandbox is applied.

## ComfyUI adapter

- An isolated pack's worker reads ComfyUI's code and models, its own pack, the input folder and
  `fs_read`; it does not read `user/` (settings, database), `output/`, `custom_nodes/`, other
  packs or hidden folders (`.git`, venvs). It can list the names in the ComfyUI folder itself.
  It writes the output folder and a private temp folder.
- Files from the worker's temp folder reach ComfyUI's temp folder only if they are regular files
  inside it: links, FIFOs and devices are skipped, so a worker cannot publish other files there.
- A worker cannot replace a node that is already registered (ComfyUI's own nodes, packs loaded
  earlier): such class types are refused when its proxy nodes are registered.
- ComfyUI's cancel button reaches the worker; a worker that does not stop within 10 s is killed
  and restarted. `call_timeout` (seconds) bounds any call in the same way; it is off by default.
- The temp mirror walks the worker's temp folder by directory descriptor and opens each file
  without following links, so swapping a folder for a link mid-copy publishes nothing outside it.
- The watcher signals a worker only while it is still the adapter's child (a reaped worker's pid
  may be reused).
- Known limitation: a worker writes the output folder, so it can leave links there; ComfyUI's
  `/view` may follow a link out of the folder. Serve ComfyUI only to people you trust with it
  until ComfyUI checks this itself.
- Known limitation: a pack loaded *after* the adapter can still replace the adapter's nodes, as
  any ComfyUI custom node can.

## Reporting a vulnerability

Please do not open a public issue. Use GitHub's private vulnerability reporting for this
repository (*Security* tab → *Report a vulnerability*). Include the kernel version, the sandbox
path from the status file and a minimal plugin that shows the problem. We aim to answer within
7 days.
