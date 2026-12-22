# Changelog

All notable changes to this project are listed here. Versions follow [SemVer](https://semver.org/);
before 1.0 a minor version may break the API.

## 0.1.0 — unreleased

First public version. Linux only (x86_64, aarch64); Python 3.11+; PyTorch optional.
Licensed under Apache-2.0; contributions are signed off under the DCO.

### nodecage
- Buffer pools in shared memory (`shm`) or GPU memory (`cuda`, CUDA IPC), allocated once and
  shared; each message carries a 52-byte descriptor (pool, slot, shape, dtype, sequence), and the
  receiver validates every descriptor before use.
- Bus (topic publish/subscribe) and RPC (request/response with nested values and tensors).
- Host process manager: one process per plugin, restart with backoff, health checks, service
  plugins, VRAM broker (`vram_budget_mb`), TOML manifests, `nodecage` CLI.
- Sandbox for plugins with `[permissions]`: Landlock (or a mount namespace) for files, seccomp
  for the network; restricted plugins get an allowlisted environment, cannot signal the host or
  read its `/proc` files, and die with the host. `ptrace` and `process_vm_*` are always denied;
  control messages from plugins are unpickled with an allowlist. See SECURITY.md.
- Hardening from a pre-release review: io_uring and x32 syscalls are denied, Landlock also blocks
  TCP (ABI 4+) and abstract Unix sockets (ABI 6+), plugins start in their private temp directory,
  the host gets the plugin config through a pipe and opens run_dir files without following
  symlinks.
- Sandboxed plugins cannot create Unix sockets (no D-Bus, docker.sock, X11): the sockets of their
  wiring are opened by the host and passed over (`nodecage.connector`); a plugin can no longer
  subscribe to topics it is not wired to. `permissions.unix_sockets = true` opts out (NVIDIA MPS).
- A plugin writes only its own `run_dir/p/<name>/` (status file, private temp dir), emptied at each
  start; sockets, logs and other plugins' files are out of its reach. Malformed acknowledgements
  or publisher messages drop that one connection instead of raising in the plugin.
- A plugin cannot exhaust the host's file descriptors with pool announcements (at most 32 live
  pools per peer, no reused ids), crash the VRAM broker with malformed messages or register under
  another plugin's name (the host hands each plugin a broker connection bound to it). CUDA pool
  handles are checked against the pool's shape and the real allocation size. A late RPC reply
  after a timeout no longer breaks the next call.
- Shared memory pools on Linux are sealed memfds passed as file descriptors (SCM_RIGHTS) instead of
  named `/dev/shm` blocks: no other process can open them by name or truncate them under a reader.
  New helpers `send_pool` / `recv_pool`; `BufferPool.attach(handle, fds)`.
- Second review: `tkill` and SIGIO ownership (`F_SETOWN`, `FIOSETOWN`) cannot signal the host;
  socket families are an allow-list; handles naming a `/dev/shm` file are refused on Linux; a
  plugin that stops reading cannot freeze the VRAM broker; topic sockets live in `run_dir/t/` and a
  topic has one publisher; CUDA pool handles travel as plain data, so the control-message
  unpickler resolves no torch callable.
- A plugin's status file is written under a lock: the status thread and the main thread could
  race on the shared temporary file and fail the plugin's start.
- Third review: a plugin could kill the host with `prlimit` (a CPU time limit), and one started by
  root kept its capabilities under Landlock and could open raw disks. `prlimit` and `setpriority`
  on other processes, System V IPC, POSIX message queues and the kernel keyrings are now refused;
  capabilities are dropped on both file paths; `/dev` is an allow-list (GPU devices, `null`, ...).
- Benchmarks in `bench/` (not part of the package).

### nodecage-comfyui
- Runs unmodified ComfyUI custom node packs in sandboxed worker processes; a crashing pack fails
  its node and restarts while ComfyUI keeps running.
- Hardening: the worker no longer reads all of the ComfyUI folder (not `user/`, `output/`,
  `custom_nodes/` or other packs); its temp files are mirrored without following links; it cannot
  replace already registered nodes; ComfyUI's cancel reaches it, and a worker that does not stop
  (or exceeds `call_timeout`) is killed and restarted. The temp mirror walks by directory
  descriptor (no folder-swap race); the watcher signals only its own child.
- Workers resolve model folders as ComfyUI's own process does (`--base-directory`,
  `--models-directory`, `extra_model_paths.yaml`, `--extra-model-paths-config`) and may read
  those folders, but none that holds or sits in user data, custom nodes or the run folder.
