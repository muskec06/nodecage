# Example chain

`source -> transform -> sink`, one folder and one `plugin.toml` per plugin,
each in its own process; frames pass through `nodecage.bus` without copies.

```
uv run nodecage check examples/chain
uv run nodecage run examples/chain --duration 10
```

`scripts/gate_faz0.py` runs the same chain, kills the middle plugin and checks
that the host stays up, the plugin is restarted, data stays correct and no
buffer slot leaks (`--device cuda` on a Linux GPU machine).
