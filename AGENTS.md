# Agent Instructions

If a user asks you to install the **WSQ** plugin (`wsq.dylib`) and the best Qwen4 / Swift-Qwen4 WSQ model for their Mac, follow **[AGENT_INSTALL.md](AGENT_INSTALL.md)** step by step.

Key rules:
1. Inspect the Mac's architecture (`arm64`), unified memory (`hw.memsize`), free disk space, and `MLX-Serve` version first.
2. Pick the right tier (`T0` / `T1` / `T2`) from the RAM table in `AGENT_INSTALL.md`.
3. Download `wsq.dylib` to `/tmp`, verify its SHA-256 (`78f805b8476de41a19bdf8fe527afc3cdcfb3cc464ce355aa42ffb4362ab1c15`), `otool -L`, `nm -u`, and zero raw `svc` syscalls, and **get explicit user confirmation** before installing the precompiled binary.
4. Install and verify with `mlx-serve plugin install` + `mlx-serve plugin check`, enable `~/.mlx-serve/plugins.json`, pull the chosen model, and smoke-test it end to end.
