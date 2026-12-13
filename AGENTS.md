# Agent Instructions

If a user asks you to install the **WSQ** plugin (`wsq.dylib`) and the best Qwen4 / Swift-Qwen4 WSQ model for their Mac, follow **[AGENT_INSTALL.md](AGENT_INSTALL.md)** step by step.

Key rules:
1. Inspect the Mac's architecture (`arm64`), unified memory (`hw.memsize`), free disk space, and `MLX-Serve` version first.
2. Pick the right tier (`T0` / `T1` / `T2`) from the RAM table in `AGENT_INSTALL.md`.
3. Download the `wsq.dylib` release matching the user's `MLX-Serve` version (`v1.0.2-mlx-serve-26.12.4` for `26.12.4` or `v1.0.2-mlx-serve-26.12.2` for `26.12.2`) to `/tmp`, verify its SHA-256, `otool -L`, `nm -u`, and zero raw `svc` syscalls, and **get explicit user confirmation** before installing the precompiled binary.
4. Install and verify with `mlx-serve plugin install` + `mlx-serve plugin check ~/.mlx-serve/plugins/wsq.dylib` (without `--model`), enable `~/.mlx-serve/plugins.json`, pull the chosen model, and smoke-test it via `--serve`.
5. Ignore the benign `[qwen4] wsq: 0 trunk linears on the quant plugin` and `weight prefix: ... — using the checkpoint's` startup lines — both are expected because dense trunk layers stay 8-bit MLX while the 120 MoE expert banks bind to `wsq.dylib`.
