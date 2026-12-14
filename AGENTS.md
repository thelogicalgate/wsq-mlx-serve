# Agent Instructions

Follow **[AGENT_INSTALL.md](AGENT_INSTALL.md)** depending on what the user asked for:

## Upgrade `wsq.dylib` Only (Existing WSQ Users)
If the user only wants to update `wsq.dylib` (no model downloads needed — existing WSQ / WSQ-Cal weights stay 100% compatible):
1. Check `mlx-serve --version` and compare the currently installed `~/.mlx-serve/plugins/wsq.dylib` SHA-256 against the latest matching release (`v1.0.4-mlx-serve-26.12.4` for `26.12.4`, `v1.0.4-mlx-serve-26.12.2` for `26.12.2`, or check GitHub Releases for newer versions). If it already matches, tell the user they are already up to date and stop.
2. Download the matching `wsq.dylib` to `/tmp/wsq.dylib`, verify its SHA-256, `otool -L`, `nm -u`, and `0` raw `svc` syscalls, and **get explicit user confirmation** before installing.
3. Run `mlx-serve plugin install /tmp/wsq.dylib --yes`, `mlx-serve plugin check ~/.mlx-serve/plugins/wsq.dylib` (without `--model`), remove `/tmp/wsq.dylib`, and remind the user to restart `MLX-Serve`. Skip model selection and model downloads.

## Fresh Install (Plugin + Model)
If the user wants a full setup (`wsq.dylib` + best WSQ model for their Mac), follow Steps 1–6 of **[AGENT_INSTALL.md](AGENT_INSTALL.md)**:
1. Inspect the Mac's architecture (`arm64`), unified memory (`hw.memsize`), free disk space, and `MLX-Serve` version first.
2. Pick the right tier (`T0` / `T1` / `T2`) from the RAM table in `AGENT_INSTALL.md`.
3. Download the `wsq.dylib` release matching the user's `MLX-Serve` version (`v1.0.4-mlx-serve-26.12.4` for `26.12.4` or `v1.0.4-mlx-serve-26.12.2` for `26.12.2`) to `/tmp`, verify its SHA-256, `otool -L`, `nm -u`, and zero raw `svc` syscalls, and **get explicit user confirmation** before installing the precompiled binary.
4. Install and verify with `mlx-serve plugin install` + `mlx-serve plugin check ~/.mlx-serve/plugins/wsq.dylib` (without `--model`), enable `~/.mlx-serve/plugins.json`, pull the chosen model, and smoke-test it via `--serve`.
5. Ignore the benign `[qwen4] wsq: 0 trunk linears on the quant plugin` and `weight prefix: ... — using the checkpoint's` startup lines — both are expected because dense trunk layers stay 8-bit MLX while the 120 MoE expert banks bind to `wsq.dylib`.
