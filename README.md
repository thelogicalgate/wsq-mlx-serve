# WSQ Quantization Plugin for MLX-Serve

Native Apple Silicon (`arm64` Metal) quantization runtime plugin (`wsq.dylib`) for **[MLX-Serve](https://github.com/ddalcu/mlx-serve)**.

WSQ brings 35B MoE models like **Qwen4-35B-A3B** and **Swift-Qwen4-35B-A3B** cleanly onto **16 GB–24 GB Macs** at 64K context — retaining **98.9%–102.8%** of MLX 8-bit quality while outrunning native MLX 8-bit, `oQh`, and GGUF baselines.

> **Compatibility:** Prebuilt releases available for **`MLX-Serve v26.12.4`** *(Latest)* and **`MLX-Serve v26.12.2`** (`macOS arm64`, Apple Silicon). Because MLX-Serve pins plugins to the server's exact MLX kit hash, always download the release matching your installed `MLX-Serve` version (`mlx-serve --version`).
>
> **Important Security Notice (Compiled Binary — Install at Your Own Risk):**
> `wsq.dylib` is distributed as a **closed-source, precompiled native `arm64` binary** (proprietary / patent-pending quantization format) and is **not** part of the open-source `CommunityServe/plugins` catalog. Native plugins run inside the `mlx-serve` process with your user permissions — **only install and run this binary at your own risk**, and verify its SHA-256 and imports below before loading it. See [LICENSE](LICENSE) and [THIRD_PARTY_NOTICES.txt](THIRD_PARTY_NOTICES.txt).

---

## Security & Local Self-Verification

| MLX-Serve Version | GitHub Release | `wsq.dylib` SHA-256 | Notes |
| :--- | :--- | :--- | :--- |
| **`v26.12.4`** *(Latest)* | [`v1.0.4-mlx-serve-26.12.4`](https://github.com/thelogicalgate/wsq-mlx-serve/releases/tag/v1.0.4-mlx-serve-26.12.4) | `263e6918be8586239002cb1dfd711b362d64824a477ef4695eb7ed7e25b96de0` | Universal M1–M5: M5 Metal 4.0 NAX fused prefill (`+10–31%` faster prefill up to `4,000+ tok/s`, zero temp expert bank) + faster bit-exact M1–M5 rotation & zero-copy reduction (`0.0` KL exact, drop-in upgrade; `kit-26.12.4`) |
| **`v26.12.2`** | [`v1.0.4-mlx-serve-26.12.2`](https://github.com/thelogicalgate/wsq-mlx-serve/releases/tag/v1.0.4-mlx-serve-26.12.2) | `fca7e2e3db31c66a53778b68b88496e4b088818c3b985c1fa4854930ead292b3` | Universal M1–M5 + `v1.0.4` M5 NAX fused prefill & M1–M5 speedups (`kit-26.12.2`; prior `v1.0.0` [VirusTotal `0 / 47` clean](https://www.virustotal.com/gui/file/78f805b8476de41a19bdf8fe527afc3cdcfb3cc464ce355aa42ffb4362ab1c15)) |

Before installing `wsq.dylib`, you can also independently inspect the binary on your own Mac in seconds:

```bash
# 1. Verify exact SHA-256 checksum (compare against the table above / SHA256SUMS.txt)
shasum -a 256 wsq.dylib

# 2. Verify linked dynamic libraries (only libSystem.B.dylib)
otool -L wsq.dylib

# 3. Verify imported symbols (strictly MLX-C math ops + malloc/free; ZERO network, filesystem, env, or exec imports)
nm -u wsq.dylib

# 4. Verify zero raw ARM64 supervisor syscalls
otool -tV wsq.dylib | grep -i '\bsvc\b' | wc -l
# Expected: 0
```

---

## Automated Setup or Upgrade with an AI Coding Agent

Point any AI coding agent (Claude Code, Antigravity, Cursor, Codex, OpenCode, etc.) at this repo:

- **Fresh setup (plugin + best model for your Mac):**
  > *"Follow `https://github.com/thelogicalgate/wsq-mlx-serve/blob/main/AGENT_INSTALL.md` to check which WSQ tier (`T0`/`T1`/`T2`) fits my Mac best, verify and install `wsq.dylib`, download the model, and smoke-test it."*
- **Update `wsq.dylib` only (already have WSQ models installed):**
  > *"Follow `https://github.com/thelogicalgate/wsq-mlx-serve/blob/main/AGENTS.md` to verify and update my `wsq.dylib` plugin to the latest release for my MLX-Serve version (plugin only, no model downloads)."*

The agent instructions live in **[AGENT_INSTALL.md](AGENT_INSTALL.md)** and **[AGENTS.md](AGENTS.md)**. The agent will check your `MLX-Serve` version, verify the SHA-256 and imports of `wsq.dylib`, ask for your confirmation before installing the binary, and either upgrade the plugin in place or complete a full model setup.

---

## Understanding WSQ Tiers (`T0`, `T1`, `T2` → Bits)

Every WSQ Qwen4 / Swift-Qwen4 pack keeps sensitive layers in high precision (**8-bit `g64`** dense attention, GDN, shared experts, `lm_head`, and native MTP draft head; exact **BF16** vision encoder, embeddings, routers, and norms; **4-bit `g32`** CPU-mmapped `ngram_table.bin`) and compresses the `120` routed MoE expert banks to one of three WSQ tiers:

| Tier | MoE Bits (`bpw`) | Dense / Attention / MTP | Effective Trunk `bpw` | Disk Size | Active RAM @ 64K* | Best For |
| :--- | :---: | :---: | :---: | ---: | ---: | :--- |
| **`WSQ-T0`** | **2.15-bit** | 8-bit (`g64`) | **3.13 bpw** | `27.4 GB` | **`15.4 GiB`** *(+0.83 w/ Vision)* | Smallest footprint — fits **16 GB–24 GB Macs**, beats MLX 2-bit in size, speed, and quality |
| **`WSQ-T1`** | **2.65-bit** | 8-bit (`g64`) | **3.59 bpw** | `29.5 GB` | **`17.4–18.7 GiB`** *(+0.83 w/ Vision)* | Best all-around balance — fits **24 GB Macs** with near-lossless accuracy |
| **`WSQ-T2`** | **3.15-bit** | 8-bit (`g64`) | **4.05 bpw** | `31.5 GB` | **`19.1–19.5 GiB`** *(+0.83 w/ Vision)* | Maximum quality — matches/beats MLX 8-bit (`100.1%–101.5%`) at half the RAM and ~35% faster decode |

*\*Active RAM @ 64K = measured live GPU LM weights + 64K KV cache (`--no-vision`, matching the benchmark graphics below). Loading the included BF16 vision encoder adds `0.83 GiB`; pass `--no-vision` on tight 16 GB Macs to reclaim it. The 12.8 GB (`11.9 GiB`) 4-bit n-gram table is CPU-mmapped on demand by default (0 GPU VRAM).*

---

## How to Install `wsq.dylib` in MLX-Serve

### Step 1 — Download `wsq.dylib` Matching Your MLX-Serve Version and Verify SHA-256

Download the release matching your `mlx-serve --version` from **[Releases](https://github.com/thelogicalgate/wsq-mlx-serve/releases)** or via Terminal:

**For `MLX-Serve v26.12.4` (Latest):**
```bash
curl -L -o wsq.dylib \
  https://github.com/thelogicalgate/wsq-mlx-serve/releases/download/v1.0.4-mlx-serve-26.12.4/wsq.dylib

shasum -a 256 wsq.dylib
# Expected:
# 263e6918be8586239002cb1dfd711b362d64824a477ef4695eb7ed7e25b96de0  wsq.dylib
```

**For `MLX-Serve v26.12.2`:**
```bash
curl -L -o wsq.dylib \
  https://github.com/thelogicalgate/wsq-mlx-serve/releases/download/v1.0.4-mlx-serve-26.12.2/wsq.dylib

shasum -a 256 wsq.dylib
# Expected:
# fca7e2e3db31c66a53778b68b88496e4b088818c3b985c1fa4854930ead292b3  wsq.dylib
```

*(If you downloaded `wsq.dylib` through Safari/Chrome instead of `curl`, clear the macOS Gatekeeper quarantine flag first:)*
```bash
xattr -d com.apple.quarantine wsq.dylib
```

### Step 2 — Install & Verify the Plugin

Run the MLX-Serve CLI bundled inside `MLX-Serve.app` (or `mlx-serve` if it is on your `PATH`):

```bash
/Applications/MLX-Serve.app/Contents/MacOS/mlx-serve plugin install ./wsq.dylib --yes
/Applications/MLX-Serve.app/Contents/MacOS/mlx-serve plugin check ~/.mlx-serve/plugins/wsq.dylib
```

You should see:
```text
wsq (quant) passes the conformance suite
```

### Step 3 — Enable Third-Party Plugins & Restart MLX-Serve

- **In the MLX-Serve macOS App:** Open **Settings → Plugins**, toggle **Enable third-party plugins** ON, and restart the server/app.
- **Or via Terminal:** Ensure `~/.mlx-serve/plugins.json` contains:
  ```json
  {
    "enabled": true
  }
  ```
  Then restart `MLX-Serve`.

### Step 4 — Pull & Run a WSQ Model

**CLI:**
```bash
# Swift-Qwen4 WSQ-Cal (recommended — faster thinking + calibrated accuracy)
mlx-serve run thelogicalgate/Swift-Qwen4-35B-A3B-WSQ-Cal-T1

# ThinkingCap-Qwen4 WSQ-Cal (shorter thinking + calibrated accuracy)
mlx-serve run thelogicalgate/ThinkingCap-Qwen4-35B-A3B-WSQ-Cal-T1

# Or base Qwen4-35B-A3B WSQ-Cal
mlx-serve run thelogicalgate/Qwen4-35B-A3B-WSQ-Cal-T1
```

**MLX-Serve macOS App:** Open **Models → Download**, paste any Hugging Face repo ID from the tables below (e.g. `thelogicalgate/Swift-Qwen4-35B-A3B-WSQ-Cal-T1`), download, and load.

> **Performance Tip (48 GB+ / 64 GB+ / 128 GB Macs):**
> In **MLX-Serve Settings → Server**, enable **`Keep n-gram table in memory`** (or pass `--ple-gpu` on CLI). This keeps the `11.9 GiB` 4-bit n-gram table resident on GPU (`~31 GiB` total @ 64K) for **`205–245 tok/s`** code decode and **`3,000–4,000 tok/s`** prefill on M5 Max with `wsq.dylib v1.0.4`. Leave **KV Cache Quantization = Off** and **MTP = On (Exact)**.

---

## Available Models on Hugging Face

All packs include the full **BF16 Vision encoder** (`+0.89 GB` disk / `+0.83 GiB` RAM; optional `--no-vision` toggle), ship with native **8-bit MTP draft heads**, and are licensed **Apache-2.0** (derived from official upstream weights).

### Swift-Qwen4-35B-A3B **WSQ-Cal** ([HF Collection](https://huggingface.co/collections/thelogicalgate/swift-qwen4-35b-a3b-wsq-cal-6b1f6eea9ee03ab1882b6989) · *Recommended — Faster Thinking + Calibrated* · from [`ukisai/Swift-Qwen4-35B-A3B`](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B))

Model-specific activation calibration on `ukisai/Swift-Qwen4-35B-A3B` cuts 40-layer held-out KL divergence by **16.9%** on `T2` (**−40.2%** on Code) with zero speed penalty on `wsq.dylib v1.0.3`:

| Model Repo | Tier (`MoE` / `Eff`) | Disk | Active RAM @ 64K* | 40-Layer Mean KL ↓ | Prose / Code PPL | Live Verify (`v1.0.3`) |
| :--- | :--- | ---: | ---: | :--- | :---: | ---: |
| [`thelogicalgate/Swift-Qwen4-35B-A3B-WSQ-Cal-T2`](https://huggingface.co/thelogicalgate/Swift-Qwen4-35B-A3B-WSQ-Cal-T2) | `T2` (`3.15b` / `4.05b`) | 31.5 GB | **19.5 GiB** | **0.067** *(−16.9% vs `0.081`)* | `8.66` / `2.15` | **218.5 t/s** |
| [`thelogicalgate/Swift-Qwen4-35B-A3B-WSQ-Cal-T1`](https://huggingface.co/thelogicalgate/Swift-Qwen4-35B-A3B-WSQ-Cal-T1) | `T1` (`2.65b` / `3.59b`) | 29.5 GB | **18.7 GiB** | **0.110** | `8.86` / `2.15` | **227.1 t/s** |
| [`thelogicalgate/Swift-Qwen4-35B-A3B-WSQ-Cal-T0`](https://huggingface.co/thelogicalgate/Swift-Qwen4-35B-A3B-WSQ-Cal-T0) | `T0` (`2.15b` / `3.13b`) | 27.4 GB | **15.4 GiB** | **0.179** | `9.24` / `2.16` | **265.5 t/s** |

### ThinkingCap-Qwen4-35B-A3B **WSQ-Cal** ([HF Collection](https://huggingface.co/collections/thelogicalgate/thinkingcap-qwen4-35b-a3b-wsq-cal-6b1f87b112c6bd26d19a443a) · *Shorter Thinking + Calibrated* · from [`bottlecapai/ThinkingCap-Qwen4-35B-A3B`](https://huggingface.co/bottlecapai/ThinkingCap-Qwen4-35B-A3B))

Model-specific activation calibration directly on Bottlecap AI's shorter-thinking `ThinkingCap-Qwen4-35B-A3B` (full BF16 Vision + 8-bit MTP included, live-verified on `MLX-Serve v26.12.4` + `wsq.dylib v1.0.3`):

| Model Repo | Tier (`MoE` / `Eff`) | Disk | Active RAM @ 64K* | 40-Layer Mean KL ↓ | Prose / Code PPL | Live Verify (`v1.0.3`) |
| :--- | :--- | ---: | ---: | :--- | :---: | ---: |
| [`thelogicalgate/ThinkingCap-Qwen4-35B-A3B-WSQ-Cal-T2`](https://huggingface.co/thelogicalgate/ThinkingCap-Qwen4-35B-A3B-WSQ-Cal-T2) | `T2` (`3.15b` / `4.05b`) | 31.5 GB | **~19.5 GiB** | **0.076** | `8.91` / `2.16` | **172.3 t/s** |
| [`thelogicalgate/ThinkingCap-Qwen4-35B-A3B-WSQ-Cal-T1`](https://huggingface.co/thelogicalgate/ThinkingCap-Qwen4-35B-A3B-WSQ-Cal-T1) | `T1` (`2.65b` / `3.59b`) | 29.5 GB | **~18.7 GiB** | **0.118** | `9.17` / `2.17` | **163.2 t/s** |
| [`thelogicalgate/ThinkingCap-Qwen4-35B-A3B-WSQ-Cal-T0`](https://huggingface.co/thelogicalgate/ThinkingCap-Qwen4-35B-A3B-WSQ-Cal-T0) | `T0` (`2.15b` / `3.13b`) | 27.4 GB | **~15.4 GiB** | **0.199** | `9.61` / `2.15` | **160.6 t/s** |

### Qwen4-35B-A3B **WSQ-Cal** ([HF Collection](https://huggingface.co/collections/thelogicalgate/qwen4-35b-a3b-wsq-cal-6b1f3c73f5980c9eeda4cd46) · *Calibrated Base Qwen4 — Lowest KL & #1 Overall Score* · from [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B))

Calibrated WSQ cuts held-out 40-layer KL divergence by **13%–23%** vs data-free WSQ using the **exact same `wsq.dylib`** plugin (`100%` wire-compatible, zero runtime overhead). On `wsq.dylib v1.0.3`, 16K prefill reaches **`2,732–2,896 t/s`** and 16K decode reaches **`188–191 t/s`**:

| Model Repo | Tier (`MoE` / `Eff`) | Disk | Active RAM @ 64K* | Mean KL ↓ | Quality Retained (vs MLX 8-bit) | 16K Prefill (`v1.0.3`) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| [`thelogicalgate/Qwen4-35B-A3B-WSQ-Cal-T2`](https://huggingface.co/thelogicalgate/Qwen4-35B-A3B-WSQ-Cal-T2) | `T2` (`3.15b` / `4.05b`) | 31.5 GB | **19.5 GiB** | **0.071** *(−23%)* | **102.8%** (`+2.6 pp`, #1 overall) | **2,896 t/s** |
| [`thelogicalgate/Qwen4-35B-A3B-WSQ-Cal-T1`](https://huggingface.co/thelogicalgate/Qwen4-35B-A3B-WSQ-Cal-T1) | `T1` (`2.65b` / `3.59b`) | 29.4 GB | **16.9 GiB** | **0.119** *(−18%)* | **101.4%** (`+1.3 pp`) | **2,831 t/s** |
| [`thelogicalgate/Qwen4-35B-A3B-WSQ-Cal-T0`](https://huggingface.co/thelogicalgate/Qwen4-35B-A3B-WSQ-Cal-T0) | `T0` (`2.15b` / `3.13b`) | 27.4 GB | **15.5 GiB** | **0.197** *(−13%)* | **100.5%** (`+0.5 pp`) | **2,732 t/s** |

### Swift-Qwen4-35B-A3B — Data-Free WSQ ([HF Collection](https://huggingface.co/collections/thelogicalgate/swift-qwen4-35b-a3b-wsq-6b1ddb44badee1f41629cb20) · from [`ukisai/Swift-Qwen4-35B-A3B`](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B))

| Model Repo | Tier (`MoE` / `Eff`) | Disk | Active RAM @ 64K* | Quality Retained (vs MLX 8-bit) | 1-Slot Decode | 16K Prefill |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| [`thelogicalgate/Swift-Qwen4-35B-A3B-WSQ-T2`](https://huggingface.co/thelogicalgate/Swift-Qwen4-35B-A3B-WSQ-T2) | `T2` (`3.15b` / `4.05b`) | 31.5 GB | 19.5 GiB | **100.1%** (`+0.1 pp`) | **157 tok/s** *(233 w/ GPU PLE)* | 2,872 t/s |
| [`thelogicalgate/Swift-Qwen4-35B-A3B-WSQ-T1`](https://huggingface.co/thelogicalgate/Swift-Qwen4-35B-A3B-WSQ-T1) | `T1` (`2.65b` / `3.59b`) | 29.5 GB | 18.7 GiB | **98.9%** (`-1.0 pp`) | **154 tok/s** *(243 w/ GPU PLE)* | 2,861 t/s |
| [`thelogicalgate/Swift-Qwen4-35B-A3B-WSQ-T0`](https://huggingface.co/thelogicalgate/Swift-Qwen4-35B-A3B-WSQ-T0) | `T0` (`2.15b` / `3.13b`) | 27.4 GB | **15.4 GiB** | **98.9%** (`-1.0 pp`) | **150 tok/s** *(245 w/ GPU PLE)* | 2,649 t/s |

### Qwen4-35B-A3B — Data-Free WSQ ([HF Collection](https://huggingface.co/collections/thelogicalgate/qwen4-35b-a3b-wsq-6b1de5878764a3cd46683b9f) · from [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B))

| Model Repo | Tier (`MoE` / `Eff`) | Disk | Active RAM @ 64K* | Quality Retained (vs MLX 8-bit) | 1-Slot Decode | 16K Prefill |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| [`thelogicalgate/Qwen4-35B-A3B-WSQ-T2`](https://huggingface.co/thelogicalgate/Qwen4-35B-A3B-WSQ-T2) | `T2` (`3.15b` / `4.05b`) | 31.5 GB | 19.1 GiB | **101.5%** (`+1.4 pp`) | **167 tok/s** | 2,893 t/s |
| [`thelogicalgate/Qwen4-35B-A3B-WSQ-T1`](https://huggingface.co/thelogicalgate/Qwen4-35B-A3B-WSQ-T1) | `T1` (`2.65b` / `3.59b`) | 29.5 GB | 17.4 GiB | **102.2%** (`+2.1 pp`) | **146 tok/s** *(182 w/ GPU PLE)* | 2,719 t/s |
| [`thelogicalgate/Qwen4-35B-A3B-WSQ-T0`](https://huggingface.co/thelogicalgate/Qwen4-35B-A3B-WSQ-T0) | `T0` (`2.15b` / `3.13b`) | 27.4 GB | **15.4 GiB** | **100.2%** (`+0.2 pp`) | **163 tok/s** | 2,857 t/s |

### ThinkingCap-Qwen4-35B-A3B — Data-Free WSQ ([HF Collection](https://huggingface.co/collections/thelogicalgate/thinkingcap-qwen4-35b-a3b-wsq-6b1ee2e3d06e23bd2afe3c01) · from [`bottlecapai/ThinkingCap-Qwen4-35B-A3B`](https://huggingface.co/bottlecapai/ThinkingCap-Qwen4-35B-A3B))

Bottlecap AI's shorter-thinking `Qwen4-35B-A3B` variant (full BF16 Vision + 8-bit MTP included, live-verified on `MLX-Serve v26.12.4`):

| Model Repo | Tier (`MoE` / `Eff`) | Disk | Active RAM @ 64K* | Hardware Target |
| :--- | :--- | ---: | ---: | :--- |
| [`thelogicalgate/ThinkingCap-Qwen4-35B-A3B-WSQ-T2`](https://huggingface.co/thelogicalgate/ThinkingCap-Qwen4-35B-A3B-WSQ-T2) | `T2` (`3.15b` / `4.05b`) | 31.5 GB | `~19.1–19.5 GiB` | 24 GB–32 GB+ Macs (max accuracy) |
| [`thelogicalgate/ThinkingCap-Qwen4-35B-A3B-WSQ-T1`](https://huggingface.co/thelogicalgate/ThinkingCap-Qwen4-35B-A3B-WSQ-T1) | `T1` (`2.65b` / `3.59b`) | 29.5 GB | `~17.4–18.7 GiB` | 24 GB Macs (best balance) |
| [`thelogicalgate/ThinkingCap-Qwen4-35B-A3B-WSQ-T0`](https://huggingface.co/thelogicalgate/ThinkingCap-Qwen4-35B-A3B-WSQ-T0) | `T0` (`2.15b` / `3.13b`) | 27.4 GB | **`~15.4 GiB`** | 16 GB–24 GB Macs (smallest footprint) |

---

## Live Measured Benchmarks (Apple M5 Max 40-GPU, 128 GB)

All models evaluated live across **376 graded items** (`HumanEval`, `GSM8K`, `MMLU-Pro`, `ARC-Challenge`, `NIAH-16K`, `ToolCall JSON`) at `temp=0.0`, `effort=low`, head-to-head against native MLX affine (8/4/3/2-bit) on `MLX-Serve v26.12.2` and GGUF quants on `llama.cpp 1.1.1` Metal:

### Qwen4-35B-A3B — WSQ & WSQ-Cal vs oQh / oQ4e
![Qwen4-35B-A3B WSQ & WSQ-Cal vs oQh / oQ4e](assets/wsq_cal_vs_oqh_qwen4.png)

### Swift-Qwen4-35B-A3B
![Swift-Qwen4-35B-A3B WSQ Benchmark](assets/wsq_report_swift_qwen4_35b_a3b.png)

### Qwen4-35B-A3B
![Qwen4-35B-A3B WSQ Benchmark](assets/wsq_report_qwen4_35b_a3b.png)

---

## Troubleshooting

- **`[qwen4] wsq: 0 trunk linears on the quant plugin` or `weight prefix: ... — using the checkpoint's` in logs:** Both lines are **100% normal and expected**. Dense trunk projections (attention, shared expert, embeddings, `lm_head`) intentionally stay native 8-bit MLX for accuracy; only the 120 MoE expert banks (`40 layers × 3 × 256 experts`, >91% of the trunk) are WSQ-quantized and bind automatically to `wsq.dylib` on the next step.
- **`mlx-serve plugin check wsq.dylib --model <dir>` says `it does not claim the pack`:** Run `mlx-serve plugin check ~/.mlx-serve/plugins/wsq.dylib` **without `--model`**. The `--model` flag only checks the top-level dense-trunk `quantization` field (`8-bit affine`), not the WSQ MoE metadata.
- **`MLX-Serve` refuses to load `wsq.dylib` after an app update:** MLX-Serve checks the plugin's `mlx.version` ABI pin on startup. Check the [Releases page](https://github.com/thelogicalgate/wsq-mlx-serve/releases) for an updated `wsq.dylib` matching your MLX-Serve version and re-run `mlx-serve plugin install ./wsq.dylib --yes`.
- **`gather_mm` shape mismatch error on load:** This means `wsq.dylib` was not loaded for that invocation. Confirm `~/.mlx-serve/plugins.json` has `{"enabled": true}`, confirm the `wsq.dylib` release tag matches your `mlx-serve --version`, and run via the `MLX-Serve.app` GUI or `mlx-serve --serve` (offline CLI `--prompt` mode skips loading plugins).
- **Long TTFT / timeouts in Hermes or coding agents (especially on DeepSeek-V4.1 single-slot KV resume):** On architectures where MLX-Serve uses a single-slot KV prefix cache (`deepseek_v41`, `max-concurrent=1`), **any** side request to `127.0.0.1:8000` (e.g., Hermes's auto-title JSON call or concurrent `background_review` skill/memory fork) wipes the live session's KV cache and forces a full cold re-prefill on every turn. In `~/.hermes/config.yaml`, set `auxiliary.title_generation.model_upgrade_enabled: false` and `auxiliary.background_review.enabled: false` (or route them to a separate provider off your local MLX-Serve endpoint), and raise `request_timeout_seconds` / `stale_timeout_seconds` (e.g. `900`) on large streamed models. Also unload other models before loading streamed packs so the GPU expert cache claims full VRAM at load time.
