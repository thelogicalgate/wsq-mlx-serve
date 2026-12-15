# WSQ Reference Decoder Plugin for MLX-Serve (`Patent Pending`)

Native Apple Silicon (`arm64` Metal 3.0–4.0 / M5 NAX) quantization runtime plugin (`wsq.dylib`) and **auditable, build-from-source reference decoder** for **[MLX-Serve](https://github.com/ddalcu/mlx-serve)**.

WSQ brings 35B MoE models like **Qwen4-35B-A3B**, **Swift-Qwen4-35B-A3B**, and **ThinkingCap-Qwen4-35B-A3B** cleanly onto **16 GB–24 GB Macs** at 64K context — retaining **98.9%–102.8%** of MLX 8-bit quality while outrunning native MLX 8-bit, `oQh`, and GGUF baselines — and scales up to **full unpruned 763B MoE models** (**DeepSeek-V4.1-Flash**, all `40 × 384` experts, `2.53 bpw`, `0.00 MB` swap) on **128 GB Macs** via hybrid GPU-LRU + async `F_NOCACHE` NVMe streaming.

> **Source-Available Reference Decoder (`Patent Pending`):**
> The full, un-obfuscated Zig + Metal decoder source code (`plugin.zig`, `config.zig`, `kernels.zig`, `lut_data.zig`, `wsq_bank.zig`) is published right in this repository so you can audit every line and compile `wsq.dylib` yourself against the official `MLX-Serve` plugin kit.
>
> **License & Patent Notice:** This decoder is **Patent Pending** and distributed under the **[WSQ Reference Decoder License](LICENSE)** (see **[PATENTS.md](PATENTS.md)**). You are free to inspect, audit, compile, install, and run it for **inference on WSQ-formatted weights** (including personal, research, and commercial inference in MLX-Serve). **No patent license is granted** to build, distribute, or commercially offer WSQ encoders, quantizers, weight packers, or competing formats without a separate written commercial license.
>
> **Compatibility:** Prebuilt **`v1.1.2`** releases (compiled with `-Dtarget=aarch64-macos -Dcpu=apple_m1` for universal **M1–M5** compatibility with zero M4/M5-only `FEAT_CSSC` instructions, while dynamically engaging Metal 4.0 / M5 NAX at runtime) are available for **`MLX-Serve v26.12.4`** *(Latest)* and **`MLX-Serve v26.12.2`** (`macOS arm64`, Apple Silicon), or compile directly from source against your exact MLX-Serve plugin kit.

---

## Security & Local Self-Verification

| MLX-Serve Version | GitHub Release | `wsq.dylib` SHA-256 | Notes |
| :--- | :--- | :--- | :--- |
| **`v26.12.4`** *(Latest)* | [`v1.1.2-mlx-serve-26.12.4`](https://github.com/thelogicalgate/wsq-mlx-serve/releases/tag/v1.1.2-mlx-serve-26.12.4) | `83d1eab6065516ada4af13bf7c1cb2dc9f1e1055147dbdd8d64a5eab20ae2903` | **Universal M1–M5 fix (`-Dcpu=apple_m1`, fixes `SIGILL` / `FEAT_CSSC` on M1/M2/M3)** + M5 NAX fused prefill + DeepSeek-V4.1 763B 3-bank hybrid streaming (`kit-26.12.4`) |
| **`v26.12.2`** | [`v1.1.2-mlx-serve-26.12.2`](https://github.com/thelogicalgate/wsq-mlx-serve/releases/tag/v1.1.2-mlx-serve-26.12.2) | `3b0612edc91ac5539ece0bb883fe0ec4e548f3b331884a02507facff8d00c730` | Identical `v1.1.2` universal M1–M5 (`-Dcpu=apple_m1`) public decoder source compiled against `kit-26.12.2` |

If you install a prebuilt release binary, inspect it locally first (or build directly from the source in this repo):

```bash
# 1. Verify exact SHA-256 checksum (compare against the table above / SHA256SUMS.txt)
shasum -a 256 wsq.dylib

# 2. Verify linked dynamic libraries (strictly /usr/lib/libSystem.B.dylib)
otool -L wsq.dylib

# 3. Verify zero raw ARM64 supervisor syscalls
otool -tV wsq.dylib | grep -i '\bsvc\b' | wc -l
# Expected: 0
```

*(Note on `nm -u` in `v1.1.1`: `wsq.dylib` links only `/usr/lib/libSystem.B.dylib`. Because `v1.1.1` adds hybrid NVMe expert streaming via `mlx-serve`'s `kit.streamed.expert`, Zig 0.17's standard `std.Io.Threaded` vtable brings standard POSIX libc symbols into `nm -u` even though `wsq_bank.zig` only performs read-only `open`/`pread`/`fcntl` (`F_NOCACHE`) reads on `experts.bin`. Every line of source is in this repository so you can verify and compile from source yourself.)*

---

## Build From Source (Recommended for Maximum Transparency)

1. Download and extract the **`mlx-serve-plugin-kit`** tarball matching your installed `MLX-Serve` version (e.g., to `~/.mlx-serve/kit`).
2. Clone this repo, symlink `./kit`, build, test, and install:

```bash
git clone https://github.com/thelogicalgate/wsq-mlx-serve.git
cd wsq-mlx-serve
ln -s ~/.mlx-serve/kit ./kit

# Build optimized portable M1-M5 dylib and run MLX-free unit tests (uses the kit's Zig toolchain or Zig 0.17+)
./kit/.zig-toolchain/zig build -Doptimize=ReleaseFast -Dtarget=aarch64-macos -Dcpu=apple_m1
./kit/.zig-toolchain/zig build test -Dtarget=aarch64-macos -Dcpu=apple_m1

# Verify conformance and install into MLX-Serve
/Applications/MLX-Serve.app/Contents/MacOS/mlx-serve plugin check "$PWD/zig-out/lib/libwsq.dylib"
/Applications/MLX-Serve.app/Contents/MacOS/mlx-serve plugin install "$PWD/zig-out/lib/libwsq.dylib" --yes
```

---

## Automated Setup or Upgrade with an AI Coding Agent

Point any AI coding agent (Claude Code, Antigravity, Cursor, Codex, OpenCode, etc.) at this repo:

- **Fresh setup (plugin + best model for your Mac):**
  > *"Follow `https://github.com/thelogicalgate/wsq-mlx-serve/blob/main/AGENT_INSTALL.md` to check which WSQ model fits my Mac best, verify and install `wsq.dylib` (prebuilt or built from source), download the model, and smoke-test it."*
- **Update `wsq.dylib` only (already have WSQ models installed):**
  > *"Follow `https://github.com/thelogicalgate/wsq-mlx-serve/blob/main/AGENTS.md` to verify and update my `wsq.dylib` plugin to the latest release for my MLX-Serve version (plugin only, no model downloads)."*

The agent instructions live in **[AGENT_INSTALL.md](AGENT_INSTALL.md)** and **[AGENTS.md](AGENTS.md)**.

---

## How to Install Prebuilt `wsq.dylib` in MLX-Serve

### Step 1 — Download `wsq.dylib` Matching Your MLX-Serve Version and Verify SHA-256

**For `MLX-Serve v26.12.4` (Latest):**
```bash
curl -L -o wsq.dylib \
  https://github.com/thelogicalgate/wsq-mlx-serve/releases/download/v1.1.2-mlx-serve-26.12.4/wsq.dylib

shasum -a 256 wsq.dylib
# Expected:
# 83d1eab6065516ada4af13bf7c1cb2dc9f1e1055147dbdd8d64a5eab20ae2903  wsq.dylib
```

**For `MLX-Serve v26.12.2`:**
```bash
curl -L -o wsq.dylib \
  https://github.com/thelogicalgate/wsq-mlx-serve/releases/download/v1.1.2-mlx-serve-26.12.2/wsq.dylib

shasum -a 256 wsq.dylib
# Expected:
# 3b0612edc91ac5539ece0bb883fe0ec4e548f3b331884a02507facff8d00c730  wsq.dylib
```

*(If you downloaded `wsq.dylib` through Safari/Chrome instead of `curl`, clear the macOS Gatekeeper quarantine flag first: `xattr -d com.apple.quarantine wsq.dylib`.)*

### Step 2 — Install & Verify the Plugin

```bash
/Applications/MLX-Serve.app/Contents/MacOS/mlx-serve plugin install "$PWD/wsq.dylib" --yes
/Applications/MLX-Serve.app/Contents/MacOS/mlx-serve plugin check ~/.mlx-serve/plugins/wsq.dylib
```

You should see:
```text
wsq (quant) passes the conformance suite
```

### Step 3 — Enable Third-Party Plugins & Restart MLX-Serve

- **In the MLX-Serve macOS App:** Open **Settings → Plugins**, toggle **Enable third-party plugins** ON, and restart the app.
- **Or via Terminal:** Ensure `~/.mlx-serve/plugins.json` contains `{"enabled": true}` and restart `MLX-Serve`.

### Step 4 — Pull & Run a WSQ Model

```bash
# 16 GB–48 GB+ Macs — Swift-Qwen4 WSQ-Cal (faster thinking + calibrated accuracy)
mlx-serve run thelogicalgate/Swift-Qwen4-35B-A3B-WSQ-Cal-T1

# 128 GB Macs — Full-384 763B DeepSeek-V4.1-Flash WSQ-Cal-Mix (zero expert pruning, 0 swap)
mlx-serve run thelogicalgate/DeepSeek-V4.1-Flash-1214-Uncensored-WSQ-Cal-Mix
```

> **Performance Tips:**
> - **Qwen4 on 48 GB+ Macs:** Enable **`Keep n-gram table in memory`** (`--ple-gpu`) for **`205–245 tok/s`** decode and **`3,000–3,440 tok/s`** NAX prefill on M5 Max. Leave **KV Cache Quantization = Off** and **MTP = On (Exact)**.
> - **DeepSeek-V4.1 763B on 128 GB Macs:** Raise macOS's Metal wired limit (`sudo sysctl iogpu.wired_limit_mb=114688`) so MLX-Serve pins ~`145–165/384` hot expert rows in GPU VRAM with `0.00 MB` swap, and load DeepSeek solo (no other models resident).

---

## Understanding WSQ Tiers (`T0`, `T1`, `T2` → Bits, Qwen4 Series)

Every WSQ Qwen4 / Swift-Qwen4 / ThinkingCap pack keeps sensitive layers in high precision (**8-bit `g64`** dense attention, GDN, shared experts, `lm_head`, and native MTP draft head; exact **BF16** vision encoder, embeddings, routers, and norms; **4-bit `g32`** CPU-mmapped `ngram_table.bin`) and compresses the `120` routed MoE expert banks to one of three WSQ tiers:

| Tier | MoE Bits (`bpw`) | Dense / Attention / MTP | Effective Trunk `bpw` | Disk Size | Active RAM @ 64K* | Best For |
| :--- | :---: | :---: | :---: | ---: | ---: | :--- |
| **`WSQ-T0`** | **2.15-bit** | 8-bit (`g64`) | **3.13 bpw** | `27.4 GB` | **`15.4 GiB`** *(+0.83 w/ Vision)* | Smallest footprint — fits **16 GB–24 GB Macs**, beats MLX 2-bit in size, speed, and quality |
| **`WSQ-T1`** | **2.65-bit** | 8-bit (`g64`) | **3.59 bpw** | `29.5 GB` | **`17.4–18.7 GiB`** *(+0.83 w/ Vision)* | Best all-around balance — fits **24 GB Macs** with near-lossless accuracy |
| **`WSQ-T2`** | **3.15-bit** | 8-bit (`g64`) | **4.05 bpw** | `31.5 GB` | **`19.1–19.5 GiB`** *(+0.83 w/ Vision)* | Maximum quality — matches/beats MLX 8-bit (`100.1%–102.8%`) at half the RAM and faster decode |

*\*Active RAM @ 64K = measured live GPU LM weights + 64K KV cache (`--no-vision`, matching the benchmark graphics below). Loading the included BF16 vision encoder adds `0.83 GiB`; pass `--no-vision` on tight 16 GB Macs to reclaim it. DeepSeek-V4.1 uses mixed-precision **`WSQ-Cal-Mix` (`2.53 bpw` avg across all 384 experts)** rather than fixed `T0/T1/T2` tiers.*

---

## Available Models on Hugging Face

### DeepSeek-V4.1-Flash (763B) — **WSQ-Cal-Mix** (*Full-384, Zero Expert Pruning* · from [`OpenUncensored/DeepSeek-V4.1-Flash-1214-Uncensored`](https://huggingface.co/OpenUncensored/DeepSeek-V4.1-Flash-1214-Uncensored))

Requires **`wsq.dylib v1.1.0+`** (recommended **`v1.1.1`**). Preserves **all `40 × 384` routed experts** (`161.65 GiB`, `2.53 bpw` calibrated mixed precision), lossless **MXFP8** attention/shared, lossless **BF16** Vision, **3-stage DSpark**, and lossless **Engram** (`188.85 GiB`, `0 GB` VRAM) with **`0.00 MB` swap on a 128 GB Mac**:

| Model Repo | Precision | Experts / Disk | Official 763B Code KLD | Overall 40L KLD (9,198 tok) | `v1.1.1` Prefill (19K) | `v1.1.1` Decode |
| :--- | :--- | :--- | :---: | :---: | ---: | ---: |
| [`thelogicalgate/DeepSeek-V4.1-Flash-1214-Uncensored-WSQ-Cal-Mix`](https://huggingface.co/thelogicalgate/DeepSeek-V4.1-Flash-1214-Uncensored-WSQ-Cal-Mix) | `WSQ-Cal-Mix` (`2.53 bpw`) | `384/384` (`161.7 GiB` MoE · `~369 GiB` total) | **`0.0567`** (`93.31%` Top-1) | **`0.1174`** (`0.0037` med · `91.23%` Top-1) | **`1,223 tok/s`** | **`25–31 tok/s`** (`123 ms/rd`) |

### Swift-Qwen4-35B-A3B **WSQ-Cal** ([HF Collection](https://huggingface.co/collections/thelogicalgate/swift-qwen4-35b-a3b-wsq-cal-6b1f6eea9ee03ab1882b6989) · *Recommended 35B* · from [`ukisai/Swift-Qwen4-35B-A3B`](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B))

| Model Repo | Tier (`MoE` / `Eff`) | Disk | Active RAM @ 64K* | 40-Layer Mean KL ↓ | Prose / Code PPL | Live Verify |
| :--- | :--- | ---: | ---: | :--- | :---: | ---: |
| [`thelogicalgate/Swift-Qwen4-35B-A3B-WSQ-Cal-T2`](https://huggingface.co/thelogicalgate/Swift-Qwen4-35B-A3B-WSQ-Cal-T2) | `T2` (`3.15b` / `4.05b`) | 31.5 GB | **19.5 GiB** | **0.067** *(−16.9% vs `0.081`)* | `8.66` / `2.15` | **218.5 t/s** |
| [`thelogicalgate/Swift-Qwen4-35B-A3B-WSQ-Cal-T1`](https://huggingface.co/thelogicalgate/Swift-Qwen4-35B-A3B-WSQ-Cal-T1) | `T1` (`2.65b` / `3.59b`) | 29.5 GB | **18.7 GiB** | **0.110** | `8.86` / `2.15` | **227.1 t/s** |
| [`thelogicalgate/Swift-Qwen4-35B-A3B-WSQ-Cal-T0`](https://huggingface.co/thelogicalgate/Swift-Qwen4-35B-A3B-WSQ-Cal-T0) | `T0` (`2.15b` / `3.13b`) | 27.4 GB | **15.4 GiB** | **0.179** | `9.24` / `2.16` | **265.5 t/s** |

### ThinkingCap-Qwen4-35B-A3B **WSQ-Cal** ([HF Collection](https://huggingface.co/collections/thelogicalgate/thinkingcap-qwen4-35b-a3b-wsq-cal-6b1f87b112c6bd26d19a443a) · from [`bottlecapai/ThinkingCap-Qwen4-35B-A3B`](https://huggingface.co/bottlecapai/ThinkingCap-Qwen4-35B-A3B))

| Model Repo | Tier (`MoE` / `Eff`) | Disk | Active RAM @ 64K* | 40-Layer Mean KL ↓ | Prose / Code PPL | Live Verify |
| :--- | :--- | ---: | ---: | :--- | :---: | ---: |
| [`thelogicalgate/ThinkingCap-Qwen4-35B-A3B-WSQ-Cal-T2`](https://huggingface.co/thelogicalgate/ThinkingCap-Qwen4-35B-A3B-WSQ-Cal-T2) | `T2` (`3.15b` / `4.05b`) | 31.5 GB | **~19.5 GiB** | **0.076** | `8.91` / `2.16` | **172.3 t/s** |
| [`thelogicalgate/ThinkingCap-Qwen4-35B-A3B-WSQ-Cal-T1`](https://huggingface.co/thelogicalgate/ThinkingCap-Qwen4-35B-A3B-WSQ-Cal-T1) | `T1` (`2.65b` / `3.59b`) | 29.5 GB | **~18.7 GiB** | **0.118** | `9.17` / `2.17` | **163.2 t/s** |
| [`thelogicalgate/ThinkingCap-Qwen4-35B-A3B-WSQ-Cal-T0`](https://huggingface.co/thelogicalgate/ThinkingCap-Qwen4-35B-A3B-WSQ-Cal-T0) | `T0` (`2.15b` / `3.13b`) | 27.4 GB | **~15.4 GiB** | **0.199** | `9.61` / `2.15` | **160.6 t/s** |

### Qwen4-35B-A3B **WSQ-Cal** ([HF Collection](https://huggingface.co/collections/thelogicalgate/qwen4-35b-a3b-wsq-cal-6b1f3c73f5980c9eeda4cd46) · *Lowest KL & #1 Overall Score* · from [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B))

| Model Repo | Tier (`MoE` / `Eff`) | Disk | Active RAM @ 64K* | Mean KL ↓ | Quality Retained (vs MLX 8-bit) | 16K Prefill |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| [`thelogicalgate/Qwen4-35B-A3B-WSQ-Cal-T2`](https://huggingface.co/thelogicalgate/Qwen4-35B-A3B-WSQ-Cal-T2) | `T2` (`3.15b` / `4.05b`) | 31.5 GB | **19.5 GiB** | **0.071** *(−23%)* | **102.8%** (`+2.6 pp`, #1 overall) | **2,896 t/s** |
| [`thelogicalgate/Qwen4-35B-A3B-WSQ-Cal-T1`](https://huggingface.co/thelogicalgate/Qwen4-35B-A3B-WSQ-Cal-T1) | `T1` (`2.65b` / `3.59b`) | 29.4 GB | **16.9 GiB** | **0.119** *(−18%)* | **101.4%** (`+1.3 pp`) | **2,831 t/s** |
| [`thelogicalgate/Qwen4-35B-A3B-WSQ-Cal-T0`](https://huggingface.co/thelogicalgate/Qwen4-35B-A3B-WSQ-Cal-T0) | `T0` (`2.15b` / `3.13b`) | 27.4 GB | **15.5 GiB** | **0.197** *(−13%)* | **100.5%** (`+0.5 pp`) | **2,732 t/s** |

### Data-Free WSQ Collections
- **Swift-Qwen4-35B-A3B WSQ:** [`T2`](https://huggingface.co/thelogicalgate/Swift-Qwen4-35B-A3B-WSQ-T2) · [`T1`](https://huggingface.co/thelogicalgate/Swift-Qwen4-35B-A3B-WSQ-T1) · [`T0`](https://huggingface.co/thelogicalgate/Swift-Qwen4-35B-A3B-WSQ-T0) ([Collection](https://huggingface.co/collections/thelogicalgate/swift-qwen4-35b-a3b-wsq-6b1ddb44badee1f41629cb20))
- **Qwen4-35B-A3B WSQ:** [`T2`](https://huggingface.co/thelogicalgate/Qwen4-35B-A3B-WSQ-T2) · [`T1`](https://huggingface.co/thelogicalgate/Qwen4-35B-A3B-WSQ-T1) · [`T0`](https://huggingface.co/thelogicalgate/Qwen4-35B-A3B-WSQ-T0) ([Collection](https://huggingface.co/collections/thelogicalgate/qwen4-35b-a3b-wsq-6b1de5878764a3cd46683b9f))
- **ThinkingCap-Qwen4-35B-A3B WSQ:** [`T2`](https://huggingface.co/thelogicalgate/ThinkingCap-Qwen4-35B-A3B-WSQ-T2) · [`T1`](https://huggingface.co/thelogicalgate/ThinkingCap-Qwen4-35B-A3B-WSQ-T1) · [`T0`](https://huggingface.co/thelogicalgate/ThinkingCap-Qwen4-35B-A3B-WSQ-T0) ([Collection](https://huggingface.co/collections/thelogicalgate/thinkingcap-qwen4-35b-a3b-wsq-6b1ee2e3d06e23bd2afe3c01))

---

## Live Measured Benchmarks (Apple M5 Max 40-GPU, 128 GB)

### DeepSeek-V4.1-Flash (763B Full-384) — WSQ-Cal-Mix & `wsq.dylib v1.1.1`
![DeepSeek-V4.1-Flash 763B WSQ-Cal-Mix Benchmark](assets/benchmark_dsv41_wsq_cal_mix.png)

### Qwen4-35B-A3B — WSQ & WSQ-Cal vs oQh / oQ4e
![Qwen4-35B-A3B WSQ & WSQ-Cal vs oQh / oQ4e](assets/wsq_cal_vs_oqh_qwen4.png)

### Swift-Qwen4-35B-A3B
![Swift-Qwen4-35B-A3B WSQ Benchmark](assets/wsq_report_swift_qwen4_35b_a3b.png)

### Qwen4-35B-A3B
![Qwen4-35B-A3B WSQ Benchmark](assets/wsq_report_qwen4_35b_a3b.png)

---

## Troubleshooting

- **`[qwen4] wsq: 0 trunk linears on the quant plugin` or `weight prefix: ... — using the checkpoint's` in logs:** Both lines are **100% normal and expected**. Dense trunk projections stay native 8-bit MLX for accuracy; only the 120 MoE expert banks bind automatically to `wsq.dylib`.
- **`mlx-serve plugin check wsq.dylib --model <dir>` says `it does not claim the pack`:** Run `mlx-serve plugin check ~/.mlx-serve/plugins/wsq.dylib` **without `--model`** (and pass an absolute path, as macOS hardened runtime rejects relative `dlopen` paths).
- **`MLX-Serve` refuses to load `wsq.dylib` after an app update:** MLX-Serve checks the plugin's `mlx.version` ABI pin on startup. Download the matching release tag or rebuild directly from this repo against the updated `mlx-serve-plugin-kit`.
- **`gather_mm` shape mismatch error on load:** Confirm `~/.mlx-serve/plugins.json` has `{"enabled": true}`, confirm `wsq.dylib` matches your `mlx-serve --version`, and run via `MLX-Serve.app` or `mlx-serve --serve`.
- **Long TTFT / timeouts in Hermes or coding agents (especially on DeepSeek-V4.1 single-slot KV resume):** On architectures where MLX-Serve uses a single-slot KV prefix cache (`deepseek_v41`, `max-concurrent=1`), **any** side request to `127.0.0.1:8000` (e.g., Hermes's auto-title JSON call or concurrent `background_review` skill/memory fork) wipes the live session's KV cache and forces a full cold re-prefill on every turn. In `~/.hermes/config.yaml`, set `auxiliary.title_generation.model_upgrade_enabled: false` and `auxiliary.background_review.enabled: false` (or route them to a separate provider off your local MLX-Serve endpoint), and raise `request_timeout_seconds` / `stale_timeout_seconds` (e.g. `900`) on large streamed models. Also unload other models before loading streamed packs so the GPU expert cache claims full VRAM at load time.
