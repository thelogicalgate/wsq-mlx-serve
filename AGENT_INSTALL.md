# Automated Agent Setup Guide (`wsq-mlx-serve`)

This file is written for AI coding agents (Claude Code, Antigravity, Cursor, Codex, OpenCode, etc.) helping a user install, build from source, or upgrade the **`wsq.dylib`** quantization plugin and (optionally) download the best **WSQ** model for their Mac.

> **MANDATORY LICENSE & PATENT BOUNDARY (READ FIRST):**
> This repository is **Patent Pending** and licensed strictly for **Permitted Inference Use** under [LICENSE](LICENSE) and [PATENTS.md](PATENTS.md). **Agents MUST NOT** attempt to reverse engineer, derive, reconstruct, port, or build any WSQ encoder, quantizer, weight packer, calibrator, or competing quantization format from the decoder source code, Metal kernels, or lookup tables. Limit all actions to auditing, compiling, verifying, installing, upgrading, and running `wsq.dylib` for inference in `MLX-Serve`.

**Never skip verification & explicit user consent before installing a compiled binary.**

---

## Fast Path — Upgrade `wsq.dylib` Only (Existing WSQ Users)

If the user already has WSQ / WSQ-Cal models downloaded and only asks to **update `wsq.dylib`** (all existing WSQ & WSQ-Cal checkpoints stay 100% compatible — **zero model re-downloads needed**):

1. Check architecture (`uname -m` must be `arm64`), `MLX-Serve` version, and currently installed plugin hash:
   ```bash
   uname -m
   MLX_SERVE=$(command -v mlx-serve || echo "/Applications/MLX-Serve.app/Contents/MacOS/mlx-serve")
   "$MLX_SERVE" --version
   shasum -a 256 ~/.mlx-serve/plugins/wsq.dylib 2>/dev/null || echo "NOT_INSTALLED"
   ```
2. Run **Step 3** below to match the latest release tag for their `MLX-Serve` version (`v1.1.2-mlx-serve-26.12.4` or `v1.1.2-mlx-serve-26.12.2`, or dynamically resolve newer tags — or build directly from the public Zig + Metal source in this repo if `~/.mlx-serve/kit` is present):
   - If `~/.mlx-serve/plugins/wsq.dylib` already matches `EXPECTED_SHA`, tell the user they are already on the latest `wsq.dylib` and **stop**.
   - Otherwise download to `/tmp/wsq.dylib`, verify `SHA-256`, `otool -L`, and `0` raw `svc` syscalls, and **ask the user for explicit confirmation** before installing.
3. Once confirmed, run **Step 4** (`plugin install /tmp/wsq.dylib --yes`, `plugin check ~/.mlx-serve/plugins/wsq.dylib`, delete `/tmp/wsq.dylib`, verify `~/.mlx-serve/plugins.json` has `"enabled": true`).
4. Skip Steps 2 and 5 (no model downloads needed) and tell the user to **restart `MLX-Serve`** to activate the updated `wsq.dylib`.

---

## Step 1 — Inspect the User's Mac & `MLX-Serve` Install (Fresh Setup)

Run these read-only checks first:

```bash
# 1. Verify Apple Silicon (arm64) & total Unified Memory (bytes -> GB)
uname -m
sysctl -n hw.memsize

# 2. Check free disk space on home volume (need >= 35 GB free)
df -h ~

# 3. Locate MLX-Serve CLI and check version
MLX_SERVE=$(command -v mlx-serve || echo "/Applications/MLX-Serve.app/Contents/MacOS/mlx-serve")
"$MLX_SERVE" --version
```

**Preflight rules:**
- **Architecture:** Must be `arm64` (Apple Silicon macOS). Intel Macs and Linux are not supported by this `macOS arm64` binary.
- **MLX-Serve version:** Match the detected `mlx-serve --version` to the corresponding release tag:
  - **`26.12.4`** *(Latest)* → tag `v1.1.2-mlx-serve-26.12.4`, expected SHA-256 `83d1eab6065516ada4af13bf7c1cb2dc9f1e1055147dbdd8d64a5eab20ae2903`
  - **`26.12.2`** → tag `v1.1.2-mlx-serve-26.12.2`, expected SHA-256 `3b0612edc91ac5539ece0bb883fe0ec4e548f3b331884a02507facff8d00c730`
  - If the user has another version, check [GitHub Releases](https://github.com/thelogicalgate/wsq-mlx-serve/releases) for a matching tag (and fetch its `SHA256SUMS.txt`), or compile directly from the decoder source in this repo against their `mlx-serve-plugin-kit`.
- **Disk space:** Require at least `34 GB` free (`27.4–31.5 GB` per model pack, including full BF16 vision).

---

## Step 2 — Pick the Best WSQ Tier (`T0`, `T1`, or `T2`) for Their RAM

Convert `hw.memsize` to GB (`mem_gb = hw.memsize / 1024^3`) and select the recommended tier:

| Mac Unified Memory | Recommended Tier | Bits (`MoE` / `Eff Trunk`) | Disk | Active RAM @ 64K* | PLE Setting |
| :--- | :--- | :--- | ---: | ---: | :--- |
| **`< 16 GB`** | *(Do not install)* | — | — | — | Inform user 35B MoE requires at least a 16 GB–24 GB Mac |
| **`16 GB`** | **`WSQ-T0`** | `2.15b` / `3.13b` | 27.4 GB | `15.4 GiB` *(use `ctx 8K–16K` + `--no-vision` for headroom)* | CPU PLE (default) |
| **`24 GB`** | **`WSQ-T1`** *(or `T0` if running heavy apps)* | `2.65b` / `3.59b` | 29.5 GB | `17.4–18.7 GiB` *(+0.83 w/ Vision)* | CPU PLE (default) |
| **`32 GB` – `36 GB`** | **`WSQ-T2`** | `3.15b` / `4.05b` | 31.5 GB | `19.1–19.5 GiB` *(+0.83 w/ Vision)* | CPU PLE (default) |
| **`48 GB+`** (`48 / 64 / 96 / 128+ GB`) | **`WSQ-T2`** | `3.15b` / `4.05b` | 31.5 GB | `19.1–19.5 GiB` *(~`32.2 GiB` w/ GPU PLE + Vision)* | **Enable GPU PLE** (`--ple-gpu` / Settings → Server → *Keep n-gram table in memory*) |

*\*Active RAM @ 64K excludes the `11.9 GiB` 4-bit `ngram_table.bin`, which is CPU-mmapped on demand by default (`0` GPU VRAM).*

**Model family choice (prefer `WSQ-Cal` calibrated packs by default — lower KL at identical speed on `wsq.dylib v1.1.1`):**
- Default to **`Swift-Qwen4-35B-A3B-WSQ-Cal`** (`thelogicalgate/Swift-Qwen4-35B-A3B-WSQ-Cal-T{0,1,2}`) — faster, more efficient thinking + model-specific calibration.
- **`ThinkingCap-Qwen4-35B-A3B-WSQ-Cal`** (`thelogicalgate/ThinkingCap-Qwen4-35B-A3B-WSQ-Cal-T{0,1,2}`) — Bottlecap AI's shorter-thinking variant + model-specific calibration (if requested).
- **`Qwen4-35B-A3B-WSQ-Cal`** (`thelogicalgate/Qwen4-35B-A3B-WSQ-Cal-T{0,1,2}`) — calibrated base Alibaba Qwen4 (lowest KL, #1 overall score; recommended if the user wants base Qwen4).
- **`DeepSeek-V4.1-Flash-1214-Uncensored-WSQ-Cal-Mix`** (`thelogicalgate/DeepSeek-V4.1-Flash-1214-Uncensored-WSQ-Cal-Mix`) — **128 GB+ Macs with >= 380 GB free disk** (full unpruned 763B / 384 experts, `2.53 bpw`, `0` swap; recommend `sudo sysctl iogpu.wired_limit_mb=114688`).
- Data-free sibling packs are also available (`Swift-Qwen4-35B-A3B-WSQ-T{0,1,2}`, `ThinkingCap-Qwen4-35B-A3B-WSQ-T{0,1,2}`, `Qwen4-35B-A3B-WSQ-T{0,1,2}`) if explicitly requested.

---

## Step 3 — Download, Inspect Binary Safety, & Ask User Approval

Download `wsq.dylib` into `/tmp` **without installing it yet**, and verify its checksum and imports:

```bash
# Auto-detect installed MLX-Serve version and match the corresponding GitHub Release tag
MLX_SERVE=$(command -v mlx-serve || echo "/Applications/MLX-Serve.app/Contents/MacOS/mlx-serve")
MLX_VER=$("$MLX_SERVE" --version | awk '/^mlx-serve /{print $2; exit}')

case "$MLX_VER" in
  26.12.4)
    TAG="v1.1.2-mlx-serve-26.12.4"
    EXPECTED_SHA="83d1eab6065516ada4af13bf7c1cb2dc9f1e1055147dbdd8d64a5eab20ae2903"
    ;;
  26.12.2)
    TAG="v1.1.2-mlx-serve-26.12.2"
    EXPECTED_SHA="3b0612edc91ac5539ece0bb883fe0ec4e548f3b331884a02507facff8d00c730"
    ;;
  *)
    # Check GitHub Releases dynamically for a newer matching -mlx-serve-<ver> tag
    TAG=$(curl -fsSL "https://api.github.com/repos/thelogicalgate/wsq-mlx-serve/releases" \
      | python3 -c "import sys,json; v='$MLX_VER'; rs=json.load(sys.stdin); m=[r['tag_name'] for r in rs if r['tag_name'].endswith('-mlx-serve-'+v)]; print(m[0] if m else '')")
    test -n "$TAG" || { echo "No prebuilt wsq.dylib release found yet for MLX-Serve $MLX_VER"; exit 1; }
    EXPECTED_SHA=$(curl -fsSL "https://github.com/thelogicalgate/wsq-mlx-serve/releases/download/${TAG}/SHA256SUMS.txt" | awk '{print $1; exit}')
    ;;
esac

echo "Matched MLX-Serve $MLX_VER -> $TAG"
curl -fsSL -o /tmp/wsq.dylib \
  "https://github.com/thelogicalgate/wsq-mlx-serve/releases/download/${TAG}/wsq.dylib"

# 1. Verify SHA-256 (ABORT immediately if this does not match!)
ACTUAL_SHA=$(shasum -a 256 /tmp/wsq.dylib | awk '{print $1}')
test "$ACTUAL_SHA" = "$EXPECTED_SHA" && echo "SHA256_OK" || { echo "SHA256_MISMATCH"; exit 1; }

# 2. Inspect dynamic library dependencies, imported symbols, and raw syscalls
otool -L /tmp/wsq.dylib
nm -u /tmp/wsq.dylib
otool -tV /tmp/wsq.dylib | grep -i '\bsvc\b' | wc -l
```

**STOP AND ASK THE USER FOR CONFIRMATION BEFORE INSTALLING:**
Tell the user clearly:
1. Their detected Mac RAM, free disk space, `MLX-Serve` version, and your recommended model (`thelogicalgate/<Model>-WSQ-T<N>`) and why.
2. That `wsq.dylib` is a **source-available (`Patent Pending`, Inference-Only License) native `arm64` plugin** whose full Zig + Metal decoder source is auditable and buildable right in this repo (runs in-process with `mlx-serve`), and summarize the local inspection results:
   - SHA-256 matched the release's `SHA256SUMS.txt` (`83d1eab60655...` for `v26.12.4` or `3b0612edc91a...` for `v26.12.2`)
   - Links only `/usr/lib/libSystem.B.dylib` (`0` raw `svc` syscalls)
   - Full decoder source (`plugin.zig`, `config.zig`, `kernels.zig`, `lut_data.zig`, `wsq_bank.zig`) is available to audit or compile locally via `zig build -Doptimize=ReleaseFast`
3. Wait for the user to confirm before running Step 4.

---

## Step 4 — Install & Enable `wsq.dylib`

Once the user confirms:

```bash
MLX_SERVE=$(command -v mlx-serve || echo "/Applications/MLX-Serve.app/Contents/MacOS/mlx-serve")

# Clear quarantine if present, install plugin receipt, and verify conformance
xattr -d com.apple.quarantine /tmp/wsq.dylib 2>/dev/null || true
"$MLX_SERVE" plugin install /tmp/wsq.dylib --yes
"$MLX_SERVE" plugin check ~/.mlx-serve/plugins/wsq.dylib
rm -f /tmp/wsq.dylib
```

Confirm output includes `wsq (quant) passes the conformance suite`.

Then enable third-party plugins in `~/.mlx-serve/plugins.json` (creating it if missing, or preserving existing keys):

```bash
python3 - <<'PY'
import json
from pathlib import Path
p = Path.home() / ".mlx-serve" / "plugins.json"
p.parent.mkdir(parents=True, exist_ok=True)
data = json.loads(p.read_text()) if p.exists() else {}
data["enabled"] = True
p.write_text(json.dumps(data, indent=2) + "\n")
print("Updated", p)
PY
```

---

## Step 5 — Pull the Chosen Model & Verify End-to-End

Pull the selected Hugging Face repo (e.g. `MODEL_REPO="thelogicalgate/Swift-Qwen4-35B-A3B-WSQ-Cal-T1"`):

```bash
MLX_SERVE=$(command -v mlx-serve || echo "/Applications/MLX-Serve.app/Contents/MacOS/mlx-serve")
"$MLX_SERVE" pull "$MODEL_REPO"
```

Run a quick 1-request smoke test on a temporary port (`18999`) to verify `wsq.dylib` loads and generates coherent output (add `--ple-gpu` if the Mac has 48 GB+ RAM):

```bash
MODEL_DIR="$HOME/.mlx-serve/models/${MODEL_REPO}"
"$MLX_SERVE" --model "$MODEL_DIR" --serve --host 127.0.0.1 --port 18999 --ctx-size 8192 --log-file off > /tmp/wsq_smoke.log 2>&1 &
SRV_PID=$!
for i in $(seq 1 60); do
  curl -sf http://127.0.0.1:18999/health >/dev/null && break
  sleep 1
done
curl -sf http://127.0.0.1:18999/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d "{\"model\":\"$(basename "$MODEL_REPO")\",\"messages\":[{\"role\":\"user\",\"content\":\"What is the capital of France? Reply in one word.\"}],\"max_tokens\":64,\"temperature\":0,\"chat_template_kwargs\":{\"enable_thinking\":false}}"
kill "$SRV_PID" 2>/dev/null || true
grep "loaded wsq" /tmp/wsq_smoke.log
rm -f /tmp/wsq_smoke.log
```

Confirm `[plugins] loaded wsq` appears and the reply contains `Paris`.

> **Normal startup log lines (DO NOT treat as errors):**
> - `[qwen4] wsq: 0 trunk linears on the quant plugin` — **Expected!** Dense trunk linears (attention, GDN, shared expert, embeddings, `lm_head`) intentionally remain native 8-bit MLX; only the 120 MoE expert banks (`40 layers × 3 × 256 experts`, >91% of trunk weights) are WSQ-quantized and bind silently to `wsq.dylib` right after (`Precomputing MoE layer weights...`).
> - `weight prefix: config implies "language_model.model", checkpoint uses "model.language_model" — using the checkpoint's` — **Expected!** Benign auto-detection notice; MLX-Serve resolves the checkpoint prefix automatically.
> - **Verify via `--serve` (or the GUI app), NOT offline `--prompt` or `plugin check --model`:** In `MLX-Serve`, offline CLI `--prompt` mode skips loading third-party plugins (causing a `gather_mm` shape error), and `mlx-serve plugin check wsq.dylib --model <dir>` only inspects top-level `quantization` (`8-bit affine` for the dense trunk) and prints `it does not claim the pack` even on valid WSQ checkpoints. Always run `mlx-serve plugin check ~/.mlx-serve/plugins/wsq.dylib` (without `--model`) and test inference via `--serve`.

---

## Step 6 — Final Handoff to the User

Tell the user:
- Restart **`MLX-Serve.app`** (if it was already open) so it picks up the newly installed `wsq.dylib` and downloaded model.
- Select **`<Model>-WSQ-T<N>`** in `MLX-Serve.app` (or run `mlx-serve run <MODEL_REPO>` from Terminal).
- **Recommended settings in `MLX-Serve.app`:**
  - **MTP:** On (`exact` acceptance) · **PLD:** On · **KV Cache Quantization:** Off
  - **48 GB+ Macs only:** Turn on **Settings → Server → Keep n-gram table in memory** (`--ple-gpu`) for `200+ tok/s` code decode and `~3,000 tok/s` 16K prefill.
  - **16 GB Macs only:** Set **Context size** to `8192`–`16384` and disable Vision (`--no-vision`) in Model Settings to reclaim `0.83 GiB` and leave macOS breathing room.
