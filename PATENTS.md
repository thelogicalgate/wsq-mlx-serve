# Patent Notice (`Patent Pending`)

The **WSQ / WSQ-Cal** weight quantization format, analytical rotation transforms, symmetry-quotient cone lattice lookup-table representation, fused GPU/accelerator decoding kernels, and hybrid streamed MoE execution architecture implemented in this repository are **Patent Pending** (U.S. Provisional Patent Application(s) filed with the USPTO, priority date December 14, 2026).

## Plain-English Summary of Permissions

*(This summary is for convenience only; the binding legal terms are in [LICENSE](LICENSE).)*

### Allowed Without a Commercial License (Permitted Inference Use)
- **Audit & inspect** every line of the Zig and Metal decoder source code.
- **Compile `wsq.dylib` from source** against the official `MLX-Serve` plugin kit.
- **Install and run** `wsq.dylib` to execute inference on WSQ-formatted weights (personal, academic, research, or commercial inference via `MLX-Serve`).
- **Redistribute verbatim, unmodified copies** of the decoder source or binaries for inference, keeping `LICENSE`, `PATENTS.md`, and `THIRD_PARTY_NOTICES.txt` intact.

### NOT Permitted Without a Separate Written Commercial License
- **No encoder / quantizer patent license (human or AI-assisted):** Reverse engineering, deriving, building, shipping, hosting, or offering any WSQ encoder, quantizer, weight packer, calibration pipeline, or weight converter practicing the patented methods — whether manually or via automated tools / AI coding agents.
- **No competing ports / extracted algorithms:** Extracting the lookup tables, wire representation, or decoding kernels into competing quantization formats, commercial inference SDKs, or proprietary backends (e.g., CUDA / ROCm / Vulkan / NPU ports).
- **No sublicensing** of patent rights.

## Commercial & Enterprise Licensing
For commercial WSQ encoder access, enterprise licensing, or custom hardware backend licensing, open a discussion or reach out via **[github.com/thelogicalgate/wsq-mlx-serve](https://github.com/thelogicalgate/wsq-mlx-serve)**.
