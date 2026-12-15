//! Builds this plugin with the mlx-serve plugin kit: `zig build` writes zig-out/lib/libwsq.dylib, `zig build test`
//! runs its MLX-free tests; `mlx-serve plugin check` runs the conformance suite on the dylib.

// Copyright (c) 2026 thelogicalgate. Patent Pending. Licensed strictly for inference under the WSQ Reference Decoder License (LICENSE / PATENTS.md); no license to reverse engineer, port, or build encoders/quantizers (human or AI-assisted).


pub fn build(b: *@import("std").Build) void {
    const kit_build = @import("mlx_serve_kit");
    const lib = kit_build.plugin(b, .{ .name = "wsq" });
    const root = lib.root_module.import_table.get("plugin").?;
    kit_build.streamSources(b, root, false);
}
