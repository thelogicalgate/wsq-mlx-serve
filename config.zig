// Copyright (c) 2026 thelogicalgate. Patent Pending. Licensed strictly for inference under the WSQ Reference Decoder License (LICENSE / PATENTS.md); no license to reverse engineer, port, or build encoders/quantizers (human or AI-assisted).

const std = @import("std");
const abi = @import("mlx_serve").abi.quant;

pub const mode = "wsq";

pub const Block = struct {
    mode: []const u8 = "",
    quant_method: []const u8 = "",
    tier: u8 = 0,
    group_size: u32 = 128,
    block: u32 = 128,
};

pub fn parseBlock(buf: []u8, json: []const u8) ?Block {
    var fba = std.heap.FixedBufferAllocator.init(buf);
    return std.json.parseFromSliceLeaky(Block, fba.allocator(), json, .{ .ignore_unknown_fields = true }) catch null;
}

fn isWsq(b: Block) bool {
    return std.mem.eql(u8, b.mode, mode) or std.mem.eql(u8, b.quant_method, mode);
}

pub fn claims(block_json: abi.Str, config_json: abi.Str) callconv(.c) abi.Claim {
    _ = config_json;
    var buf: [4096]u8 = undefined;
    const b = parseBlock(&buf, block_json.slice()) orelse return .no;
    return if (isWsq(b)) .by_type else .no;
}

pub fn validate(block_json: abi.Str, config_json: abi.Str, dir: *const abi.PackDir) callconv(.c) abi.Verdict {
    _ = config_json;
    _ = dir;
    var buf: [4096]u8 = undefined;
    const b = parseBlock(&buf, block_json.slice()) orelse return abi.Verdict.refuse(.failed, "wsq: invalid block");
    if (!isWsq(b)) return abi.Verdict.refuse(.unsupported, "wsq: unsupported mode");
    if (b.tier != 0 and b.tier != 1 and b.tier != 2 and b.tier != 5) {
        return abi.Verdict.refuse(.unsupported, "wsq: unsupported tier");
    }
    if (b.group_size != 128) return abi.Verdict.refuse(.unsupported, "wsq: unsupported group size");
    if (b.block != 128) return abi.Verdict.refuse(.unsupported, "wsq: unsupported block");
    return .ok;
}

pub fn bill(block_json: abi.Str, model_dir: abi.Str, stored: u64) callconv(.c) u64 {
    _ = block_json;
    _ = model_dir;
    return stored + 16384;
}

const testing = std.testing;

test "wsq config claims and validates" {
    const none = abi.Str.of("{}");
    try testing.expectEqual(abi.Claim.by_type, claims(.of("{\"mode\":\"wsq\",\"tier\":0,\"group_size\":128,\"block\":128}"), none));
    try testing.expectEqual(abi.Claim.by_type, claims(.of("{\"mode\":\"wsq\",\"tier\":5}"), none));
    try testing.expectEqual(abi.Claim.no, claims(.of("{\"mode\":\"affine\"}"), none));
    try testing.expectEqual(abi.Claim.no, claims(.of("{"), none));
    const dir: abi.PackDir = undefined;
    try testing.expect(validate(.of("{\"mode\":\"wsq\",\"tier\":0,\"group_size\":128,\"block\":128}"), none, &dir).isOk());
    try testing.expect(validate(.of("{\"mode\":\"wsq\",\"tier\":1,\"group_size\":128,\"block\":128}"), none, &dir).isOk());
    try testing.expect(validate(.of("{\"mode\":\"wsq\",\"tier\":2,\"group_size\":128,\"block\":128}"), none, &dir).isOk());
    try testing.expect(validate(.of("{\"mode\":\"wsq\",\"tier\":5,\"group_size\":128,\"block\":128}"), none, &dir).isOk());
    try testing.expectEqual(abi.Verdict.Code.unsupported, validate(.of("{\"mode\":\"wsq\",\"tier\":9,\"group_size\":128,\"block\":128}"), none, &dir).code);
    try testing.expectEqual(abi.Verdict.Code.unsupported, validate(.of("{\"mode\":\"wsq\",\"tier\":0,\"group_size\":64,\"block\":128}"), none, &dir).code);
    try testing.expectEqual(@as(u64, 1016384), bill(.of("{}"), .of(""), 1000000));
}
