// Copyright (c) 2026 thelogicalgate. Patent Pending. Licensed strictly for inference under the WSQ Reference Decoder License (LICENSE / PATENTS.md); no license to reverse engineer, port, or build encoders/quantizers (human or AI-assisted).

const std = @import("std");
const kit = @import("mlx_serve");
const abi = kit.abi.quant;
const sdk = kit.sdk;
const mlx = kit.mlx;
const kernels = @import("kernels.zig");
const wsq_bank = @import("wsq_bank.zig");
pub const config = @import("config.zig");

pub const version = "1.1.1";

pub const plugin = sdk.Plugin{ .name = "wsq", .kind = .quant };

pub const table = abi.QuantTable{
    .name = abi.Str.of(plugin.name),
    .claims = &config.claims,
    .validate = &config.validate,
    .bill = &config.bill,
    .open = &open,
    .close = &close,
    .load_tensor = &loadTensor,
    .load_bank = &loadBank,
    .release = &release,
    .matmul = &matmul,
    .moe = &moe,
    .swiglu = &swiglu,
    .bank_rows = &bankRows,
    .open_bank = &openBank,
    .swiglu_limit_out = true,
    .exact_rows = 16,
};

const gpa = std.heap.c_allocator;

const WState = struct {
    r: mlx.mlx_array = .{},
    gp: mlx.mlx_array = .{},
    rot_p: mlx.mlx_array = .{},
    info_gemv: mlx.mlx_array = .{},
    info_deq: mlx.mlx_array = .{},
    p1_dummy: mlx.mlx_array = .{},
    moe_pr_k8_tok: mlx.mlx_array = .{},
    moe_pr_k8_pair: mlx.mlx_array = .{},
    act_info0: mlx.mlx_array = .{},
    gu_info0: mlx.mlx_array = .{},
    act_lim0: mlx.mlx_array = .{},
    red_info_k8: mlx.mlx_array = .{},
    e_vec: mlx.mlx_array = .{},
    info_bank_deq: mlx.mlx_array = .{},
    e_dim: c_int = 1,
    r_dim: c_int = 0,
    c_dim: c_int = 0,
    n_stages: u32 = 0,
    r_experts: u32 = 1,
    n0: u32 = 0,
    n1: u32 = 0,
    n2: u32 = 0,
    p1w: u32 = 0,
};

fn retain(src: abi.Array) !mlx.mlx_array {
    if (src.ctx == null) return .{};
    var dst = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(dst);
    try mlx.check(mlx.mlx_array_set(&dst, .{ .ctx = src.ctx }));
    return dst;
}

fn makeIdentityGp(nb: usize) !mlx.mlx_array {
    const buf = try gpa.alloc(u16, nb);
    defer gpa.free(buf);
    for (buf, 0..) |*v, i| v.* = @intCast(i);
    const sh = [_]c_int{@intCast(nb)};
    const arr = mlx.mlx_array_new_data(@ptrCast(buf.ptr), &sh, 1, .uint16);
    if (arr.ctx == null) return error.E4;
    return arr;
}

fn open(ctx: *abi.LoadCtx) callconv(.c) abi.Verdict {
    _ = ctx;
    kernels.ensureLuts() catch return abi.Verdict.refuse(.failed, "wsq: init failed");
    return .ok;
}

fn close(ctx: *abi.LoadCtx) callconv(.c) void {
    _ = ctx;
}

fn loadCommon(ctx: *const abi.LoadCtx, name: abi.Str, is_bank: bool, out: *abi.Weight) !bool {
    var kb: [384]u8 = undefined;
    const base = name.slice();
    const p0_raw = ctx.source.tensor(try std.fmt.bufPrint(&kb, "{s}.p0", .{base}));
    if (p0_raw.ctx == null) return false;

    const s_raw = ctx.source.tensor(try std.fmt.bufPrint(&kb, "{s}.s", .{base}));
    const cs_raw = ctx.source.tensor(try std.fmt.bufPrint(&kb, "{s}.cs", .{base}));
    if (s_raw.ctx == null or cs_raw.ctx == null) return error.E5;

    const p1_raw = ctx.source.tensor(try std.fmt.bufPrint(&kb, "{s}.p1", .{base}));
    const r_raw = ctx.source.tensor(try std.fmt.bufPrint(&kb, "{s}.r", .{base}));
    const tm_raw = ctx.source.tensor(try std.fmt.bufPrint(&kb, "{s}.tm", .{base}));
    const gp_raw = ctx.source.tensor(try std.fmt.bufPrint(&kb, "{s}.gp", .{base}));

    const p0 = try retain(p0_raw);
    errdefer _ = mlx.mlx_array_free(p0);
    const sc = try retain(s_raw);
    errdefer _ = mlx.mlx_array_free(sc);
    const cs = try retain(cs_raw);
    errdefer _ = mlx.mlx_array_free(cs);
    const p1 = try retain(p1_raw);
    errdefer if (p1.ctx != null) {
        _ = mlx.mlx_array_free(p1);
    };
    const r = try retain(r_raw);
    errdefer if (r.ctx != null) {
        _ = mlx.mlx_array_free(r);
    };

    const p0_sh = mlx.getShape(p0);
    const nd = p0_sh.len;
    if ((is_bank and nd != 3) or (!is_bank and nd != 2)) return error.E6;
    const e_dim: c_int = if (is_bank) p0_sh[0] else 1;
    const r_dim: c_int = p0_sh[nd - 2];
    const nw: c_int = p0_sh[nd - 1];
    const c_dim: c_int = nw * 16;
    if (@rem(c_dim, 128) != 0) return error.E6;
    const nb: usize = @intCast(@divExact(c_dim, 128));

    var n_stages: u32 = 0;
    var r_experts: u32 = 1;
    if (r.ctx != null) {
        const r_sh = mlx.getShape(r);
        if (is_bank) {
            if (r_sh.len == 4) {
                r_experts = @intCast(r_sh[0]);
                n_stages = @intCast(r_sh[2]);
            } else if (r_sh.len == 3) {
                r_experts = 1;
                n_stages = @intCast(r_sh[1]);
            }
        } else if (r_sh.len == 3) {
            n_stages = @intCast(r_sh[1]);
        }
    }

    var tier: u8 = 0;
    var n0: u32 = @intCast(nb);
    var n1: u32 = 0;
    var n2: u32 = 0;
    var p1w: u32 = 0;

    if (tm_raw.ctx != null) {
        tier = 5;
        const tm_arr = try retain(tm_raw);
        defer _ = mlx.mlx_array_free(tm_arr);
        try mlx.check(mlx.mlx_array_eval(tm_arr));
        const ptr = mlx.mlx_array_data_uint32(tm_arr) orelse return error.E7;
        n0 = ptr[0];
        n1 = ptr[1];
        n2 = ptr[2];
        if (p1.ctx != null) {
            const p1_sh = mlx.getShape(p1);
            p1w = @intCast(p1_sh[p1_sh.len - 1]);
        }
    } else if (p1.ctx != null) {
        const p1_sh = mlx.getShape(p1);
        const w1 = p1_sh[p1_sh.len - 1];
        if (w1 == @divExact(c_dim, 64)) {
            tier = 1;
        } else if (w1 == @divExact(c_dim, 32)) {
            tier = 2;
        } else {
            return error.E8;
        }
    }

    const gp = if (!is_bank) (if (gp_raw.ctx != null) try retain(gp_raw) else try makeIdentityGp(nb)) else mlx.mlx_array{};
    errdefer if (gp.ctx != null) {
        _ = mlx.mlx_array_free(gp);
    };

    const r_final = if (r.ctx != null) r else kernels.dummyI16();
    errdefer if (r.ctx == null and r_final.ctx != null) {
        _ = mlx.mlx_array_free(r_final);
    };
    const p1_dummy = if (p1.ctx == null) kernels.u32Vec(&.{0}) else mlx.mlx_array{};
    errdefer if (p1_dummy.ctx != null) {
        _ = mlx.mlx_array_free(p1_dummy);
    };
    const rot_p = kernels.u32Vec(&.{ @intCast(c_dim), n_stages, 1 });
    errdefer _ = mlx.mlx_array_free(rot_p);
    const info_gemv = if (tier == 5)
        kernels.u32Vec(&.{ @intCast(r_dim), @intCast(c_dim), 4, n0, n1, n2, p1w })
    else
        kernels.u32Vec(&.{ @intCast(r_dim), @intCast(c_dim), 4 });
    errdefer _ = mlx.mlx_array_free(info_gemv);
    const info_deq = if (tier == 5)
        kernels.u32Vec(&.{ @intCast(r_dim), @intCast(c_dim), 4, n0, n1, n2, p1w })
    else
        kernels.u32Vec(&.{ @intCast(r_dim), @intCast(c_dim) });
    errdefer _ = mlx.mlx_array_free(info_deq);

    const moe_pr_k8_tok = if (is_bank) kernels.u32Vec(&.{ @intCast(c_dim), n_stages, 1, 8, r_experts, 0 }) else mlx.mlx_array{};
    errdefer if (moe_pr_k8_tok.ctx != null) {
        _ = mlx.mlx_array_free(moe_pr_k8_tok);
    };
    const moe_pr_k8_pair = if (is_bank) kernels.u32Vec(&.{ @intCast(c_dim), n_stages, 1, 8, r_experts, 1 }) else mlx.mlx_array{};
    errdefer if (moe_pr_k8_pair.ctx != null) {
        _ = mlx.mlx_array_free(moe_pr_k8_pair);
    };
    const act_info0 = if (is_bank) kernels.u32Vec(&.{ @intCast(r_dim), 0 }) else mlx.mlx_array{};
    errdefer if (act_info0.ctx != null) {
        _ = mlx.mlx_array_free(act_info0);
    };
    const gu_info0 = if (is_bank) kernels.u32Vec(&.{ @intCast(r_dim), @intCast(c_dim), 0 }) else mlx.mlx_array{};
    errdefer if (gu_info0.ctx != null) {
        _ = mlx.mlx_array_free(gu_info0);
    };
    const act_lim0 = if (is_bank) kernels.f32Vec(&.{0.0}) else mlx.mlx_array{};
    errdefer if (act_lim0.ctx != null) {
        _ = mlx.mlx_array_free(act_lim0);
    };
    const red_info_k8 = if (is_bank) kernels.u32Vec(&.{ @intCast(r_dim), 8 }) else mlx.mlx_array{};
    errdefer if (red_info_k8.ctx != null) {
        _ = mlx.mlx_array_free(red_info_k8);
    };
    const e_vec = if (is_bank) kernels.u32Vec(&.{@intCast(e_dim)}) else mlx.mlx_array{};
    errdefer if (e_vec.ctx != null) {
        _ = mlx.mlx_array_free(e_vec);
    };
    const info_bank_deq = if (is_bank) kernels.u32Vec(&.{ @intCast(e_dim * r_dim), @intCast(c_dim) }) else mlx.mlx_array{};
    errdefer if (info_bank_deq.ctx != null) {
        _ = mlx.mlx_array_free(info_bank_deq);
    };

    const st = try gpa.create(WState);
    st.* = .{
        .r = r_final,
        .gp = gp,
        .rot_p = rot_p,
        .info_gemv = info_gemv,
        .info_deq = info_deq,
        .p1_dummy = p1_dummy,
        .moe_pr_k8_tok = moe_pr_k8_tok,
        .moe_pr_k8_pair = moe_pr_k8_pair,
        .act_info0 = act_info0,
        .gu_info0 = gu_info0,
        .act_lim0 = act_lim0,
        .red_info_k8 = red_info_k8,
        .e_vec = e_vec,
        .info_bank_deq = info_bank_deq,
        .e_dim = e_dim,
        .r_dim = r_dim,
        .c_dim = c_dim,
        .n_stages = n_stages,
        .r_experts = r_experts,
        .n0 = n0,
        .n1 = n1,
        .n2 = n2,
        .p1w = p1w,
    };

    out.* = .{
        .w = .{ .ctx = p0.ctx },
        .scales = .{ .ctx = sc.ctx },
        .biases = .{ .ctx = p1.ctx },
        .side = .{ .ctx = cs.ctx },
        .bits = switch (tier) {
            0 => 2,
            1 => 3,
            2 => 3,
            else => 2,
        },
        .group_size = 128,
        .layout = tier,
        .block = 128,
        .state = st,
    };
    return true;
}

fn loadTensor(ctx: *const abi.LoadCtx, name: abi.Str, in_dim: u32, out: *abi.Weight) callconv(.c) abi.Verdict {
    _ = in_dim;
    const ok = loadCommon(ctx, name, false, out) catch |e| return abi.Verdict.named(.failed, @errorName(e));
    if (!ok) return abi.Verdict.refuse(.failed, "MissingWeight");
    return .ok;
}

fn loadBank(ctx: *const abi.LoadCtx, name: abi.Str, in_dim: u32, out: *abi.Weight) callconv(.c) abi.Verdict {
    _ = in_dim;
    const ok = loadCommon(ctx, name, true, out) catch |e| return abi.Verdict.named(.failed, @errorName(e));
    if (!ok) return abi.Verdict.refuse(.failed, "MissingWeight");
    return .ok;
}

fn release(w: *abi.Weight) callconv(.c) void {
    if (w.w.ctx != null) _ = mlx.mlx_array_free(.{ .ctx = w.w.ctx });
    if (w.scales.ctx != null) _ = mlx.mlx_array_free(.{ .ctx = w.scales.ctx });
    if (w.biases.ctx != null) _ = mlx.mlx_array_free(.{ .ctx = w.biases.ctx });
    if (w.side.ctx != null) _ = mlx.mlx_array_free(.{ .ctx = w.side.ctx });
    if (w.state) |ptr| {
        const st: *WState = @ptrCast(@alignCast(ptr));
        if (st.r.ctx != null) _ = mlx.mlx_array_free(st.r);
        if (st.gp.ctx != null) _ = mlx.mlx_array_free(st.gp);
        if (st.rot_p.ctx != null) _ = mlx.mlx_array_free(st.rot_p);
        if (st.info_gemv.ctx != null) _ = mlx.mlx_array_free(st.info_gemv);
        if (st.info_deq.ctx != null) _ = mlx.mlx_array_free(st.info_deq);
        if (st.p1_dummy.ctx != null) _ = mlx.mlx_array_free(st.p1_dummy);
        if (st.moe_pr_k8_tok.ctx != null) _ = mlx.mlx_array_free(st.moe_pr_k8_tok);
        if (st.moe_pr_k8_pair.ctx != null) _ = mlx.mlx_array_free(st.moe_pr_k8_pair);
        if (st.act_info0.ctx != null) _ = mlx.mlx_array_free(st.act_info0);
        if (st.gu_info0.ctx != null) _ = mlx.mlx_array_free(st.gu_info0);
        if (st.act_lim0.ctx != null) _ = mlx.mlx_array_free(st.act_lim0);
        if (st.red_info_k8.ctx != null) _ = mlx.mlx_array_free(st.red_info_k8);
        if (st.e_vec.ctx != null) _ = mlx.mlx_array_free(st.e_vec);
        if (st.info_bank_deq.ctx != null) _ = mlx.mlx_array_free(st.info_bank_deq);
        gpa.destroy(st);
    }
    w.* = .{};
}

fn matmulImpl(w: *const abi.Weight, x_abi: abi.Array, s_abi: abi.Stream) !mlx.mlx_array {
    const st: *const WState = @ptrCast(@alignCast(w.state orelse return error.E9));
    const x: mlx.mlx_array = .{ .ctx = x_abi.ctx };
    const s: mlx.mlx_stream = .{ .ctx = s_abi.ctx };
    const x_sh = mlx.getShape(x);
    if (x_sh.len == 0 or x_sh[x_sh.len - 1] != st.c_dim) return error.E6;

    var n_rows: c_int = 1;
    for (x_sh[0 .. x_sh.len - 1]) |d| n_rows *= d;

    var x2d = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x2d);
    const sh2 = [_]c_int{ n_rows, st.c_dim };
    try mlx.check(mlx.mlx_reshape(&x2d, x, &sh2, 2, s));

    const x_rot = try kernels.applyRotCached(x2d, .{ .ctx = w.side.ctx }, st.r, st.gp, st.rot_p, n_rows, st.c_dim, s);
    defer _ = mlx.mlx_array_free(x_rot);

    const p1_use: mlx.mlx_array = if (w.biases.ctx != null) .{ .ctx = w.biases.ctx } else st.p1_dummy;
    const y2d = try kernels.denseMatmulCached(
        x_rot,
        w.layout,
        .{ .ctx = w.w.ctx },
        p1_use,
        .{ .ctx = w.scales.ctx },
        st.info_gemv,
        st.info_deq,
        n_rows,
        st.r_dim,
        st.c_dim,
        s,
    );
    if (x_sh.len == 2) return y2d;
    defer _ = mlx.mlx_array_free(y2d);

    var out_sh: [8]c_int = undefined;
    @memcpy(out_sh[0 .. x_sh.len - 1], x_sh[0 .. x_sh.len - 1]);
    out_sh[x_sh.len - 1] = st.r_dim;
    var y = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(y);
    try mlx.check(mlx.mlx_reshape(&y, y2d, &out_sh, x_sh.len, s));
    return y;
}

fn matmul(w: *const abi.Weight, x: abi.Array, s: abi.Stream, out: *abi.Array) callconv(.c) abi.Verdict {
    const y = matmulImpl(w, x, s) catch |e| return abi.Verdict.named(.failed, @errorName(e));
    out.* = .{ .ctx = y.ctx };
    return .ok;
}

fn moeImpl(bank: *const abi.Weight, x_abi: abi.Array, lhs_abi: abi.Array, rhs_abi: abi.Array, s_abi: abi.Stream) !mlx.mlx_array {
    const st: *const WState = @ptrCast(@alignCast(bank.state orelse return error.E9));
    const x: mlx.mlx_array = .{ .ctx = x_abi.ctx };
    const rhs: mlx.mlx_array = .{ .ctx = rhs_abi.ctx };
    const s: mlx.mlx_stream = .{ .ctx = s_abi.ctx };

    var x_src = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x_src);
    if (lhs_abi.ctx != null) {
        const x_sh = mlx.getShape(x);
        var x_n: c_int = 1;
        for (x_sh[0 .. x_sh.len - 1]) |d| x_n *= d;
        var xf = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(xf);
        const xfs = [_]c_int{ x_n, st.c_dim };
        try mlx.check(mlx.mlx_reshape(&xf, x, &xfs, 2, s));
        try mlx.check(mlx.mlx_take_axis(&x_src, xf, .{ .ctx = lhs_abi.ctx }, 0, s));
    } else {
        try mlx.check(mlx.mlx_array_set(&x_src, x));
    }

    const r_sh = mlx.getShape(rhs);
    var n_pairs: c_int = 1;
    for (r_sh) |d| n_pairs *= d;
    const k_top: u32 = if (r_sh.len >= 1) @intCast(r_sh[r_sh.len - 1]) else 1;

    var idx_u32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(idx_u32);
    try mlx.check(mlx.mlx_astype(&idx_u32, rhs, .uint32, s));
    var idx_flat = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(idx_flat);
    const ifs = [_]c_int{n_pairs};
    try mlx.check(mlx.mlx_reshape(&idx_flat, idx_u32, &ifs, 1, s));

    const xs = mlx.getShape(x_src);
    var x_rows: c_int = 1;
    for (xs[0 .. xs.len - 1]) |d| x_rows *= d;
    var x2d = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x2d);
    const x2s = [_]c_int{ x_rows, st.c_dim };
    try mlx.check(mlx.mlx_reshape(&x2d, x_src, &x2s, 2, s));

    const per_pair = (x_rows == n_pairs);
    const pr_cached = if (k_top == 8) (if (per_pair) st.moe_pr_k8_pair else st.moe_pr_k8_tok) else mlx.mlx_array{};
    const p1_use: mlx.mlx_array = if (bank.biases.ctx != null) .{ .ctx = bank.biases.ctx } else st.p1_dummy;
    const y_flat = try kernels.moeProjCached(
        x2d,
        idx_flat,
        bank.layout,
        .{ .ctx = bank.w.ctx },
        p1_use,
        .{ .ctx = bank.scales.ctx },
        .{ .ctx = bank.side.ctx },
        st.r,
        st.info_gemv,
        st.info_bank_deq,
        pr_cached,
        .{},
        .{},
        .{},
        n_pairs,
        k_top,
        st.e_dim,
        st.r_dim,
        st.c_dim,
        st.n_stages,
        st.r_experts,
        per_pair,
        false,
        true,
        s,
    );
    defer _ = mlx.mlx_array_free(y_flat);

    var out_sh: [8]c_int = undefined;
    @memcpy(out_sh[0..r_sh.len], r_sh);
    out_sh[r_sh.len] = st.r_dim;
    var y = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(y);
    try mlx.check(mlx.mlx_reshape(&y, y_flat, &out_sh, r_sh.len + 1, s));
    return y;
}

fn moe(bank: *const abi.Weight, x: abi.Array, lhs: abi.Array, rhs: abi.Array, sorted: bool, s: abi.Stream, out: *abi.Array) callconv(.c) abi.Verdict {
    _ = sorted;
    const y = moeImpl(bank, x, lhs, rhs, s) catch |e| return abi.Verdict.named(.failed, @errorName(e));
    out.* = .{ .ctx = y.ctx };
    return .ok;
}

fn swigluImpl(
    gate_w: *const abi.Weight,
    up_w: *const abi.Weight,
    down_w: *const abi.Weight,
    x_abi: abi.Array,
    inds_abi: abi.Array,
    scores_abi: abi.Array,
    opts: *const abi.Swiglu,
    s_abi: abi.Stream,
) !mlx.mlx_array {
    if (inds_abi.ctx == null) return error.E3;
    const g_st: *const WState = @ptrCast(@alignCast(gate_w.state orelse return error.E9));
    const u_st: *const WState = @ptrCast(@alignCast(up_w.state orelse return error.E9));
    const d_st: *const WState = @ptrCast(@alignCast(down_w.state orelse return error.E9));
    const s: mlx.mlx_stream = .{ .ctx = s_abi.ctx };
    const x: mlx.mlx_array = .{ .ctx = x_abi.ctx };
    const inds: mlx.mlx_array = .{ .ctx = inds_abi.ctx };
    const scores: mlx.mlx_array = .{ .ctx = scores_abi.ctx };

    const r_sh = mlx.getShape(inds);
    var n_pairs: c_int = 1;
    for (r_sh) |d| n_pairs *= d;
    const k_top: u32 = if (r_sh.len >= 1) @intCast(r_sh[r_sh.len - 1]) else 1;
    const n_tok: c_int = @divExact(n_pairs, @as(c_int, @intCast(k_top)));

    // Cast & flatten inds ONCE for all 3 banks (gate, up, down)
    var idx_u32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(idx_u32);
    try mlx.check(mlx.mlx_astype(&idx_u32, inds, .uint32, s));
    var idx_flat = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(idx_flat);
    const ifs = [_]c_int{n_pairs};
    try mlx.check(mlx.mlx_reshape(&idx_flat, idx_u32, &ifs, 1, s));

    const xs = mlx.getShape(x);
    var x_rows: c_int = 1;
    for (xs[0 .. xs.len - 1]) |d| x_rows *= d;
    var x2d = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x2d);
    const x2s = [_]c_int{ x_rows, g_st.c_dim };
    try mlx.check(mlx.mlx_reshape(&x2d, x, &x2s, 2, s));
    const per_pair_in = (x_rows == n_pairs);

    const g_pr = if (k_top == 8) (if (per_pair_in) g_st.moe_pr_k8_pair else g_st.moe_pr_k8_tok) else mlx.mlx_array{};
    const u_pr = if (k_top == 8) (if (per_pair_in) u_st.moe_pr_k8_pair else u_st.moe_pr_k8_tok) else mlx.mlx_array{};
    const d_pr = if (k_top == 8) d_st.moe_pr_k8_pair else mlx.mlx_array{};
    const g_p1: mlx.mlx_array = if (gate_w.biases.ctx != null) .{ .ctx = gate_w.biases.ctx } else g_st.p1_dummy;
    const u_p1: mlx.mlx_array = if (up_w.biases.ctx != null) .{ .ctx = up_w.biases.ctx } else u_st.p1_dummy;
    const d_p1: mlx.mlx_array = if (down_w.biases.ctx != null) .{ .ctx = down_w.biases.ctx } else d_st.p1_dummy;

    const lim_out: f32 = if (opts.size >= @offsetOf(abi.Swiglu, "limit_out") + @sizeOf(f32)) opts.limit_out else 0;
    const act_mode: u32 = if (lim_out > 0) 2 else if (opts.limit > 0) 1 else 0;
    const lim_val: f32 = if (lim_out > 0) lim_out else if (opts.limit > 0) @floatFromInt(opts.limit) else 0.0;

    // 4-dispatch parallel fused fast path for decode & MTP verify (K=8, n_pairs <= 256)
    if (n_pairs <= 256 and k_top == 8 and gate_w.layout == up_w.layout and gate_w.layout <= 2 and down_w.layout <= 2 and
        g_st.n_stages == u_st.n_stages and g_st.r_experts == u_st.r_experts and g_st.c_dim == u_st.c_dim and
        g_st.r_dim == u_st.r_dim and g_st.r_dim == d_st.c_dim)
    {
        var sc_flat = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(sc_flat);
        try mlx.check(mlx.mlx_reshape(&sc_flat, scores, &ifs, 1, s));

        var gi_tmp: mlx.mlx_array = .{};
        defer if (gi_tmp.ctx != null) {
            _ = mlx.mlx_array_free(gi_tmp);
        };
        var al_tmp: mlx.mlx_array = .{};
        defer if (al_tmp.ctx != null) {
            _ = mlx.mlx_array_free(al_tmp);
        };
        const gu_info = if (act_mode == 0) g_st.gu_info0 else blk: {
            gi_tmp = kernels.u32Vec(&.{ @intCast(g_st.r_dim), @intCast(g_st.c_dim), act_mode });
            break :blk gi_tmp;
        };
        const act_lim = if (act_mode == 0) g_st.act_lim0 else blk: {
            al_tmp = kernels.f32Vec(&.{lim_val});
            break :blk al_tmp;
        };

        const y_flat = if (n_pairs >= 32 and g_st.e_dim <= 256)
            try kernels.moeSwigluGrouped4(
                x2d, idx_flat, sc_flat, g_st.e_vec,
                gate_w.layout, .{ .ctx = gate_w.w.ctx }, g_p1, .{ .ctx = gate_w.scales.ctx }, .{ .ctx = gate_w.side.ctx }, g_st.r,
                .{ .ctx = up_w.w.ctx }, u_p1, .{ .ctx = up_w.scales.ctx }, .{ .ctx = up_w.side.ctx }, u_st.r,
                g_pr, gu_info, act_lim,
                down_w.layout, .{ .ctx = down_w.w.ctx }, d_p1, .{ .ctx = down_w.scales.ctx }, .{ .ctx = down_w.side.ctx }, d_st.r,
                d_pr, d_st.info_deq, d_st.red_info_k8,
                n_tok, n_pairs, g_st.r_dim, g_st.c_dim, d_st.r_dim, d_st.c_dim, s,
            )
        else
            try kernels.moeSwigluParFused(
                x2d, idx_flat, sc_flat,
                gate_w.layout, .{ .ctx = gate_w.w.ctx }, g_p1, .{ .ctx = gate_w.scales.ctx }, .{ .ctx = gate_w.side.ctx }, g_st.r,
                .{ .ctx = up_w.w.ctx }, u_p1, .{ .ctx = up_w.scales.ctx }, .{ .ctx = up_w.side.ctx }, u_st.r,
                g_pr, gu_info, act_lim,
                down_w.layout, .{ .ctx = down_w.w.ctx }, d_p1, .{ .ctx = down_w.scales.ctx }, .{ .ctx = down_w.side.ctx }, d_st.r,
                d_pr, d_st.info_deq,
                n_tok, n_pairs, g_st.r_dim, g_st.c_dim, d_st.r_dim, d_st.c_dim, s,
            );
        defer _ = mlx.mlx_array_free(y_flat);

        const out_nd = r_sh.len;
        var out_sh: [8]c_int = undefined;
        if (out_nd > 1) @memcpy(out_sh[0 .. out_nd - 1], r_sh[0 .. out_nd - 1]);
        out_sh[out_nd - 1] = d_st.r_dim;
        var y = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(y);
        try mlx.check(mlx.mlx_reshape(&y, y_flat, &out_sh, out_nd, s));
        return y;
    }

    // Pre-sort expert indices ONCE for all 3 banks (gate, up, down) when using M5 NAX gather_mm prefill!
    var order_arr = mlx.mlx_array{};
    defer if (order_arr.ctx != null) {
        _ = mlx.mlx_array_free(order_arr);
    };
    var inv_arr = mlx.mlx_array{};
    defer if (inv_arr.ctx != null) {
        _ = mlx.mlx_array_free(inv_arr);
    };
    var idx_s_arr = mlx.mlx_array{};
    defer if (idx_s_arr.ctx != null) {
        _ = mlx.mlx_array_free(idx_s_arr);
    };
    const g_bytes: u64 = @as(u64, @intCast(g_st.e_dim)) * @as(u64, @intCast(g_st.r_dim)) * @as(u64, @intCast(g_st.c_dim)) * 2;
    const u_bytes: u64 = @as(u64, @intCast(u_st.e_dim)) * @as(u64, @intCast(u_st.r_dim)) * @as(u64, @intCast(u_st.c_dim)) * 2;
    const d_bytes: u64 = @as(u64, @intCast(d_st.e_dim)) * @as(u64, @intCast(d_st.r_dim)) * @as(u64, @intCast(d_st.c_dim)) * 2;
    const sorted_pipe = (n_pairs > 256 and g_bytes <= 1536 * 1024 * 1024 and u_bytes <= 1536 * 1024 * 1024 and d_bytes <= 1536 * 1024 * 1024);

    if (n_pairs > 256) {
        order_arr = mlx.mlx_array_new();
        inv_arr = mlx.mlx_array_new();
        idx_s_arr = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_argsort_axis(&order_arr, idx_flat, 0, s));
        try mlx.check(mlx.mlx_argsort_axis(&inv_arr, order_arr, 0, s));
        try mlx.check(mlx.mlx_take_axis(&idx_s_arr, idx_flat, order_arr, 0, s));
    }

    const x_dt = mlx.mlx_array_dtype(x2d);
    const use_nax_f = (n_pairs > 256 and (x_dt == .bfloat16 or x_dt == .float16) and kernels.naxSupported(s) and
        g_st.e_dim <= 256 and g_st.e_dim == u_st.e_dim and g_st.e_dim == d_st.e_dim and
        gate_w.layout <= 2 and up_w.layout <= 2 and down_w.layout <= 2);

    var sc_flat = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sc_flat);
    try mlx.check(mlx.mlx_reshape(&sc_flat, scores, &ifs, 1, s));

    var ai_tmp: mlx.mlx_array = .{};
    defer if (ai_tmp.ctx != null) {
        _ = mlx.mlx_array_free(ai_tmp);
    };
    var al_tmp: mlx.mlx_array = .{};
    defer if (al_tmp.ctx != null) {
        _ = mlx.mlx_array_free(al_tmp);
    };
    const act_info = if (act_mode == 0) g_st.act_info0 else blk: {
        ai_tmp = kernels.u32Vec(&.{ @intCast(g_st.r_dim), act_mode });
        break :blk ai_tmp;
    };
    const act_lim = if (act_mode == 0) g_st.act_lim0 else blk: {
        al_tmp = kernels.f32Vec(&.{lim_val});
        break :blk al_tmp;
    };
    var ri_tmp: mlx.mlx_array = .{};
    defer if (ri_tmp.ctx != null) {
        _ = mlx.mlx_array_free(ri_tmp);
    };
    const red_info = if (k_top == 8) d_st.red_info_k8 else blk: {
        ri_tmp = kernels.u32Vec(&.{ @intCast(d_st.r_dim), k_top });
        break :blk ri_tmp;
    };

    const y_flat = if (use_nax_f) blk: {
        const tl = try kernels.emitNaxTiles(idx_s_arr, g_st.e_dim, n_pairs, 32, s);
        defer _ = mlx.mlx_array_free(tl[0]);
        defer _ = mlx.mlx_array_free(tl[1]);

        const g_flat = try kernels.moeProjNaxF(
            x2d, idx_flat, order_arr, tl[0], tl[1], gate_w.layout, .{ .ctx = gate_w.w.ctx }, g_p1, .{ .ctx = gate_w.scales.ctx }, .{ .ctx = gate_w.side.ctx },
            g_st.r, g_st.info_deq, g_pr, n_pairs, k_top, g_st.e_dim, g_st.r_dim, g_st.c_dim, g_st.n_stages, g_st.r_experts, per_pair_in, false, s,
        );
        defer _ = mlx.mlx_array_free(g_flat);

        const u_flat = try kernels.moeProjNaxF(
            x2d, idx_flat, order_arr, tl[0], tl[1], up_w.layout, .{ .ctx = up_w.w.ctx }, u_p1, .{ .ctx = up_w.scales.ctx }, .{ .ctx = up_w.side.ctx },
            u_st.r, u_st.info_deq, u_pr, n_pairs, k_top, u_st.e_dim, u_st.r_dim, u_st.c_dim, u_st.n_stages, u_st.r_experts, per_pair_in, false, s,
        );
        defer _ = mlx.mlx_array_free(u_flat);

        const act_flat = try kernels.swigluAct(g_flat, u_flat, n_pairs, g_st.r_dim, act_info, act_lim, s);
        defer _ = mlx.mlx_array_free(act_flat);

        const d_sorted = try kernels.moeProjNaxF(
            act_flat, idx_s_arr, order_arr, tl[0], tl[1], down_w.layout, .{ .ctx = down_w.w.ctx }, d_p1, .{ .ctx = down_w.scales.ctx }, .{ .ctx = down_w.side.ctx },
            d_st.r, d_st.info_deq, d_pr, n_pairs, k_top, d_st.e_dim, d_st.r_dim, d_st.c_dim, d_st.n_stages, d_st.r_experts, true, true, s,
        );
        defer _ = mlx.mlx_array_free(d_sorted);

        break :blk try kernels.moeReduceInv(d_sorted, inv_arr, sc_flat, n_tok, d_st.r_dim, red_info, s);
    } else blk: {
        const g_flat = try kernels.moeProjCached(
            x2d, idx_flat, gate_w.layout, .{ .ctx = gate_w.w.ctx }, g_p1, .{ .ctx = gate_w.scales.ctx }, .{ .ctx = gate_w.side.ctx },
            g_st.r, g_st.info_gemv, g_st.info_bank_deq, g_pr, order_arr, inv_arr, idx_s_arr, n_pairs, k_top, g_st.e_dim, g_st.r_dim, g_st.c_dim, g_st.n_stages, g_st.r_experts, per_pair_in, false, !sorted_pipe, s,
        );
        defer _ = mlx.mlx_array_free(g_flat);

        const u_flat = try kernels.moeProjCached(
            x2d, idx_flat, up_w.layout, .{ .ctx = up_w.w.ctx }, u_p1, .{ .ctx = up_w.scales.ctx }, .{ .ctx = up_w.side.ctx },
            u_st.r, u_st.info_gemv, u_st.info_bank_deq, u_pr, order_arr, inv_arr, idx_s_arr, n_pairs, k_top, u_st.e_dim, u_st.r_dim, u_st.c_dim, u_st.n_stages, u_st.r_experts, per_pair_in, false, !sorted_pipe, s,
        );
        defer _ = mlx.mlx_array_free(u_flat);

        const act_flat = try kernels.swigluAct(g_flat, u_flat, n_pairs, g_st.r_dim, act_info, act_lim, s);
        defer _ = mlx.mlx_array_free(act_flat);

        const d_flat = try kernels.moeProjCached(
            act_flat, idx_flat, down_w.layout, .{ .ctx = down_w.w.ctx }, d_p1, .{ .ctx = down_w.scales.ctx }, .{ .ctx = down_w.side.ctx },
            d_st.r, d_st.info_gemv, d_st.info_bank_deq, d_pr, order_arr, inv_arr, idx_s_arr, n_pairs, k_top, d_st.e_dim, d_st.r_dim, d_st.c_dim, d_st.n_stages, d_st.r_experts, true, sorted_pipe, !sorted_pipe, s,
        );
        defer _ = mlx.mlx_array_free(d_flat);

        break :blk if (sorted_pipe)
            try kernels.moeReduceInv(d_flat, inv_arr, sc_flat, n_tok, d_st.r_dim, red_info, s)
        else
            try kernels.moeReduce(d_flat, sc_flat, n_tok, d_st.r_dim, red_info, s);
    };
    defer _ = mlx.mlx_array_free(y_flat);

    // Output shape matches inds shape without last K axis, plus d_st.r_dim
    const out_nd = r_sh.len;
    var out_sh: [8]c_int = undefined;
    if (out_nd > 1) @memcpy(out_sh[0 .. out_nd - 1], r_sh[0 .. out_nd - 1]);
    out_sh[out_nd - 1] = d_st.r_dim;
    var y = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(y);
    try mlx.check(mlx.mlx_reshape(&y, y_flat, &out_sh, out_nd, s));
    return y;
}

fn swiglu(
    gate_w: *const abi.Weight,
    up_w: *const abi.Weight,
    down_w: *const abi.Weight,
    x: abi.Array,
    inds: abi.Array,
    scores: abi.Array,
    opts: *const abi.Swiglu,
    s: abi.Stream,
    out: *abi.Array,
) callconv(.c) abi.Verdict {
    if (inds.ctx == null) return abi.Verdict.refuse(.unsupported, "wsq: unsupported");
    const y = swigluImpl(gate_w, up_w, down_w, x, inds, scores, opts, s) catch |e| return abi.Verdict.named(.failed, @errorName(e));
    out.* = .{ .ctx = y.ctx };
    return .ok;
}

fn bankRefusal(e: anyerror) abi.Verdict {
    return if (e == error.StreamedRowsDoNotFit) abi.Verdict.refuse(.too_large, "StreamedRowsDoNotFit") else abi.Verdict.named(.failed, @errorName(e));
}

fn bankRows(ctx: *const abi.LoadCtx, geo: *const abi.BankGeometry, budget: abi.BankBudget, out: *abi.BankRows) callconv(.c) abi.Verdict {
    const b = wsq_bank.billOf(gpa, ctx.model_dir.slice(), geo, budget) catch |e| return bankRefusal(e);
    out.* = .{ .prompt = b.prompt_rows, .decode = b.decode_rows, .row_bytes = b.row_bytes };
    return .ok;
}

fn openBank(ctx: *const abi.LoadCtx, geo: *const abi.BankGeometry, budget: abi.BankBudget, out: *abi.Bank) callconv(.c) abi.Verdict {
    const sqrt_sp = std.mem.indexOf(u8, ctx.config_json.slice(), "\"sqrtsoftplus\"") != null;
    const src = wsq_bank.Source.open(gpa, ctx.model_dir.slice(), .{ .ctx = ctx.stream.ctx }, geo, budget, sqrt_sp) catch |e| return bankRefusal(e);
    out.* = .{
        .ctx = src,
        .close = &BankCb.close,
        .about = src.about(),
        .decode_ids = @intCast(wsq_bank.S.max_route_ids),
        .rows = &BankCb.rows,
        .settle = &BankCb.settle,
        .phase = &BankCb.phase,
        .read_ahead = &BankCb.readAhead,
        .next_ahead = &BankCb.nextAhead,
        .meters = &BankCb.meters,
        .exact_rows = true,
        .rows_independent = true,
        .rows_hoist = &BankCb.rowsHoist,
    };
    return .ok;
}

const BankCb = struct {
    fn of(ctx: ?*anyopaque) *wsq_bank.Source {
        return @ptrCast(@alignCast(ctx.?));
    }
    fn close(ctx: ?*anyopaque) callconv(.c) void {
        of(ctx).deinit();
    }
    fn rows(ctx: ?*anyopaque, layer: u32, x: abi.Array, idx: abi.Array, wts: abi.Array, out: *abi.Array) callconv(.c) abi.Verdict {
        const y = of(ctx).rows(layer, .{ .ctx = x.ctx }, .{ .ctx = idx.ctx }, .{ .ctx = wts.ctx }) catch |e| return abi.Verdict.named(.failed, @errorName(e));
        out.* = .{ .ctx = y.ctx };
        return .ok;
    }
    fn rowsHoist(ctx: ?*anyopaque, layer: u32, x: abi.Array, idx: abi.Array, wts: abi.Array, hoist: abi.Array, out: *abi.Array) callconv(.c) abi.Verdict {
        const y = of(ctx).rowsHoist(layer, .{ .ctx = x.ctx }, .{ .ctx = idx.ctx }, .{ .ctx = wts.ctx }, .{ .ctx = hoist.ctx }) catch |e| return abi.Verdict.named(.failed, @errorName(e));
        out.* = .{ .ctx = y.ctx };
        return .ok;
    }
    fn settle(ctx: ?*anyopaque) callconv(.c) abi.Verdict {
        of(ctx).settle() catch |e| return abi.Verdict.named(.failed, @errorName(e));
        return .ok;
    }
    fn phase(ctx: ?*anyopaque, prompt: bool) callconv(.c) abi.Verdict {
        of(ctx).setPhase(prompt) catch |e| return abi.Verdict.named(.failed, @errorName(e));
        return .ok;
    }
    fn readAhead(ctx: ?*anyopaque, layer: u32, ids: [*]const u16, n: usize) callconv(.c) abi.Verdict {
        of(ctx).readAhead(layer, ids[0..n]) catch |e| return abi.Verdict.named(.failed, @errorName(e));
        return .ok;
    }
    fn nextAhead(ctx: ?*anyopaque, layer: u32, ids: abi.Array) callconv(.c) abi.Verdict {
        of(ctx).nextAhead(layer, .{ .ctx = ids.ctx }) catch |e| return abi.Verdict.named(.failed, @errorName(e));
        return .ok;
    }
    fn meters(ctx: ?*anyopaque, out: *abi.Str) callconv(.c) void {
        out.* = of(ctx).meters();
    }
};

pub fn conformanceFixture(a: std.mem.Allocator) !sdk.fixture.Fixture {
    _ = a;
    return .{
        .files = &.{},
        .block = "{\"mode\":\"wsq\",\"tier\":0,\"group_size\":128,\"block\":128}",
    };
}
