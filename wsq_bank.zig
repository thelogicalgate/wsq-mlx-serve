//! WSQ streamed/hybrid-cached expert bank (`experts.bin`, WSQB v1) over `kit.streamed.expert`.
//! Supports both 100%-resident packs (when budget >= n_experts rows) and hybrid GPU-LRU + async F_NOCACHE NVMe
//! streaming packs (e.g., Full-384 DeepSeek-V4.1 on 128 GB Macs) with per-layer mixed precision (T0/T1/T2).
//!
//! v1.1.1 optimizations (zero weight rebuild):
//!   - 3-bank fused decode kernels (100% of decode & DSpark verify stays in 4-dispatch fused Metal path)
//!   - Split waitGu -> GPU gate/up (mlx_async_eval) -> waitDown -> GPU down overlap + rows_hoist shared expert overlap
//!   - Decode next-layer lookahead predictor (geo.gates) + preread + demandFirst(2) + guSplit(1)
//!   - Prefill wide_depth=2 pipelined waves + resident-first wave grouping + CPU bucket-sorted NAX (cutoff >= 64)
//!   - direct_parts DMA for 4K-aligned segments in prefill + grow_fill=.unfilled + transient_release + BankPool
//!   - Zero per-token heap churn (pre-allocated scratch buffers on Source)

// Copyright (c) 2026 thelogicalgate. Patent Pending. Licensed strictly for inference under the WSQ Reference Decoder License (LICENSE / PATENTS.md); no license to reverse engineer, port, or build encoders/quantizers (human or AI-assisted).


const std = @import("std");
const kit = @import("mlx_serve");
const abi = kit.abi.quant;
const mlx = kit.mlx;
const expert = kit.streamed.expert;
const io = expert.io;
const kernels = @import("kernels.zig");

const Module = @This();

pub const n_components = 10;
pub const gu_components = 5;
pub const Records = io.Records(n_components, gu_components);
pub const per_geometry_transients = true;
pub const routed_top_k = 6;

const la_budget: u32 = 4;

pub const Component = enum(u8) {
    gu_p0 = 0,
    gu_p1 = 1,
    gu_s = 2,
    gu_cs = 3,
    gu_r = 4,
    d_p0 = 5,
    d_p1 = 6,
    d_s = 7,
    d_cs = 8,
    d_r = 9,
};

pub const Dtype = enum(u8) { U32, F16, I16 };

pub const Segment = struct {
    dtype: Dtype,
    rank: u8,
    shape: [3]u64,
    offset: u64,
    length: u64,
};

pub fn mlxDtype(d: Dtype) mlx.mlx_dtype {
    return switch (d) {
        .U32 => .uint32,
        .F16 => .float16,
        .I16 => .int16,
    };
}

pub const Layer = struct {
    segments: [n_components]Segment,
    logical_bytes: u64,
    base_offset: u64,
    record_stride: u64,
    gu_tier: u8,
    dn_tier: u8,
};

pub const BankArrays = struct {
    a: [n_components]mlx.mlx_array,
};

pub fn bankArraysOf(a: [n_components]mlx.mlx_array) BankArrays {
    return .{ .a = a };
}

pub const S = expert.stream.StreamOf(Module, false);

pub const Bank = struct {
    a: std.mem.Allocator,
    layers: []Layer,
    n_experts: u32,
    hidden: u32,
    inter: u32,
    top_k: u32,
    n_stages: u32,
    gu_shared_rot: bool,
    sidecar: io.UncachedFd,

    pub fn open(a: std.mem.Allocator, dir: []const u8, geo: *const abi.BankGeometry) !Bank {
        const path = try std.fmt.allocPrintSentinel(a, "{s}/experts.bin", .{dir}, 0);
        defer a.free(path);
        const fd = io.openUncachedFollowing(path, null) catch return error.WsqBankMissing;
        errdefer fd.close();

        if (fd.size < 4096) return error.WsqBankHeader;
        var hdr: [4096]u8 align(16) = undefined;
        if (std.c.pread(fd.fd, &hdr, hdr.len, 0) != hdr.len) return error.WsqBankHeader;

        if (!std.mem.eql(u8, hdr[0..4], "WSQB")) return error.WsqBankMagic;
        const ver = std.mem.readInt(u32, hdr[4..8], .little);
        const n_layers = std.mem.readInt(u32, hdr[8..12], .little);
        const n_experts = std.mem.readInt(u32, hdr[12..16], .little);
        const hidden = std.mem.readInt(u32, hdr[16..20], .little);
        const inter = std.mem.readInt(u32, hdr[20..24], .little);
        const top_k = std.mem.readInt(u32, hdr[24..28], .little);
        const n_stages = std.mem.readInt(u32, hdr[28..32], .little);
        const flags = std.mem.readInt(u32, hdr[32..36], .little);

        if (ver != 1 or n_layers == 0 or n_layers > 120 or n_experts == 0 or n_experts > 1024) return error.WsqBankHeader;
        if (hidden != geo.hidden or inter != geo.inter or n_experts != geo.n_experts or n_layers != geo.n_layers) return error.WsqBankGeometry;
        if (hidden % 128 != 0 or inter % 128 != 0) return error.WsqBankGeometry;
        if (36 + @as(usize, n_layers) * 32 > hdr.len) return error.WsqBankHeader;

        const layers = try a.alloc(Layer, n_layers);
        errdefer a.free(layers);

        const h64: u64 = hidden;
        const i64_d: u64 = inter;
        const nb_h = h64 / 128;
        const nb_i = i64_d / 128;
        const st64: u64 = n_stages;

        for (0..n_layers) |li| {
            const off_h = 36 + li * 32;
            const gu_tier = hdr[off_h];
            const dn_tier = hdr[off_h + 1];
            const base_offset = std.mem.readInt(u64, hdr[off_h + 8 ..][0..8], .little);
            const record_stride = std.mem.readInt(u64, hdr[off_h + 16 ..][0..8], .little);
            const logical_hdr = std.mem.readInt(u64, hdr[off_h + 24 ..][0..8], .little);
            if (gu_tier > 2 or dn_tier > 2) return error.WsqBankTier;

            var segs: [n_components]Segment = undefined;
            var cur: u64 = 0;

            // Gate/Up packed [2*inter, ...] (components 0..5)
            segs[0] = .{ .dtype = .U32, .rank = 2, .shape = .{ 2 * i64_d, h64 / 16, 0 }, .offset = cur, .length = 2 * i64_d * (h64 / 16) * 4 };
            cur += segs[0].length;
            if (gu_tier == 0) {
                segs[1] = .{ .dtype = .U32, .rank = 2, .shape = .{ 2, 1, 0 }, .offset = cur, .length = 8 };
            } else {
                const p1c = if (gu_tier == 1) h64 / 64 else h64 / 32;
                segs[1] = .{ .dtype = .U32, .rank = 2, .shape = .{ 2 * i64_d, p1c, 0 }, .offset = cur, .length = 2 * i64_d * p1c * 4 };
            }
            cur += segs[1].length;
            segs[2] = .{ .dtype = .F16, .rank = 2, .shape = .{ 2 * i64_d, nb_h, 0 }, .offset = cur, .length = 2 * i64_d * nb_h * 2 };
            cur += segs[2].length;
            segs[3] = .{ .dtype = .F16, .rank = 2, .shape = .{ 2, h64, 0 }, .offset = cur, .length = 2 * h64 * 2 };
            cur += segs[3].length;
            if (n_stages > 0) {
                segs[4] = .{ .dtype = .I16, .rank = 3, .shape = .{ 2 * nb_h, st64, 64 }, .offset = cur, .length = 2 * nb_h * st64 * 64 * 2 };
            } else {
                segs[4] = .{ .dtype = .I16, .rank = 3, .shape = .{ 2, 1, 1 }, .offset = cur, .length = 4 };
            }
            cur += segs[4].length;

            // Down [hidden, ...] (components 5..10)
            segs[5] = .{ .dtype = .U32, .rank = 2, .shape = .{ h64, i64_d / 16, 0 }, .offset = cur, .length = h64 * (i64_d / 16) * 4 };
            cur += segs[5].length;
            if (dn_tier == 0) {
                segs[6] = .{ .dtype = .U32, .rank = 2, .shape = .{ 1, 1, 0 }, .offset = cur, .length = 4 };
            } else {
                const p1c = if (dn_tier == 1) i64_d / 64 else i64_d / 32;
                segs[6] = .{ .dtype = .U32, .rank = 2, .shape = .{ h64, p1c, 0 }, .offset = cur, .length = h64 * p1c * 4 };
            }
            cur += segs[6].length;
            segs[7] = .{ .dtype = .F16, .rank = 2, .shape = .{ h64, nb_i, 0 }, .offset = cur, .length = h64 * nb_i * 2 };
            cur += segs[7].length;
            segs[8] = .{ .dtype = .F16, .rank = 1, .shape = .{ i64_d, 0, 0 }, .offset = cur, .length = i64_d * 2 };
            cur += segs[8].length;
            if (n_stages > 0) {
                segs[9] = .{ .dtype = .I16, .rank = 3, .shape = .{ nb_i, st64, 64 }, .offset = cur, .length = nb_i * st64 * 64 * 2 };
            } else {
                segs[9] = .{ .dtype = .I16, .rank = 3, .shape = .{ 1, 1, 1 }, .offset = cur, .length = 2 };
            }
            cur += segs[9].length;

            if (cur != logical_hdr or record_stride < cur) return error.WsqBankLayout;
            const end_off = base_offset + @as(u64, n_experts) * record_stride;
            if (end_off > fd.size) return error.WsqBankTruncated;

            layers[li] = .{
                .segments = segs,
                .logical_bytes = cur,
                .base_offset = base_offset,
                .record_stride = record_stride,
                .gu_tier = gu_tier,
                .dn_tier = dn_tier,
            };
        }

        return .{
            .a = a,
            .layers = layers,
            .n_experts = n_experts,
            .hidden = hidden,
            .inter = inter,
            .top_k = top_k,
            .n_stages = n_stages,
            .gu_shared_rot = (flags & 1) != 0,
            .sidecar = fd,
        };
    }

    pub fn deinit(b: *Bank) void {
        b.sidecar.close();
        b.a.free(b.layers);
    }

    pub fn recordOffset(b: *const Bank, layer: u32, e: u32) u64 {
        const l = &b.layers[layer];
        return l.base_offset + @as(u64, e) * l.record_stride;
    }

    pub fn spans(b: *const Bank, layer: u32, e: u32) struct { gu_offset: u64, down_offset: u64 } {
        const off = b.recordOffset(layer, e);
        return .{ .gu_offset = off, .down_offset = off + b.layers[layer].segments[gu_components].offset };
    }
};

pub const Bill = struct {
    prompt_rows: u32,
    decode_rows: u32,
    row_bytes: u64,
    wide_depth: u8,
    window_bytes: u64,
};

pub fn billBank(bank: *const Bank, budget: abi.BankBudget) !Bill {
    var row_bytes: u64 = 0;
    var widest_span: u64 = 0;
    var geoms: [2]?*const Layer = .{ null, null };
    for (bank.layers) |*l| {
        row_bytes += l.logical_bytes;
        widest_span = @max(widest_span, S.spanOf(l));
        for (&geoms) |*g| {
            if (g.*) |x| if (S.sameGeometry(x, l)) break;
            if (g.* == null) {
                g.* = l;
                break;
            }
        }
    }
    var window_bytes: u64 = 0;
    for (geoms) |g| if (g) |x| {
        window_bytes += @as(u64, S.max_route_ids) * x.logical_bytes;
    };
    const page: u64 = std.heap.pageSize();
    const spec_staging: u64 = if (bank.layers.len > 1 and bank.n_experts >= 8)
        @as(u64, 2 * la_budget) * io.slotBytes(widest_span, page)
    else
        0;
    const pool_staging: u64 = 4 * S.stagingBytes(bank) + spec_staging;

    // Prefer wide_depth = 2 for pipelined prefill wave overlap if budget comfortably fits 2 transient windows.
    const oh2 = 2 * window_bytes + pool_staging;
    const wide_depth: u8 = if (budget.prompt >= oh2 + row_bytes) 2 else 1;

    const prompt_overhead = @as(u64, wide_depth) * window_bytes + pool_staging;
    const decode_overhead = window_bytes + pool_staging;

    const p_raw = (budget.prompt -| prompt_overhead) / row_bytes;
    const d_raw = (budget.decode -| decode_overhead) / row_bytes;
    if (p_raw == 0) return error.StreamedRowsDoNotFit;

    const n: u64 = bank.n_experts;
    const pr: u32 = @intCast(@min(p_raw, n));
    const dr: u32 = @intCast(@min(@max(d_raw, p_raw), n));
    return .{
        .prompt_rows = pr,
        .decode_rows = dr,
        .row_bytes = row_bytes,
        .wide_depth = wide_depth,
        .window_bytes = window_bytes,
    };
}

pub fn billOf(a: std.mem.Allocator, dir: []const u8, geo: *const abi.BankGeometry, budget: abi.BankBudget) !Bill {
    var bank = try Bank.open(a, dir, geo);
    defer bank.deinit();
    return billBank(&bank, budget);
}

const GateRef = struct {
    w: mlx.mlx_array = .{},
    bias: mlx.mlx_array = .{},
    transposed: bool = false,
};

fn retainOpt(src: abi.Array) !mlx.mlx_array {
    if (src.ctx == null) return .{};
    var dst = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(dst);
    try mlx.check(mlx.mlx_array_set(&dst, .{ .ctx = src.ctx }));
    return dst;
}

fn asyncEval(arrays: []const mlx.mlx_array) !void {
    if (arrays.len == 0) return;
    const vec = mlx.mlx_vector_array_new_data(arrays.ptr, arrays.len);
    defer _ = mlx.mlx_vector_array_free(vec);
    try mlx.check(mlx.mlx_async_eval(vec));
}

pub const Source = struct {
    a: std.mem.Allocator,
    s: mlx.mlx_stream,
    bank: Bank,
    stream: *S.Stream,
    bill: Bill,
    prompt_rows: []u32,
    decode_rows: []u32,
    swiglu_limit: f32,
    limits_out: []f32,
    gates: []GateRef,
    use_lookahead: bool = false,
    sqrt_softplus: bool = false,
    in_decode: bool = false,
    dummy_f32: mlx.mlx_array,
    dummy_u32: mlx.mlx_array,
    // Pre-allocated host scratch buffers (zero per-token heap churn)
    exp_cnt: []u32,
    exp_to_wave_pos: []i16,
    ra_counts: []u32,
    ra_ranked: []u16,
    all_ids_u16: std.ArrayList(u16) = .empty,
    tok_scratch: [3]std.ArrayList(u32) = .{ .empty, .empty, .empty },
    slot_scratch: [3]std.ArrayList(u32) = .{ .empty, .empty, .empty },
    trows_scratch: [3]std.ArrayList(i32) = .{ .empty, .empty, .empty },
    twts_scratch: [3]std.ArrayList(f32) = .{ .empty, .empty, .empty },
    about_buf: [192]u8 = undefined,
    about_len: usize = 0,
    meter_buf: [320]u8 = undefined,

    pub fn open(a: std.mem.Allocator, dir: []const u8, s: mlx.mlx_stream, geo: *const abi.BankGeometry, budget: abi.BankBudget, sqrt_softplus: bool) !*Source {
        try kernels.ensureLuts();
        try expert.takeReader();
        errdefer expert.giveReader();

        var bank = try Bank.open(a, dir, geo);
        errdefer bank.deinit();

        const b = try billBank(&bank, budget);
        const self = try a.create(Source);
        errdefer a.destroy(self);

        const pr = try a.alloc(u32, bank.layers.len);
        errdefer a.free(pr);
        @memset(pr, b.prompt_rows);

        const dr = try a.alloc(u32, bank.layers.len);
        errdefer a.free(dr);
        @memset(dr, b.decode_rows);

        const lout = try a.alloc(f32, bank.layers.len);
        errdefer a.free(lout);
        for (lout, 0..) |*v, i| v.* = geo.limitOut(@intCast(i));

        // Retain trunk router gates (zero extra GPU RAM!) for decode next-layer lookahead prediction
        const gates = try a.alloc(GateRef, bank.layers.len);
        @memset(gates, .{});
        errdefer {
            for (gates) |g| {
                if (g.w.ctx != null) _ = mlx.mlx_array_free(g.w);
                if (g.bias.ctx != null) _ = mlx.mlx_array_free(g.bias);
            }
            a.free(gates);
        }
        var has_gates = false;
        if (geo.gates) |gptr| {
            for (0..bank.layers.len) |li| {
                const bg = gptr[li];
                if (bg.w.ctx == null) continue;
                const w_raw: mlx.mlx_array = .{ .ctx = bg.w.ctx };
                const sh = mlx.getShape(w_raw);
                if (sh.len != 2) continue;
                var transposed = false;
                if (sh[0] == @as(c_int, @intCast(bank.hidden)) and sh[1] == @as(c_int, @intCast(bank.n_experts))) {
                    transposed = false;
                } else if (sh[0] == @as(c_int, @intCast(bank.n_experts)) and sh[1] == @as(c_int, @intCast(bank.hidden))) {
                    transposed = true;
                } else continue;
                gates[li].w = try retainOpt(bg.w);
                gates[li].transposed = transposed;
                if (bg.bias.ctx != null) {
                    const b_raw: mlx.mlx_array = .{ .ctx = bg.bias.ctx };
                    const bsh = mlx.getShape(b_raw);
                    if (bsh.len == 1 and bsh[0] == @as(c_int, @intCast(bank.n_experts))) {
                        gates[li].bias = try retainOpt(bg.bias);
                    }
                }
                has_gates = true;
            }
        }

        const exp_cnt = try a.alloc(u32, bank.n_experts);
        errdefer a.free(exp_cnt);
        const exp_to_wave_pos = try a.alloc(i16, bank.n_experts);
        errdefer a.free(exp_to_wave_pos);
        const ra_counts = try a.alloc(u32, bank.n_experts);
        errdefer a.free(ra_counts);
        const ra_ranked = try a.alloc(u16, bank.n_experts);
        errdefer a.free(ra_ranked);

        const dummy_f32 = kernels.f32Vec(&.{0.0});
        errdefer _ = mlx.mlx_array_free(dummy_f32);
        const dummy_u32 = kernels.u32Vec(&.{0});
        errdefer _ = mlx.mlx_array_free(dummy_u32);

        const enable_la = has_gates and bank.layers.len > 1 and bank.n_experts >= 8 and b.decode_rows < bank.n_experts;
        const use_bank_pool = (b.wide_depth > 1) and
            (@as(u64, b.decode_rows -| b.prompt_rows) * b.row_bytes >= @as(u64, b.wide_depth - 1) * b.window_bytes);

        self.* = .{
            .a = a,
            .s = s,
            .bank = bank,
            .stream = undefined,
            .bill = b,
            .prompt_rows = pr,
            .decode_rows = dr,
            .swiglu_limit = geo.swiglu_limit,
            .limits_out = lout,
            .gates = gates,
            .use_lookahead = enable_la,
            .sqrt_softplus = sqrt_softplus,
            .in_decode = false,
            .dummy_f32 = dummy_f32,
            .dummy_u32 = dummy_u32,
            .exp_cnt = exp_cnt,
            .exp_to_wave_pos = exp_to_wave_pos,
            .ra_counts = ra_counts,
            .ra_ranked = ra_ranked,
        };

        const la_opt: ?S.Lookahead = if (enable_la) .{
            .k = @min(@as(u32, 8), bank.n_experts),
            .tau = std.math.inf(f32),
            .budget = la_budget,
            .base = la_budget,
            .wide = 0,
            .chunks = 4,
            .idle_busy = 0,
            .preread = true,
        } else null;

        self.stream = try S.Stream.init(a, &self.bank, .{
            .rows = self.prompt_rows,
            .max_route_ids = S.max_route_ids,
            .decode_route_ids = S.max_route_ids,
            .transient_rows = @as(u32, b.wide_depth) * S.max_route_ids,
            .wide_depth = b.wide_depth,
            .transient_release = true,
            .grow_fill = .unfilled,
            .records_per_part = 2,
            .pool = .{ .workers = 4, .tickets = 1024 },
            .direct_parts = true,
            .staging_from_bank = true,
            .lookahead = la_opt,
            .bank_pool = if (use_bank_pool) .{ .decode_rows = self.decode_rows } else null,
            .slot_memory = .{ .mlx = s },
        });
        errdefer self.stream.deinit();

        self.stream.directPartsLive(true);

        const txt = std.fmt.bufPrint(
            &self.about_buf,
            "wsq: {d}/{d} prompt / {d}/{d} decode slot rows ({d} MiB/row, w{d}{s})",
            .{ b.prompt_rows, bank.n_experts, b.decode_rows, bank.n_experts, b.row_bytes >> 20, b.wide_depth, if (enable_la) ", la4" else "" },
        ) catch "";
        self.about_len = txt.len;

        return self;
    }

    pub fn deinit(self: *Source) void {
        self.stream.deinit();
        self.bank.deinit();
        for (self.gates) |g| {
            if (g.w.ctx != null) _ = mlx.mlx_array_free(g.w);
            if (g.bias.ctx != null) _ = mlx.mlx_array_free(g.bias);
        }
        self.a.free(self.gates);
        _ = mlx.mlx_array_free(self.dummy_f32);
        _ = mlx.mlx_array_free(self.dummy_u32);
        self.a.free(self.exp_cnt);
        self.a.free(self.exp_to_wave_pos);
        self.a.free(self.ra_counts);
        self.a.free(self.ra_ranked);
        self.all_ids_u16.deinit(self.a);
        for (0..3) |bi| {
            self.tok_scratch[bi].deinit(self.a);
            self.slot_scratch[bi].deinit(self.a);
            self.trows_scratch[bi].deinit(self.a);
            self.twts_scratch[bi].deinit(self.a);
        }
        self.a.free(self.prompt_rows);
        self.a.free(self.decode_rows);
        self.a.free(self.limits_out);
        self.a.destroy(self);
        expert.giveReader();
    }

    pub fn about(self: *const Source) abi.Str {
        return abi.Str.of(self.about_buf[0..self.about_len]);
    }

    pub fn settle(self: *Source) !void {
        try self.stream.flush();
    }

    pub fn setPhase(self: *Source, prompt: bool) !void {
        const want_decode = !prompt;
        if (want_decode == self.in_decode) return;
        try self.stream.flush();
        _ = mlx.mlx_synchronize(self.s);
        if (want_decode) {
            _ = try self.stream.releaseTransient();
            _ = mlx.mlx_clear_cache();
            try self.stream.grow(self.decode_rows);
            self.stream.directPartsLive(false);
            self.stream.guSplit(1);
            if (self.use_lookahead) self.stream.demandFirst(2);
            self.in_decode = true;
        } else {
            _ = try self.stream.shrink(self.prompt_rows, .keep);
            _ = mlx.mlx_clear_cache();
            _ = try self.stream.regrowTransient();
            self.stream.directPartsLive(true);
            self.stream.guSplit(0);
            if (self.use_lookahead) self.stream.demandFirst(0);
            self.in_decode = false;
        }
    }

    pub fn readAhead(self: *Source, layer: u32, ids: []const u16) !void {
        if (self.in_decode or ids.len == 0 or layer >= self.bank.layers.len) return;
        const n_exp = self.bank.n_experts;
        @memset(self.ra_counts, 0);
        for (ids) |e| {
            if (e < n_exp) self.ra_counts[e] += 1;
        }
        const top = expert.policy.rankHottest(self.ra_counts, self.ra_ranked);
        if (top.len > 0) try self.stream.readAheadSeed(layer, top);
    }

    pub fn nextAhead(self: *Source, layer: u32, ids_arr: mlx.mlx_array) !void {
        if (self.in_decode or ids_arr.ctx == null or layer >= self.bank.layers.len) return;
        var ids_i32 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(ids_i32);
        if (mlx.mlx_array_dtype(ids_arr) == .int32) {
            try mlx.check(mlx.mlx_array_set(&ids_i32, ids_arr));
        } else {
            try mlx.check(mlx.mlx_astype(&ids_i32, ids_arr, .int32, self.s));
        }
        try mlx.check(mlx.mlx_array_eval(ids_i32));
        const n = mlx.mlx_array_size(ids_i32);
        if (n == 0) return;
        const ptr = mlx.mlx_array_data_int32(ids_i32) orelse return;
        const n_exp = self.bank.n_experts;
        @memset(self.ra_counts, 0);
        for (0..n) |i| {
            const e = ptr[i];
            if (e >= 0 and @as(u32, @intCast(e)) < n_exp) self.ra_counts[@intCast(e)] += 1;
        }
        const top = expert.policy.rankHottest(self.ra_counts, self.ra_ranked);
        if (top.len > 0) try self.stream.readAheadSeed(layer, top);
    }

    pub fn meters(self: *Source) abi.Str {
        const st = self.stream.stats();
        const tot = st.expert_cache_hits + st.expert_cache_misses;
        const pct: f64 = if (tot > 0) @as(f64, @floatFromInt(st.expert_cache_hits)) * 100.0 / @as(f64, @floatFromInt(tot)) else 100.0;
        const mb: f64 = @as(f64, @floatFromInt(st.expert_bytes_read)) / (1024.0 * 1024.0);
        const dir_mb: f64 = @as(f64, @floatFromInt(st.parts_direct_bytes)) / (1024.0 * 1024.0);
        const s = std.fmt.bufPrint(
            &self.meter_buf,
            "[stream-stats] wsq: hits={d} misses={d} ({d:.1}%) read={d:.1} MiB preadv={d} spec={d}/{d} pre={d} direct={d:.1} MiB",
            .{ st.expert_cache_hits, st.expert_cache_misses, pct, mb, st.preadv_calls, st.claimed, st.spec_issued, st.pre_served, dir_mb },
        ) catch "";
        return abi.Str.of(s);
    }

    /// Build next-layer router prediction `[n_tok, n_experts]` f32 (evaluated in the same barrier as idx/wts).
    fn buildNextScores(self: *Source, next_layer: u32, x_in: mlx.mlx_array) !mlx.mlx_array {
        const ng = &self.gates[next_layer];
        const w_dt = mlx.mlx_array_dtype(ng.w);
        var x_c = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(x_c);
        if (mlx.mlx_array_dtype(x_in) == w_dt) {
            try mlx.check(mlx.mlx_array_set(&x_c, x_in));
        } else {
            try mlx.check(mlx.mlx_astype(&x_c, x_in, w_dt, self.s));
        }
        var w_use = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(w_use);
        if (ng.transposed) {
            try mlx.check(mlx.mlx_transpose(&w_use, ng.w, self.s));
        } else {
            try mlx.check(mlx.mlx_array_set(&w_use, ng.w));
        }
        var logits = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(logits);
        try mlx.check(mlx.mlx_matmul(&logits, x_c, w_use, self.s));

        var logits_f32 = mlx.mlx_array_new();
        if (w_dt == .float32) {
            try mlx.check(mlx.mlx_array_set(&logits_f32, logits));
        } else {
            try mlx.check(mlx.mlx_astype(&logits_f32, logits, .float32, self.s));
        }
        if (ng.bias.ctx == null) return logits_f32;
        defer _ = mlx.mlx_array_free(logits_f32);

        var score = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(score);
        if (self.sqrt_softplus) {
            var sp = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(sp);
            try mlx.check(mlx.mlx_logaddexp(&sp, self.dummy_f32, logits_f32, self.s));
            try mlx.check(mlx.mlx_sqrt(&score, sp, self.s));
        } else {
            try mlx.check(mlx.mlx_sigmoid(&score, logits_f32, self.s));
        }

        var b_f32 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(b_f32);
        if (mlx.mlx_array_dtype(ng.bias) == .float32) {
            try mlx.check(mlx.mlx_array_set(&b_f32, ng.bias));
        } else {
            try mlx.check(mlx.mlx_astype(&b_f32, ng.bias, .float32, self.s));
        }
        var out = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(out);
        try mlx.check(mlx.mlx_add(&out, score, b_f32, self.s));
        return out;
    }

    pub fn rows(self: *Source, layer: u32, x_in: mlx.mlx_array, idx_in: mlx.mlx_array, wts_in: mlx.mlx_array) !mlx.mlx_array {
        return self.rowsImpl(layer, x_in, idx_in, wts_in, null);
    }

    pub fn rowsHoist(self: *Source, layer: u32, x_in: mlx.mlx_array, idx_in: mlx.mlx_array, wts_in: mlx.mlx_array, hoist: mlx.mlx_array) !mlx.mlx_array {
        return self.rowsImpl(layer, x_in, idx_in, wts_in, hoist);
    }

    /// Routed sum `[n, hidden]` float32 for `x [n, hidden]`, `idx [n, K]`, `wts [n, K]`.
    fn rowsImpl(self: *Source, layer: u32, x_in: mlx.mlx_array, idx_in: mlx.mlx_array, wts_in: mlx.mlx_array, hoist_opt: ?mlx.mlx_array) !mlx.mlx_array {
        if (layer >= self.bank.layers.len) return error.WsqBankLayer;
        const l = &self.bank.layers[layer];
        const hidden: c_int = @intCast(self.bank.hidden);
        const inter: c_int = @intCast(self.bank.inter);

        const idx_sh = mlx.getShape(idx_in);
        if (idx_sh.len != 2) return error.WsqBankShape;
        const n_tok: usize = @intCast(idx_sh[0]);
        const k_top: usize = @intCast(idx_sh[1]);
        const n_pairs: usize = n_tok * k_top;
        if (n_tok == 0 or k_top == 0 or k_top > 16) return error.WsqBankShape;

        // Cast idx -> int32 and wts -> float32 if needed. In decode with lookahead, fold next-layer router
        // scores into the exact same eval barrier so 0 extra GPU round-trips occur!
        var idx_i32 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(idx_i32);
        if (mlx.mlx_array_dtype(idx_in) == .int32) {
            try mlx.check(mlx.mlx_array_set(&idx_i32, idx_in));
        } else {
            try mlx.check(mlx.mlx_astype(&idx_i32, idx_in, .int32, self.s));
        }
        var wts_f32 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(wts_f32);
        if (mlx.mlx_array_dtype(wts_in) == .float32) {
            try mlx.check(mlx.mlx_array_set(&wts_f32, wts_in));
        } else {
            try mlx.check(mlx.mlx_astype(&wts_f32, wts_in, .float32, self.s));
        }

        var next_sc: mlx.mlx_array = .{};
        defer if (next_sc.ctx != null) {
            _ = mlx.mlx_array_free(next_sc);
        };
        const want_next = self.in_decode and self.use_lookahead and (layer + 1 < self.bank.layers.len) and
            (n_tok <= 8) and (self.gates[layer + 1].w.ctx != null);
        if (want_next) {
            next_sc = try self.buildNextScores(layer + 1, x_in);
            const eval_triple = [_]mlx.mlx_array{ idx_i32, wts_f32, next_sc };
            try S.evalArrays(&eval_triple);
        } else {
            const eval_pair = [_]mlx.mlx_array{ idx_i32, wts_f32 };
            try S.evalArrays(&eval_pair);
        }

        const idx_ptr = mlx.mlx_array_data_int32(idx_i32) orelse return error.WsqBankData;
        const wts_ptr = mlx.mlx_array_data_float32(wts_f32) orelse return error.WsqBankData;
        const n_exp: usize = self.bank.n_experts;
        const next_scores: []const f32 = if (next_sc.ctx != null) blk: {
            const sp = mlx.mlx_array_data_float32(next_sc) orelse break :blk &.{};
            break :blk sp[0 .. n_tok * n_exp];
        } else &.{};

        const lim_out = self.limits_out[layer];
        const act_mode: u32 = if (lim_out > 0.0) 2 else if (self.swiglu_limit > 0.0) 1 else 0;
        const act_limit: f32 = if (lim_out > 0.0) lim_out else if (self.swiglu_limit > 0.0) self.swiglu_limit else 0.0;

        // Collect unique experts in one O(n_pairs) pass (pre-allocated scratch buffers)
        @memset(self.exp_cnt, 0);
        try self.all_ids_u16.resize(self.a, n_pairs);
        const all_ids_u16 = self.all_ids_u16.items;
        for (0..n_pairs) |i| {
            const e = idx_ptr[i];
            if (e < 0 or @as(usize, @intCast(e)) >= n_exp) return error.WsqBankExpertId;
            const eu: u16 = @intCast(e);
            all_ids_u16[i] = eu;
            self.exp_cnt[eu] += 1;
        }

        // In prefill, flush prior layer's released routes before seedPrefill inspects residency.
        // In decode, let stream.route() run preRead -> flush -> submitParts -> speculate in its optimal order!
        if (!self.in_decode) {
            try self.stream.flush();
            if (n_pairs > 0) try self.stream.seedPrefill(layer, all_ids_u16);
        }

        // Order unique experts: in prefill, put currently RESIDENT experts first so early waves run
        // with zero NVMe stalls on 100%-resident .base batches while cold waves prefetch in parallel!
        var unique_buf: [1024]u16 = undefined;
        var n_unique: usize = 0;
        if (!self.in_decode) {
            const pol = &self.stream.layers[layer].policy;
            for (0..n_exp) |e| {
                if (self.exp_cnt[e] > 0 and pol.slotOf(@intCast(e)) != null) {
                    unique_buf[n_unique] = @intCast(e);
                    n_unique += 1;
                }
            }
            for (0..n_exp) |e| {
                if (self.exp_cnt[e] > 0 and pol.slotOf(@intCast(e)) == null) {
                    unique_buf[n_unique] = @intCast(e);
                    n_unique += 1;
                }
            }
        } else {
            for (0..n_exp) |e| {
                if (self.exp_cnt[e] > 0) {
                    unique_buf[n_unique] = @intCast(e);
                    n_unique += 1;
                }
            }
        }
        const unique = unique_buf[0..n_unique];

        const max_w = S.max_route_ids;
        const n_waves = (n_unique + max_w - 1) / max_w;

        // ── FAST PATH: 1 wave, K == 6, n_pairs <= 256 (100% of decode & DSpark verify!) ──
        // Uses unified 3-bank fused Metal kernels + hoist overlap + waitGu/waitDown GPU-NVMe overlap!
        if (n_waves == 1 and k_top == 6 and n_pairs <= 256) {
            @memset(self.exp_to_wave_pos, -1);
            for (unique, 0..) |e, pos| self.exp_to_wave_pos[e] = @intCast(pos);

            const r = try self.stream.route(layer, unique, next_scores);
            errdefer if (r.state == .live) self.stream.release(r);

            var has_io = false;
            for (r.parts[0..r.n_parts]) |p| {
                if (!p.settled) {
                    has_io = true;
                    break;
                }
            }

            // Overlap shared expert GPU compute behind cold expert gate/up NVMe reads!
            if (has_io) {
                if (hoist_opt) |h| if (h.ctx != null) try asyncEval(&.{h});
            }

            // Wait ONLY for gate/up NVMe segments first
            for (0..r.n_parts) |p| try self.stream.waitGu(r, @intCast(p));

            var refs_buf: [S.max_route_ids]expert.SlotRef = undefined;
            const refs = self.stream.refsOf(r, &refs_buf);

            const b0 = self.stream.bankArrays(layer, .base) orelse return error.WsqBankArrays;
            const b1 = self.stream.bankArrays(layer, .ext) orelse b0;
            const b2 = self.stream.bankArrays(layer, .transient) orelse b0;

            var slot_host: [256]u32 = undefined;
            for (0..n_pairs) |i| {
                const pos: usize = @intCast(self.exp_to_wave_pos[all_ids_u16[i]]);
                const rf = refs[pos];
                slot_host[i] = (@as(u32, @intFromEnum(rf.bank)) << 24) | rf.row;
            }
            const slot_sh = [_]c_int{@intCast(n_pairs)};
            const slot_arr = mlx.mlx_array_new_data(@ptrCast(&slot_host[0]), &slot_sh, 1, .uint32);
            defer _ = mlx.mlx_array_free(slot_arr);

            var sc_flat = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(sc_flat);
            try mlx.check(mlx.mlx_reshape(&sc_flat, wts_f32, &slot_sh, 1, self.s));

            // Stage 1: 3-bank fused Gate + Up + SwiGLU
            const act_flat = try kernels.packedBankDecodeGu3(
                x_in, slot_arr, l.gu_tier,
                &b0.a, &b1.a, &b2.a,
                @intCast(n_pairs), hidden, inter, self.bank.n_stages,
                act_mode, act_limit, self.s,
            );
            defer _ = mlx.mlx_array_free(act_flat);

            // Launch GPU Gate/Up asynchronously while waiting for Down NVMe reads to land!
            if (has_io) {
                try asyncEval(&.{act_flat});
                for (0..r.n_parts) |p| try self.stream.waitDown(r, @intCast(p));
            } else {
                for (0..r.n_parts) |p| try self.stream.waitDown(r, @intCast(p));
            }

            // Stage 2: 3-bank fused Down + Top-K=6 weighted reduction -> [n_tok, hidden] f32
            const y = try kernels.packedBankDecodeDown3(
                act_flat, slot_arr, sc_flat, l.dn_tier,
                &b0.a, &b1.a, &b2.a,
                @intCast(n_tok), @intCast(n_pairs), hidden, inter, self.bank.n_stages, self.s,
            );
            self.stream.release(r);
            return y;
        }

        // ── GENERAL / PREFILL PIPELINED PATH (wide_depth=2 wave overlap + CPU bucket-sorted NAX) ──
        const depth: usize = if (self.in_decode) 1 else @intCast(self.stream.wide_depth);
        const trows_stride = k_top + 1;

        var acc_arr: mlx.mlx_array = .{};
        errdefer if (acc_arr.ctx != null) {
            _ = mlx.mlx_array_free(acc_arr);
        };

        // Route Wave 0 immediately
        var cur_r: *S.Route = try self.stream.route(layer, unique[0..@min(max_w, n_unique)], next_scores);
        var next_r: ?*S.Route = null;
        errdefer {
            if (next_r) |nr| if (nr.state == .live) self.stream.release(nr);
            if (cur_r.state == .live) self.stream.release(cur_r);
        }

        for (0..n_waves) |wi| {
            // Overlap Wave wi+1 NVMe reads into the alternate transient window while Wave wi computes!
            if (depth >= 2 and wi + 1 < n_waves and next_r == null) {
                if (wi >= 1) {
                    // Wait for Wave wi-1 GPU output so its transient window can be recycled for Wave wi+1
                    try mlx.check(mlx.mlx_array_eval(acc_arr));
                    try self.stream.flush();
                }
                const ns = (wi + 1) * max_w;
                const ne = @min(ns + max_w, n_unique);
                next_r = try self.stream.route(layer, unique[ns..ne], &.{});
            }

            const w_start = wi * max_w;
            const w_end = @min(w_start + max_w, n_unique);
            const wave_exps = unique[w_start..w_end];

            @memset(self.exp_to_wave_pos, -1);
            for (wave_exps, 0..) |e, pos| self.exp_to_wave_pos[e] = @intCast(pos);

            var has_down_io = false;
            for (cur_r.parts[0..cur_r.n_parts]) |p| {
                if (!p.settled) {
                    has_down_io = true;
                    break;
                }
            }

            // Wait ONLY for Gate/Up reads of Wave wi
            for (0..cur_r.n_parts) |p| try self.stream.waitGu(cur_r, @intCast(p));

            var refs_buf: [S.max_route_ids]expert.SlotRef = undefined;
            const refs = self.stream.refsOf(cur_r, &refs_buf);

            // Count pairs per bank and per slot for O(m_bk) CPU bucket sort (ZERO GPU argsort!)
            var bk_counts: [3]usize = .{ 0, 0, 0 };
            for (0..n_pairs) |i| {
                const pos = self.exp_to_wave_pos[all_ids_u16[i]];
                if (pos >= 0) bk_counts[@intFromEnum(refs[@intCast(pos)].bank)] += 1;
            }

            var gu_states: [3]kernels.PairsGuState = .{ .{}, .{}, .{} };
            defer for (&gu_states) |*gs| gs.deinit();
            var slot_arrs: [3]mlx.mlx_array = .{ .{}, .{}, .{} };
            defer for (slot_arrs) |a_s| if (a_s.ctx != null) {
                _ = mlx.mlx_array_free(a_s);
            };
            var trows_arrs: [3]mlx.mlx_array = .{ .{}, .{}, .{} };
            defer for (trows_arrs) |a_t| if (a_t.ctx != null) {
                _ = mlx.mlx_array_free(a_t);
            };
            var twts_arrs: [3]mlx.mlx_array = .{ .{}, .{}, .{} };
            defer for (twts_arrs) |a_w| if (a_w.ctx != null) {
                _ = mlx.mlx_array_free(a_w);
            };
            var bk_slots: [3]c_int = .{ 0, 0, 0 };
            var bk_arrays: [3]?BankArrays = .{ null, null, null };

            var act_eval_buf: [3]mlx.mlx_array = undefined;
            var n_act_eval: usize = 0;

            const bank_kinds = [_]expert.BankKind{ .base, .ext, .transient };
            for (bank_kinds, 0..) |bk_kind, bi| {
                const m_bk = bk_counts[bi];
                if (m_bk == 0) continue;

                const ba = self.stream.bankArrays(layer, bk_kind) orelse return error.WsqBankArrays;
                bk_arrays[bi] = ba;
                const s_slots: c_int = @intCast(mlx.getShape(ba.a[5])[0]);
                bk_slots[bi] = s_slots;
                const max_s: usize = @intCast(s_slots);
                if (max_s > 1024) return error.WsqBankShape;

                // CPU O(m_bk) counting sort by slot row -> slot_host is sorted non-decreasing!
                var slot_cnt: [1024]u32 = undefined;
                @memset(slot_cnt[0..max_s], 0);
                for (0..n_pairs) |gi| {
                    const pos = self.exp_to_wave_pos[all_ids_u16[gi]];
                    if (pos < 0) continue;
                    const rf = refs[@intCast(pos)];
                    if (@intFromEnum(rf.bank) != bi) continue;
                    slot_cnt[rf.row] += 1;
                }
                var slot_off: [1024]u32 = undefined;
                var off_acc: u32 = 0;
                var n_bk_unique: u32 = 0;
                for (0..max_s) |sr| {
                    const c = slot_cnt[sr];
                    slot_off[sr] = off_acc;
                    off_acc += c;
                    if (c > 0) n_bk_unique += 1;
                }

                try self.tok_scratch[bi].resize(self.a, m_bk);
                try self.slot_scratch[bi].resize(self.a, m_bk);
                try self.trows_scratch[bi].resize(self.a, n_tok * trows_stride);
                try self.twts_scratch[bi].resize(self.a, n_tok * k_top);
                const tok_host = self.tok_scratch[bi].items;
                const slot_host = self.slot_scratch[bi].items;
                const trows_host = self.trows_scratch[bi].items;
                const twts_host = self.twts_scratch[bi].items;
                @memset(trows_host, 0);
                @memset(twts_host, 0.0);

                for (0..n_tok) |t| {
                    var tc: usize = 0;
                    for (0..k_top) |kk| {
                        const gi = t * k_top + kk;
                        const pos = self.exp_to_wave_pos[all_ids_u16[gi]];
                        if (pos < 0) continue;
                        const rf = refs[@intCast(pos)];
                        if (@intFromEnum(rf.bank) != bi) continue;

                        const dst_p = slot_off[rf.row];
                        slot_off[rf.row] = dst_p + 1;
                        tok_host[dst_p] = @intCast(t);
                        slot_host[dst_p] = rf.row;
                        trows_host[t * trows_stride + 1 + tc] = @intCast(dst_p);
                        twts_host[t * k_top + tc] = wts_ptr[gi];
                        tc += 1;
                    }
                    trows_host[t * trows_stride] = @intCast(tc);
                }

                const m_sh = [_]c_int{@intCast(m_bk)};
                const tok_arr = mlx.mlx_array_new_data(@ptrCast(tok_host.ptr), &m_sh, 1, .uint32);
                defer _ = mlx.mlx_array_free(tok_arr);
                slot_arrs[bi] = mlx.mlx_array_new_data(@ptrCast(slot_host.ptr), &m_sh, 1, .uint32);

                const tr_sh = [_]c_int{ @intCast(n_tok), @intCast(trows_stride) };
                const tw_sh = [_]c_int{ @intCast(n_tok), @intCast(k_top) };
                trows_arrs[bi] = mlx.mlx_array_new_data(@ptrCast(trows_host.ptr), &tr_sh, 2, .int32);
                twts_arrs[bi] = mlx.mlx_array_new_data(@ptrCast(twts_host.ptr), &tw_sh, 2, .float32);

                var x_pairs = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(x_pairs);
                try mlx.check(mlx.mlx_take_axis(&x_pairs, x_in, tok_arr, 0, self.s));

                gu_states[bi] = try kernels.packedBankPairsGuSorted(
                    x_pairs, slot_arrs[bi],
                    l.gu_tier, ba.a[0], ba.a[1], ba.a[2], ba.a[3], ba.a[4],
                    l.dn_tier, s_slots, @intCast(m_bk), @intCast(n_bk_unique),
                    hidden, inter, self.bank.n_stages, act_mode, act_limit,
                    self.bank.gu_shared_rot, self.s,
                );
                act_eval_buf[n_act_eval] = gu_states[bi].act;
                n_act_eval += 1;
            }

            // Overlap Gate/Up GPU compute behind Wave wi's Down NVMe reads!
            if (has_down_io and n_act_eval > 0) {
                try asyncEval(act_eval_buf[0..n_act_eval]);
            }
            for (0..cur_r.n_parts) |p| try self.stream.waitDown(cur_r, @intCast(p));

            // Stage 2: Down projection + deterministic weighted scatter-add (use_inv = false!)
            for (0..3) |bi| {
                const m_bk = bk_counts[bi];
                if (m_bk == 0) continue;
                const ba = bk_arrays[bi].?;

                const d_out = try kernels.packedBankPairsDownSorted(
                    &gu_states[bi], slot_arrs[bi],
                    l.dn_tier, ba.a[5], ba.a[6], ba.a[7], ba.a[8], ba.a[9],
                    bk_slots[bi], @intCast(m_bk), hidden, inter, self.bank.n_stages, self.s,
                );
                defer _ = mlx.mlx_array_free(d_out);

                const has_prev = (acc_arr.ctx != null);
                const next_acc = try kernels.accScatterF32(
                    if (has_prev) acc_arr else self.dummy_f32,
                    has_prev,
                    d_out,
                    self.dummy_u32,
                    false,
                    trows_arrs[bi],
                    twts_arrs[bi],
                    @intCast(n_tok),
                    hidden,
                    @intCast(k_top),
                    self.s,
                );
                if (acc_arr.ctx != null) _ = mlx.mlx_array_free(acc_arr);
                acc_arr = next_acc;
            }

            self.stream.release(cur_r);

            if (wi + 1 < n_waves) {
                if (depth >= 2) {
                    // Kick off Wave wi on GPU immediately while switching to Wave wi+1 (already in flight!)
                    try asyncEval(&.{acc_arr});
                    cur_r = next_r.?;
                    next_r = null;
                } else {
                    // depth == 1 fallback: sync wave wi before recycling transient window for wi+1
                    try mlx.check(mlx.mlx_array_eval(acc_arr));
                    try self.stream.flush();
                    const ns = (wi + 1) * max_w;
                    const ne = @min(ns + max_w, n_unique);
                    cur_r = try self.stream.route(layer, unique[ns..ne], &.{});
                }
            }
        }

        return acc_arr;
    }
};
