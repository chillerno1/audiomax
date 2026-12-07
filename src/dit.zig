//! SA3 Medium DiT. Reserve workspaces before recording; encoding never waits on the GPU.
const std = @import("std");
const abi = @import("kernel_abi");
const metal = @import("metal.zig");
const gemm = @import("gemm.zig");
const weights = @import("model_weights.zig");
const conditioner = @import("conditioner.zig");

pub const IO_CHANNELS: comptime_int = abi.AM_DIT_IO_CHANNELS;
pub const EMBED_DIM: comptime_int = abi.AM_DIT_EMBED_DIM;
pub const DEPTH: comptime_int = abi.AM_DIT_DEPTH;
pub const NUM_HEADS: comptime_int = abi.AM_DIT_NUM_HEADS;
pub const HEAD_DIM: comptime_int = abi.AM_DIT_HEAD_DIM;
pub const ROPE_DIMS: comptime_int = abi.AM_DIT_ROPE_DIMS;
pub const COND_TOKEN_DIM: comptime_int = abi.AM_DIT_COND_TOKEN_DIM;
pub const GLOBAL_COND_DIM: comptime_int = abi.AM_DIT_GLOBAL_COND_DIM;
pub const LOCAL_ADD_COND_DIM: comptime_int = abi.AM_DIT_LOCAL_ADD_COND_DIM;
pub const NUM_MEMORY_TOKENS: comptime_int = abi.AM_DIT_NUM_MEMORY_TOKENS;
pub const FF_INNER: comptime_int = abi.AM_DIT_FF_INNER;
pub const TIMESTEP_FEAT_DIM: comptime_int = abi.AM_DIT_TIMESTEP_FEAT_DIM;
pub const NORM_EPS = abi.AM_DIT_NORM_EPS;
pub const QK_NORM_EPS = abi.AM_DIT_QK_NORM_EPS;
pub const CROSS_TOKENS: comptime_int = abi.AM_DIT_CROSS_TOKENS;
pub const MAX_LATENTS: comptime_int = abi.AM_DIT_MAX_LATENTS;

const E = EMBED_DIM;
const C = IO_CHANNELS;
const H = NUM_HEADS;
const D = HEAD_DIM;
const M = NUM_MEMORY_TOKENS;
const F = FF_INNER;
const Tc = CROSS_TOKENS;
const Slice = metal.BufferSlice;
const MetalCtx = metal.MetalCtx;

const top_specs: []const weights.TensorSpec = &.{
    spec("preprocess_conv.weight", &.{ C, 1, C }),
    spec("postprocess_conv.weight", &.{ C, 1, C }),
    spec("transformer.project_in.weight", &.{ E, C }),
    spec("transformer.project_out.weight", &.{ C, E }),
    spec("transformer.memory_tokens", &.{ M, E }),
    spec("to_cond_embed.0.weight", &.{ E, COND_TOKEN_DIM }),
    spec("to_cond_embed.2.weight", &.{ E, E }),
    spec("to_global_embed.0.weight", &.{ E, GLOBAL_COND_DIM }),
    spec("to_global_embed.2.weight", &.{ E, E }),
    spec("to_timestep_embed.0.weight", &.{ E, TIMESTEP_FEAT_DIM }),
    spec("to_timestep_embed.0.bias", &.{E}),
    spec("to_timestep_embed.2.weight", &.{ E, E }),
    spec("to_timestep_embed.2.bias", &.{E}),
    spec("transformer.global_cond_embedder.0.weight", &.{ E, E }),
    spec("transformer.global_cond_embedder.0.bias", &.{E}),
    spec("transformer.global_cond_embedder.2.weight", &.{ 6 * E, E }),
    spec("transformer.global_cond_embedder.2.bias", &.{6 * E}),
};

const layer_specs: []const weights.TensorSpec = &.{
    spec("pre_norm.weight", &.{E}),
    spec("self_attn.to_qkv.weight", &.{ 5 * E, E }),
    spec("self_attn.to_out.weight", &.{ E, E }),
    spec("self_attn.q_norm.weight", &.{D}),
    spec("self_attn.k_norm.weight", &.{D}),
    spec("cross_attend_norm.weight", &.{E}),
    spec("cross_attn.to_q.weight", &.{ 2 * E, E }),
    spec("cross_attn.to_kv.weight", &.{ 3 * E, E }),
    spec("cross_attn.to_out.weight", &.{ E, E }),
    spec("cross_attn.q_norm.weight", &.{D}),
    spec("cross_attn.k_norm.weight", &.{D}),
    spec("ff_norm.weight", &.{E}),
    spec("ff.ff.0.proj.weight", &.{ 2 * F, E }),
    spec("ff.ff.0.proj.bias", &.{2 * F}),
    spec("ff.ff.2.weight", &.{ E, F }),
    spec("ff.ff.2.bias", &.{E}),
    spec("to_scale_shift_gate", &.{6 * E}),
    spec("to_local_embed.seq.0.weight", &.{ E, LOCAL_ADD_COND_DIM }),
    spec("to_local_embed.seq.0.bias", &.{E}),
    spec("to_local_embed.seq.2.weight", &.{ E, E }),
    spec("to_local_embed.seq.2.bias", &.{E}),
};

fn spec(name: []const u8, shape: []const usize) weights.TensorSpec {
    return .{ .name = name, .shape = shape, .dtype = .f16 };
}

fn loadViews(bundle: *weights.WeightBundle, specs: []const weights.TensorSpec, prefix: []const u8, views: []Region) !void {
    var name: [128]u8 = undefined;
    for (specs, views) |s, *view| {
        const qualified = try std.fmt.bufPrint(&name, "{s}{s}", .{ prefix, s.name });
        try weights.validateTensors(bundle, &.{spec(qualified, s.shape)});
        const tensor = bundle.arena.get(qualified).?;
        view.* = .{ .offset = tensor.offset, .size = tensor.byte_len };
    }
}

fn RegionEnum(comptime specs: []const weights.TensorSpec) type {
    var names: [specs.len][]const u8 = undefined;
    var values: [specs.len]u32 = undefined;
    for (specs, &names, &values, 0..) |s, *name, *value, i| {
        name.* = s.name;
        value.* = @intCast(i);
    }
    return @Enum(u32, .exhaustive, &names, &values);
}

const Top = RegionEnum(top_specs);
const Layer = RegionEnum(layer_specs);

const Region = struct {
    offset: usize,
    size: usize,

    fn at(self: Region, buf: *metal.MetalBuf) Slice {
        return .{ .buf = buf, .offset = self.offset, .byte_len = self.size };
    }
};

const Storage = struct {
    buffer: ?metal.MetalBuf = null,

    fn reserve(self: *Storage, ctx: MetalCtx, bytes: usize) !void {
        if (self.buffer) |old| if (old.len() >= bytes) return;
        const replacement = try ctx.allocShared(bytes);
        self.deinit();
        self.buffer = replacement;
    }

    fn deinit(self: *Storage) void {
        if (self.buffer) |b| b.deinit();
        self.buffer = null;
    }
};

const Layout = struct {
    bytes: usize = 0,

    fn take(self: *Layout, count: usize) Region {
        const region: Region = .{ .offset = self.bytes, .size = count * @sizeOf(f16) };
        self.bytes = std.mem.alignForward(usize, self.bytes + region.size, 64);
        return region;
    }
};

const Scratch = struct {
    storage: Storage = .{},
    rows: u32 = 0,
    regions: [@typeInfo(Slot).@"enum".field_names.len]Region = undefined,

    const Slot = enum { input, conv, hidden, norm, proj, head_tiles, attention, glu, context, time, global, modulation };

    fn reserve(self: *Scratch, ctx: MetalCtx, batch: u32, latent: u32) !void {
        const rows = batch * (latent + M);
        if (rows <= self.rows) return;
        const context_rows = 2 * Tc;
        const prep_rows = @max(rows, context_rows);
        var layout = Layout{};
        const regions = [_]Region{
            layout.take(rows * C), // input
            layout.take(rows * C), // conv
            layout.take(rows * E), // hidden
            layout.take(prep_rows * E), // norm or first context MLP
            layout.take(@max(rows * 5 * E, context_rows * 3 * E)), // linear projection
            layout.take(rows * 5 * E), // head_tiles self QKV or cross Q
            layout.take(rows * E), // attention
            layout.take(rows * F), // GLU
            layout.take(context_rows * E),
            layout.take(2 * TIMESTEP_FEAT_DIM),
            layout.take(2 * E),
            layout.take(2 * 6 * E),
        };
        try self.storage.reserve(ctx, layout.bytes);
        self.regions = regions;
        self.rows = rows;
    }

    fn get(self: *Scratch, slot: Slot) Slice {
        return self.regions[@backingInt(slot)].at(&self.storage.buffer.?);
    }
};

pub const Shape = struct {
    batch: u32,
    latent: u32,

    pub fn validate(self: Shape) !void {
        if (self.batch < 1 or self.batch > 2 or self.latent < 1 or self.latent > MAX_LATENTS)
            return error.InvalidDiTShape;
    }

    pub fn latentElements(self: Shape) u32 {
        return self.batch * C * self.latent;
    }
};

/// Owns step-invariant cross K/Kdiff/V, global pre-embedding and local embeddings.
/// One instance per generation. Reuse reserve to retain capacity between generations.
pub const PreparedContext = struct {
    storage: Storage = .{},
    owner: ?*const DiT = null,
    shape: Shape = undefined,
    dense_local: bool = false,
    global_region: Region = undefined,
    cross_region: Region = undefined,
    local_region: Region = undefined,

    pub fn deinit(self: *PreparedContext) void {
        self.storage.deinit();
        self.* = .{};
    }

    pub fn reserve(self: *PreparedContext, ctx: MetalCtx, shape: Shape, dense_local: bool) !void {
        try shape.validate();
        var layout = Layout{};
        const global = layout.take(shape.batch * E);
        const cross = layout.take(DEPTH * shape.batch * Tc * 3 * E);
        const local = layout.take(DEPTH * (if (dense_local) shape.batch * shape.latent else 1) * E);
        try self.storage.reserve(ctx, layout.bytes);
        self.owner = null;
        self.shape = shape;
        self.dense_local = dense_local;
        self.global_region = global;
        self.cross_region = cross;
        self.local_region = local;
    }

    fn layerSlice(self: *PreparedContext, region: Region, layer: usize) Slice {
        const size = region.size / DEPTH;
        return (Region{ .offset = region.offset + layer * size, .size = size }).at(&self.storage.buffer.?);
    }
};

const Kernel = enum {
    am_dit_copy,
    am_dit_silu,
    am_dit_glu_proj,
    am_dit_global,
    am_dit_norm,
    am_dit_residual,
    am_dit_norm_residual,
    am_dit_norm_local,
    am_dit_transpose,
    am_dit_conv_residual,
    am_dit_prepend,
    am_dit_strip,
    am_dit_pack,
    am_dit_attention,
    am_dit_attention_short,
};

const Modulation = enum(u32) { self, ff, none };
const Pack = enum(u32) { self, cross_q, cross_kv };

pub const DiT = struct {
    bundle: weights.WeightBundle,
    conditioner: conditioner.Conditioner,
    kernels: [@typeInfo(Kernel).@"enum".field_names.len]metal.KernelId,
    linear: gemm.Kernel,
    short_linear: gemm.Kernel,
    long_linear: gemm.Kernel,
    top: [top_specs.len]Region = undefined,
    layers: [DEPTH][layer_specs.len]Region = undefined,
    frequencies: [TIMESTEP_FEAT_DIM / 2]f32,
    scratch: Scratch = .{},

    pub fn load(allocator: std.mem.Allocator, io: std.Io, ctx: MetalCtx, models_dir: []const u8, metrics: *weights.Metrics) !DiT {
        var bundle = try weights.open(allocator, io, ctx, models_dir, "dit_medium_f16.npz", metrics);
        errdefer bundle.deinit();
        const frequencies = try conditioner.fourierFrequencies(ctx);
        var model: DiT = .{
            .bundle = bundle,
            .conditioner = try conditioner.Conditioner.init(&bundle, frequencies),
            .kernels = undefined,
            .linear = try gemm.Kernel.load(ctx, .am_gemm_f16_nax),
            .short_linear = try gemm.Kernel.load(ctx, .am_gemm_f16_nax_short),
            .long_linear = try gemm.Kernel.load(ctx, .am_gemm_f16_nax_step128),
            .frequencies = frequencies,
        };
        for (&model.frequencies) |*f| f.* = (f.* * 2.0) * std.math.pi;
        inline for (@typeInfo(Kernel).@"enum".field_names, &model.kernels) |name, *kernel| {
            kernel.* = try ctx.getKernel(name ++ "");
        }
        try loadViews(&bundle, top_specs, "", &model.top);
        for (&model.layers, 0..) |*layer, i| {
            var prefix: [32]u8 = undefined;
            try loadViews(&bundle, layer_specs, try std.fmt.bufPrint(&prefix, "transformer.layers.{d}.", .{i}), layer);
        }
        return model;
    }

    pub fn deinit(self: *DiT) void {
        self.scratch.storage.deinit();
        self.bundle.deinit();
        self.* = undefined;
    }

    /// Call between command buffers. A model's scratch may only be used on one
    /// ordered queue, and must stay live until the queued work finishes.
    pub fn reserve(self: *DiT, ctx: MetalCtx, shape: Shape) !void {
        try shape.validate();
        try self.scratch.reserve(ctx, shape.batch, shape.latent);
    }

    fn weight(self: *DiT, name: Top) Slice {
        return self.top[@backingInt(name)].at(&self.bundle.arena.buffer);
    }

    fn blockWeight(self: *DiT, layer: usize, name: Layer) Slice {
        return self.layers[layer][@backingInt(name)].at(&self.bundle.arena.buffer);
    }

    fn mat(self: *DiT, ctx: MetalCtx, rows: u32, k: u32, n: u32, a: Slice, w: Slice, out: Slice, bias: ?Slice) !void {
        // Small projections and timestep embeddings use the general tile.
        const kernel = if (k < E or rows < 32)
            self.linear
        else if (rows <= 256)
            self.short_linear
        else
            self.long_linear;
        try gemm.dispatch(ctx, kernel, .{ .M = rows, .N = n, .K = k, .flags = 0 }, a, w, out, bias);
        ctx.barrier();
    }

    fn launch(self: *DiT, ctx: MetalCtx, kernel: Kernel, buffers: []const Slice, params: anytype, groups: metal.Grid, threads: u32) void {
        for (buffers, 0..) |slice, i| slice.setOn(ctx, @intCast(i));
        if (@TypeOf(params) != void) ctx.setBytes(std.mem.asBytes(&params), @intCast(buffers.len));
        self.dispatch(ctx, kernel, groups, threads);
    }

    fn dispatch(self: *DiT, ctx: MetalCtx, kernel: Kernel, groups: metal.Grid, threads: u32) void {
        ctx.dispatchThreadgroups(self.kernels[@backingInt(kernel)], groups, .{ threads, 1, 1 });
        ctx.barrier();
    }

    fn silu(self: *DiT, ctx: MetalCtx, rows: u32, in: Slice, out: Slice) void {
        self.launch(ctx, .am_dit_silu, &.{ in, out }, {}, .{ rows * E / 128, 1, 1 }, 128);
    }

    fn pack(self: *DiT, ctx: MetalCtx, mode: Pack, shape_batch: u32, length: u32, in: Slice, qnorm: Slice, knorm: Slice, out: Slice) void {
        const chunks: u32 = switch (mode) {
            .self => 5,
            .cross_q => 2,
            .cross_kv => 3,
        };
        self.launch(ctx, .am_dit_pack, &.{ in, qnorm, knorm, out }, abi.AMDitPack{
            .length = length,
            .mode = @backingInt(mode),
        }, .{ shape_batch * H / abi.AM_DIT_PACK_HEADS_PER_GROUP, length, chunks }, 32 * abi.AM_DIT_PACK_HEADS_PER_GROUP);
    }

    /// Encodes context and per-layer caches once. Input tensors may be released
    /// after this command completes. The caller discards failed recordings.
    pub fn prepareContextInto(self: *DiT, ctx: MetalCtx, cross_raw: Slice, global_raw: Slice, local_raw: ?Slice, prepared: *PreparedContext) !void {
        if (prepared.storage.buffer == null or prepared.dense_local != (local_raw != null))
            return error.UnreservedDiTContext;
        const b = prepared.shape.batch;
        const t = prepared.shape.latent;
        if (self.scratch.rows < b * (t + M)) return error.UnreservedDiTScratch;
        try checkHalf(cross_raw, b * Tc * COND_TOKEN_DIM);
        try checkHalf(global_raw, b * GLOBAL_COND_DIM);
        if (local_raw) |local| try checkHalf(local, b * t * LOCAL_ADD_COND_DIM);

        const norm = self.scratch.get(.norm);
        const proj = self.scratch.get(.proj);
        const context = self.scratch.get(.context);
        const global_pre = prepared.global_region.at(&prepared.storage.buffer.?);

        try self.mat(ctx, b * Tc, COND_TOKEN_DIM, E, cross_raw, self.weight(.@"to_cond_embed.0.weight"), norm, null);
        self.silu(ctx, b * Tc, norm, norm);
        try self.mat(ctx, b * Tc, E, E, norm, self.weight(.@"to_cond_embed.2.weight"), context, null);
        try self.mat(ctx, b, GLOBAL_COND_DIM, E, global_raw, self.weight(.@"to_global_embed.0.weight"), norm, null);
        self.silu(ctx, b, norm, norm);
        try self.mat(ctx, b, E, E, norm, self.weight(.@"to_global_embed.2.weight"), global_pre, null);

        const local_rows = if (local_raw != null) b * t else 1;
        for (0..DEPTH) |i| {
            try self.mat(ctx, b * Tc, E, 3 * E, context, self.blockWeight(i, .@"cross_attn.to_kv.weight"), proj, null);
            const k_norm = self.blockWeight(i, .@"cross_attn.k_norm.weight");
            self.pack(ctx, .cross_kv, b, Tc, proj, k_norm, k_norm, prepared.layerSlice(prepared.cross_region, i));
            const local_bias = self.blockWeight(i, .@"to_local_embed.seq.0.bias");
            if (local_raw) |raw| {
                try self.mat(ctx, local_rows, LOCAL_ADD_COND_DIM, E, raw, self.blockWeight(i, .@"to_local_embed.seq.0.weight"), norm, local_bias);
                self.silu(ctx, local_rows, norm, norm);
            } else self.silu(ctx, 1, local_bias, norm);
            try self.mat(ctx, local_rows, E, E, norm, self.blockWeight(i, .@"to_local_embed.seq.2.weight"), prepared.layerSlice(prepared.local_region, i), self.blockWeight(i, .@"to_local_embed.seq.2.bias"));
        }
        prepared.owner = self;
    }

    fn normalize(self: *DiT, ctx: MetalCtx, kernel: Kernel, hidden: Slice, weight_buf: Slice, global: Slice, layer: Slice, out: Slice, shape: Shape, mode: Modulation, projection: Slice, local: ?Slice, dense: bool) void {
        const params = abi.AMDitRows{ .latent = shape.latent, .mode = @backingInt(mode) | (if (dense) @as(u32, abi.AM_DIT_NORM_DENSE_LOCAL) else 0) };
        for ([_]Slice{ hidden, weight_buf, global, layer, out }, 0..) |slice, i| slice.setOn(ctx, @intCast(i));
        ctx.setBytes(std.mem.asBytes(&params), 5);
        projection.setOn(ctx, 6);
        (local orelse hidden).setOn(ctx, 7);
        self.dispatch(ctx, kernel, .{ shape.batch * (shape.latent + M), 1, 1 }, E / 4);
    }

    fn residual(self: *DiT, ctx: MetalCtx, hidden: Slice, proj: Slice, global: Slice, layer: Slice, shape: Shape, mode: Modulation) void {
        self.launch(ctx, .am_dit_residual, &.{ hidden, proj, global, layer }, abi.AMDitRows{
            .latent = shape.latent,
            .mode = @backingInt(mode),
        }, .{ E / 128, shape.batch * (shape.latent + M), 1 }, 128);
    }

    fn attention(self: *DiT, ctx: MetalCtx, q: Slice, kv: Slice, out: Slice, shape: Shape, cross: bool) void {
        const seq = shape.latent + M;
        const short = seq <= 128;
        const simdgroups: u32 = if (short) 2 else 4;
        const tile = simdgroups * abi.AM_DIT_ATTN_QUERIES_PER_SIMDGROUP;
        self.launch(ctx, if (short) .am_dit_attention_short else .am_dit_attention, &.{ q, kv, out }, abi.AMDitAttention{
            .queries = seq,
            .keys = if (cross) Tc else seq,
            .cross = @intFromBool(cross),
        }, .{ (seq + tile - 1) / tile, shape.batch * H, 1 }, simdgroups * 32);
    }

    /// Encodes one FP16 velocity prediction. x and out_v are [B, C, T].
    /// t has one FP32 value per batch member.
    pub fn forwardStepInto(self: *DiT, ctx: MetalCtx, x: Slice, t: []const f32, prepared: *PreparedContext, out_v: Slice) !void {
        if (prepared.owner != self) return error.UnpreparedDiTContext;
        const shape = prepared.shape;
        const b = shape.batch;
        const length = shape.latent;
        const rows = b * (length + M);
        if (t.len != b) return error.InvalidTimestepShape;
        if (self.scratch.rows < rows) return error.UnreservedDiTScratch;
        try checkHalf(x, shape.latentElements());
        try checkHalf(out_v, shape.latentElements());

        const input = self.scratch.get(.input);
        const conv = self.scratch.get(.conv);
        const hidden = self.scratch.get(.hidden);
        const norm = self.scratch.get(.norm);
        const proj = self.scratch.get(.proj);
        const head_tiles = self.scratch.get(.head_tiles);
        const attn = self.scratch.get(.attention);
        const glu = self.scratch.get(.glu);
        const time = self.scratch.get(.time);
        const global = self.scratch.get(.global);
        const modulation = self.scratch.get(.modulation);

        @setFloatMode(.strict);
        var features: [2][TIMESTEP_FEAT_DIM]f16 = undefined;
        for (t, features[0..b]) |sigma, *feature| {
            for (self.frequencies, 0..) |f, i| {
                const radians = sigma * f;
                feature[i] = @floatCast(@cos(radians));
                feature[i + TIMESTEP_FEAT_DIM / 2] = @floatCast(@sin(radians));
            }
        }
        ctx.setBytes(std.mem.sliceAsBytes(features[0..b]), 0);
        time.setOn(ctx, 1);
        self.dispatch(ctx, .am_dit_copy, .{ b * TIMESTEP_FEAT_DIM / 128, 1, 1 }, 128);
        try self.mat(ctx, b, TIMESTEP_FEAT_DIM, E, time, self.weight(.@"to_timestep_embed.0.weight"), norm, self.weight(.@"to_timestep_embed.0.bias"));
        self.silu(ctx, b, norm, norm);
        try self.mat(ctx, b, E, E, norm, self.weight(.@"to_timestep_embed.2.weight"), global, self.weight(.@"to_timestep_embed.2.bias"));
        self.launch(ctx, .am_dit_global, &.{ global, prepared.global_region.at(&prepared.storage.buffer.?), global }, {}, .{ b * E / 128, 1, 1 }, 128);
        try self.mat(ctx, b, E, E, global, self.weight(.@"transformer.global_cond_embedder.0.weight"), norm, self.weight(.@"transformer.global_cond_embedder.0.bias"));
        self.silu(ctx, b, norm, norm);
        try self.mat(ctx, b, E, 6 * E, norm, self.weight(.@"transformer.global_cond_embedder.2.weight"), modulation, self.weight(.@"transformer.global_cond_embedder.2.bias"));

        self.launch(ctx, .am_dit_transpose, &.{ x, input }, abi.AMDitRows{ .latent = length, .mode = 0 }, .{ C / 128, b * length, 1 }, 128);
        try self.mat(ctx, b * length, C, C, input, self.weight(.@"preprocess_conv.weight"), conv, null);
        self.launch(ctx, .am_dit_conv_residual, &.{ input, conv }, {}, .{ shape.latentElements() / 128, 1, 1 }, 128);
        try self.mat(ctx, b * length, C, E, conv, self.weight(.@"transformer.project_in.weight"), proj, null);
        self.launch(ctx, .am_dit_prepend, &.{ proj, self.weight(.@"transformer.memory_tokens"), hidden }, abi.AMDitRows{ .latent = length, .mode = 0 }, .{ E / 128, rows, 1 }, 128);

        for (0..DEPTH) |i| {
            const gates = self.blockWeight(i, .to_scale_shift_gate);
            self.normalize(ctx, .am_dit_norm, hidden, self.blockWeight(i, .@"pre_norm.weight"), modulation, gates, norm, shape, .self, proj, null, false);
            try self.mat(ctx, rows, E, 5 * E, norm, self.blockWeight(i, .@"self_attn.to_qkv.weight"), proj, null);
            self.pack(ctx, .self, b, length + M, proj, self.blockWeight(i, .@"self_attn.q_norm.weight"), self.blockWeight(i, .@"self_attn.k_norm.weight"), head_tiles);
            self.attention(ctx, head_tiles, head_tiles, attn, shape, false);
            try self.mat(ctx, rows, E, E, attn, self.blockWeight(i, .@"self_attn.to_out.weight"), proj, null);

            self.normalize(ctx, .am_dit_norm_residual, hidden, self.blockWeight(i, .@"cross_attend_norm.weight"), modulation, gates, norm, shape, .none, proj, null, false);
            try self.mat(ctx, rows, E, 2 * E, norm, self.blockWeight(i, .@"cross_attn.to_q.weight"), proj, null);
            const q_norm = self.blockWeight(i, .@"cross_attn.q_norm.weight");
            self.pack(ctx, .cross_q, b, length + M, proj, q_norm, q_norm, head_tiles);
            self.attention(ctx, head_tiles, prepared.layerSlice(prepared.cross_region, i), attn, shape, true);
            try self.mat(ctx, rows, E, E, attn, self.blockWeight(i, .@"cross_attn.to_out.weight"), proj, null);
            self.normalize(ctx, .am_dit_norm_local, hidden, self.blockWeight(i, .@"ff_norm.weight"), modulation, gates, norm, shape, .ff, proj, prepared.layerSlice(prepared.local_region, i), prepared.dense_local);
            self.launch(ctx, .am_dit_glu_proj, &.{
                norm, self.blockWeight(i, .@"ff.ff.0.proj.weight"), glu, self.blockWeight(i, .@"ff.ff.0.proj.bias"),
            }, rows, .{ F / 64, (rows + 63) / 64, 1 }, 128);
            try self.mat(ctx, rows, F, E, glu, self.blockWeight(i, .@"ff.ff.2.weight"), proj, self.blockWeight(i, .@"ff.ff.2.bias"));
            self.residual(ctx, hidden, proj, modulation, gates, shape, .ff);
        }

        self.launch(ctx, .am_dit_strip, &.{ hidden, norm }, abi.AMDitRows{ .latent = length, .mode = 0 }, .{ E / 128, b * length, 1 }, 128);
        try self.mat(ctx, b * length, E, C, norm, self.weight(.@"transformer.project_out.weight"), input, null);
        try self.mat(ctx, b * length, C, C, input, self.weight(.@"postprocess_conv.weight"), conv, null);
        self.launch(ctx, .am_dit_conv_residual, &.{ input, conv }, {}, .{ shape.latentElements() / 128, 1, 1 }, 128);
        self.launch(ctx, .am_dit_transpose, &.{ conv, out_v }, abi.AMDitRows{ .latent = length, .mode = 1 }, .{ C / 128, b * length, 1 }, 128);
    }
};

fn checkHalf(slice: Slice, elements: usize) !void {
    if (!slice.inBounds() or slice.offset % 4 != 0 or slice.byte_len < elements * @sizeOf(f16))
        return error.InvalidDiTBuffer;
}
