//! YuE2 noncausal Sound Flow tower and bounded ODE integration.
const std = @import("std");
const metal = @import("../metal.zig");
const gguf = @import("../gguf.zig");
const gemm = @import("../gemm.zig");
const abi = @import("kernel_abi");
const common = @import("common.zig");

const config = common.YuE2Config.checkpoint;
const hidden = abi.AM_YUE2_AR_HIDDEN;
const head_dim = abi.AM_YUE2_AR_HEAD_DIM;
const q_heads = abi.AM_YUE2_AR_Q_HEADS;
const kv_heads = abi.AM_YUE2_AR_KV_HEADS;
const kv_width = kv_heads * head_dim;
const ff_width = abi.AM_YUE2_AR_FF;
const latent = common.latent_channels;
const time_features = abi.AM_YUE2_FLOW_TIME_FEATURES;
const threads: metal.Grid = .{ 128, 1, 1 };

const Layer = struct {
    input_norm: metal.BufferSlice,
    q: metal.BufferSlice,
    k: metal.BufferSlice,
    v: metal.BufferSlice,
    q_norm: metal.BufferSlice,
    k_norm: metal.BufferSlice,
    o: metal.BufferSlice,
    mlp_norm: metal.BufferSlice,
    gate: metal.BufferSlice,
    up: metal.BufferSlice,
    down: metal.BufferSlice,

    fn load(arena: *gguf.MetalArena, layer: usize) !Layer {
        const suffixes = .{
            "input_layernorm",  "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj",
            "self_attn.q_norm", "self_attn.k_norm", "self_attn.o_proj", "pre_mlp_layernorm",
            "mlp.gate_proj",    "mlp.up_proj",      "mlp.down_proj",
        };
        var result: Layer = undefined;
        var name: [128]u8 = undefined;
        inline for (comptime std.meta.fieldNames(Layer), suffixes) |field, suffix| {
            const key = try std.fmt.bufPrint(&name, "model.layers.{d}.nar_{s}.weight", .{ layer, suffix });
            @field(result, field) = arena.getSlice(key) orelse return error.MissingYue2Weight;
        }
        return result;
    }
};

const BiasedLinear = struct {
    weight: metal.BufferSlice,
    bias: metal.BufferSlice,

    fn load(arena: *gguf.MetalArena, comptime name: []const u8) !BiasedLinear {
        return .{
            .weight = arena.getSlice(name ++ ".weight") orelse return error.MissingYue2Weight,
            .bias = arena.getSlice(name ++ ".bias") orelse return error.MissingYue2Weight,
        };
    }
};

const Kernels = struct {
    qkv: metal.KernelId,
    positions: metal.KernelId,
    silu: metal.KernelId,
    condition: metal.KernelId,
    rope: metal.KernelId,
    attention: metal.KernelId,

    fn load(ctx: metal.MetalCtx) !Kernels {
        var self: Kernels = undefined;
        inline for (comptime std.meta.fieldNames(Kernels)) |field|
            @field(self, field) = try ctx.getKernel("am_yue2_flow_" ++ field);
        return self;
    }
};

const Qkv = struct {
    q: metal.BufferSlice,
    k: metal.BufferSlice,
    v: metal.BufferSlice,

    fn view(buffer: *metal.MetalBuf, rows: usize) Qkv {
        const all = metal.BufferSlice.whole(buffer);
        const q_bytes = rows * hidden * @sizeOf(u16);
        const kv_bytes = rows * kv_width * @sizeOf(u16);
        return .{
            .q = all.subslice(0, q_bytes) catch unreachable,
            .k = all.subslice(q_bytes, kv_bytes) catch unreachable,
            .v = all.subslice(q_bytes + kv_bytes, kv_bytes) catch unreachable,
        };
    }
};

const Scratch = struct {
    positions: metal.MetalBuf,
    state: metal.MetalBuf,
    packed_input: metal.MetalBuf,
    time_hidden: metal.MetalBuf,
    time_input: metal.MetalBuf,
    frame_input: metal.MetalBuf,
    output: metal.MetalBuf,
    // After attention, the normalized MLP input reuses the projected QKV workspace.
    projected: metal.MetalBuf,
    rotated: metal.MetalBuf,

    fn init(ctx: metal.MetalCtx, rows: usize) !Scratch {
        const sizes = .{
            .positions = rows * hidden * @sizeOf(f32),
            .state = rows * hidden * @sizeOf(f32),
            .packed_input = rows * ff_width * @sizeOf(u16),
            .time_hidden = hidden * @sizeOf(f32),
            .time_input = hidden * @sizeOf(u16),
            .frame_input = rows * latent * @sizeOf(u16),
            .output = rows * latent * @sizeOf(f32),
            .projected = rows * (hidden + 2 * kv_width) * @sizeOf(u16),
            .rotated = rows * (hidden + 2 * kv_width) * @sizeOf(u16),
        };
        var result: Scratch = undefined;
        var initialized: usize = 0;
        errdefer result.release(initialized);
        inline for (comptime std.meta.fieldNames(Scratch)) |field| {
            @field(result, field) = try ctx.allocShared(@field(sizes, field));
            initialized += 1;
        }
        return result;
    }

    fn release(self: Scratch, initialized: usize) void {
        inline for (comptime std.meta.fieldNames(Scratch), 0..) |field, i|
            if (i < initialized) @field(self, field).deinit();
    }

    fn deinit(self: Scratch) void {
        self.release(comptime std.meta.fieldNames(Scratch).len);
    }

    fn bytes(self: Scratch) usize {
        var total: usize = 0;
        inline for (comptime std.meta.fieldNames(Scratch)) |field| total += @field(self, field).len();
        return total;
    }
};

/// Owns only the Sound Flow weights. Sessions borrow this engine and use its
/// context serially. Run other users of the same Metal context between steps.
pub const Engine = struct {
    allocator: std.mem.Allocator,
    ctx: metal.MetalCtx,
    weights: gguf.GgufWeightBundle,
    layers: [config.num_hidden_layers]Layer,
    from_latent: BiasedLinear,
    to_latent: BiasedLinear,
    time_first: BiasedLinear,
    time_second: BiasedLinear,
    norm_weight: metal.BufferSlice,
    norm_kernel: metal.KernelId,
    kernels: Kernels,
    nax: gemm.Kernel,
    skinny: gemm.Kernel,
    swiglu: metal.KernelId,
    swiglu_skinny: metal.KernelId,
    qkv_skinny: gemm.Kernel,

    pub fn init(allocator: std.mem.Allocator, ctx: metal.MetalCtx, path: []const u8) !*Engine {
        const self = try allocator.create(Engine);
        errdefer allocator.destroy(self);
        self.allocator = allocator;
        self.ctx = ctx;
        self.weights = try gguf.GgufWeightBundle.open(allocator, path);
        errdefer self.weights.deinit();
        try common.validateBackbone(&self.weights.file, try common.YuE2Config.parse(allocator, &self.weights.file));
        const quantized = self.weights.file.get("lm_head.weight").?.dtype == .q8_0;
        try self.weights.uploadLayout(ctx, common.flowWeight, if (quantized) .dequant_bf16 else .native);
        const arena = &self.weights.arena.?;
        for (&self.layers, 0..) |*layer, index| layer.* = try .load(arena, index);
        self.from_latent = try .load(arena, "vae2llm");
        self.to_latent = try .load(arena, "llm2vae");
        self.time_first = try .load(arena, "time_embedder.mlp.0");
        self.time_second = try .load(arena, "time_embedder.mlp.2");
        self.norm_weight = arena.getSlice("model.norm.weight") orelse return error.MissingYue2Weight;
        self.norm_kernel = try ctx.getKernel("am_yue2_ar_norm");
        self.kernels = try .load(ctx);
        self.nax = try .load(ctx, .am_gemm_bf16_f32_nax_wide);
        self.skinny = try .load(ctx, .am_gemm_bf16_f32_decode);
        self.swiglu = try ctx.getKernel("am_gemm_bf16_swiglu");
        self.swiglu_skinny = try ctx.getKernel("am_yue2_ar_gate_up");
        self.qkv_skinny = try .load(ctx, .am_gemm_bf16_decode);
        return self;
    }

    pub fn deinit(self: *Engine) void {
        self.weights.deinit();
        self.allocator.destroy(self);
    }

    /// Bytes in the packed Metal weight arena.
    pub fn residentBytes(self: *const Engine) usize {
        return self.weights.arena.?.buffer.len();
    }

    fn linear(
        self: *const Engine,
        kernel: gemm.Kernel,
        rows: u32,
        n: u32,
        k: u32,
        input: *metal.MetalBuf,
        weight: metal.BufferSlice,
        out: metal.BufferSlice,
        flags: u32,
        bias: ?metal.BufferSlice,
    ) !void {
        try gemm.dispatch(self.ctx, kernel, .{ .M = rows, .N = n, .K = k, .flags = flags }, .whole(input), weight, out, bias);
    }

    fn norm(self: *const Engine, s: *Scratch, rows: u32, weight: metal.BufferSlice, out: *metal.MetalBuf) void {
        self.ctx.setBuf(&s.state, 0, 0);
        weight.setOn(self.ctx, 1);
        self.ctx.setBuf(out, 0, 2);
        self.ctx.dispatchThreadgroups(self.norm_kernel, .{ rows, 1, 1 }, threads);
    }

    fn projectQkv(self: *const Engine, input: *metal.MetalBuf, out: Qkv, layer: Layer, rows: u32) !void {
        if (rows < 4) {
            try self.linear(self.qkv_skinny, rows, hidden, hidden, input, layer.q, out.q, 0, null);
            try self.linear(self.qkv_skinny, rows, kv_width, hidden, input, layer.k, out.k, 0, null);
            try self.linear(self.qkv_skinny, rows, kv_width, hidden, input, layer.v, out.v, 0, null);
            return;
        }
        const ctx = self.ctx;
        ctx.setBuf(input, 0, 0);
        layer.q.setOn(ctx, 1);
        layer.k.setOn(ctx, 2);
        layer.v.setOn(ctx, 3);
        out.q.setOn(ctx, 4);
        out.k.setOn(ctx, 5);
        out.v.setOn(ctx, 6);
        ctx.setBytes(std.mem.asBytes(&rows), 7);
        ctx.dispatchThreadgroups(self.kernels.qkv, .{ (hidden + 2 * kv_width) / 64, (rows + 63) / 64, 1 }, threads);
    }

    fn attention(
        self: *const Engine,
        projected: Qkv,
        rotated: Qkv,
        packed_input: *metal.MetalBuf,
        ar_kv: *const common.KvStream,
        layer: Layer,
        index: usize,
        p: abi.AMYue2FlowAttention,
    ) void {
        const ctx = self.ctx;
        projected.q.setOn(ctx, 0);
        projected.k.setOn(ctx, 1);
        projected.v.setOn(ctx, 2);
        layer.q_norm.setOn(ctx, 3);
        layer.k_norm.setOn(ctx, 4);
        rotated.q.setOn(ctx, 5);
        rotated.k.setOn(ctx, 6);
        rotated.v.setOn(ctx, 7);
        ctx.setBytes(std.mem.asBytes(&p), 8);
        ctx.dispatchThreadgroups(self.kernels.rope, .{ q_heads + kv_heads, (p.rows + 3) / 4, 1 }, threads);

        const offset = index * ar_kv.capacity_rows * ar_kv.rowBytes();
        const queries_per_group = abi.AM_YUE2_FLOW_QUERIES_PER_SIMD;
        rotated.q.setOn(ctx, 0);
        // The bridge takes mutable handles for these read-only prefix bindings.
        ctx.setBuf(@constCast(&ar_kv.k), offset, 1);
        ctx.setBuf(@constCast(&ar_kv.v), offset, 2);
        rotated.k.setOn(ctx, 3);
        rotated.v.setOn(ctx, 4);
        ctx.setBuf(packed_input, 0, 5);
        ctx.setBytes(std.mem.asBytes(&p), 6);
        ctx.dispatchThreadgroups(self.kernels.attention, .{ std.math.divCeil(u32, 2 * p.rows, queries_per_group) catch unreachable, kv_heads, 1 }, .{ 32, 1, 1 });
    }
};

pub const Solver = enum { multistep, midpoint, euler, heun };

pub const Options = struct {
    frames: usize,
    steps: u32 = 48,
    solver: Solver = .multistep,
    seed: u64 = 0,
    /// Copied at initialization when supplied.
    initial_noise: ?[]const f32 = null,
};

fn validatePrefix(ar_kv: *const common.KvStream, rows: usize) !void {
    if (ar_kv.num_layers != config.num_hidden_layers or ar_kv.num_kv_heads != kv_heads or ar_kv.head_dim != head_dim or
        ar_kv.capacity_rows > config.max_position_embeddings or
        ar_kv.k.len() < ar_kv.capacity_rows * ar_kv.rowBytes() * config.num_hidden_layers or
        ar_kv.v.len() < ar_kv.capacity_rows * ar_kv.rowBytes() * config.num_hidden_layers) return error.InvalidKvShape;
    if (ar_kv.used_rows == 0 or ar_kv.used_rows > ar_kv.capacity_rows) return error.InvalidFlowPrefix;
    if (rows > config.max_position_embeddings - ar_kv.used_rows) return error.FlowContextFull;
}

pub fn rawTime(t: f32) f32 {
    if (t >= 1) return 20;
    if (t <= 0) return -20;
    return std.math.clamp(@log(t / (1 - t)), -20, 20);
}

/// Borrows the immutable sealed AR stream and owns one song's workspace. The
/// engine, its context and the cache must remain live until deinit. Each
/// successful advance commits exactly one solver step and leaves Metal idle.
pub const FlowSession = struct {
    engine: *const Engine,
    ar_kv: *const common.KvStream,
    scratch: Scratch,
    work: []f32,
    frames: usize,
    steps: u32,
    solver: Solver,
    completed_steps: u32 = 0,
    last_gpu_ms: f64 = 0,

    pub fn init(engine: *const Engine, ar_kv: *const common.KvStream, options: Options) !FlowSession {
        if (options.frames == 0 or options.frames > config.max_position_embeddings - 2 or options.steps == 0)
            return error.InvalidFlowShape;
        const rows = options.frames + 2;
        try validatePrefix(ar_kv, rows);
        const count = options.frames * latent;
        const work_copies: usize = switch (options.solver) {
            .euler => 1,
            .multistep, .midpoint => 2,
            .heun => 3,
        };
        const work = try engine.allocator.alloc(f32, work_copies * count);
        errdefer engine.allocator.free(work);
        if (options.initial_noise) |noise| {
            if (noise.len != count) return error.InvalidFlowShape;
            @memcpy(work[0..count], noise);
        } else {
            var rng = common.TorchCpuRandn.init(options.seed);
            try rng.fill(work[0..count]);
        }
        var scratch = try Scratch.init(engine.ctx, rows);
        errdefer scratch.deinit();
        const ctx = engine.ctx;
        try ctx.begin(false);
        errdefer ctx.discard();
        ctx.setBuf(&scratch.positions, 0, 0);
        ctx.dispatchThreadgroups(engine.kernels.positions, .{ @intCast(rows), 1, 1 }, threads);
        const gpu_ms = try ctx.commitWait();
        return .{
            .engine = engine,
            .ar_kv = ar_kv,
            .scratch = scratch,
            .work = work,
            .frames = options.frames,
            .steps = options.steps,
            .solver = options.solver,
            .last_gpu_ms = gpu_ms,
        };
    }

    pub fn deinit(self: *FlowSession) void {
        self.scratch.deinit();
        self.engine.allocator.free(self.work);
        self.* = undefined;
    }

    /// Allocated Metal workspace and F32 solver arrays, including the state.
    pub fn scratchBytes(self: *const FlowSession) usize {
        return self.scratch.bytes() + self.work.len * @sizeOf(f32);
    }

    /// Flow weights plus this session's scratch. The borrowed AR cache is
    /// accounted for by KvStream.residentBytes().
    pub fn residentBytes(self: *const FlowSession) usize {
        return self.engine.residentBytes() + self.scratchBytes();
    }

    pub fn latents(self: *const FlowSession) []const f32 {
        return self.work[0 .. self.frames * latent];
    }

    pub fn done(self: *const FlowSession) bool {
        return self.completed_steps == self.steps;
    }

    /// Evaluate at an explicit raw logit time. The output borrows this
    /// session's scratch until its next velocity evaluation.
    pub fn velocity(self: *FlowSession, x: []const f32, raw_t: f32) ![]const f32 {
        if (!std.math.isFinite(raw_t)) return error.InvalidFlowTime;
        if (x.len != self.frames * latent) return error.InvalidFlowShape;
        const e = self.engine;
        const s = &self.scratch;
        const ctx = e.ctx;
        const rows: u32 = @intCast(self.frames + 2);
        const p: abi.AMYue2FlowAttention = .{ .rows = rows, .prefix_rows = @intCast(self.ar_kv.used_rows) };
        const kernel = if (rows < 4) e.skinny else e.nax;

        const frame_input = s.frame_input.asSlice(u16);
        @memset(frame_input[0..latent], 0);
        for (frame_input[latent..][0..x.len], x) |*dst, value|
            dst.* = gemm.bf16Bits(value);
        @memset(frame_input[latent + x.len ..], 0);

        const z = 1 / (1 + @exp(-raw_t));
        const tau = config.timestep_shift * z / (1 + (config.timestep_shift - 1) * z);
        const time = s.time_input.asSlice(u16);
        for (0..time_features / 2) |j| {
            const angle = tau * @exp(-@log(@as(f32, 10000)) * @as(f32, @floatFromInt(j)) / (time_features / 2));
            time[j] = gemm.bf16Bits(@cos(angle));
            time[j + time_features / 2] = gemm.bf16Bits(@sin(angle));
        }

        try ctx.begin(false);
        errdefer ctx.discard();
        try e.linear(kernel, rows, hidden, latent, &s.frame_input, e.from_latent.weight, .whole(&s.state), 0, e.from_latent.bias);
        try e.linear(e.skinny, 1, hidden, time_features, &s.time_input, e.time_first.weight, .whole(&s.time_hidden), 0, e.time_first.bias);
        ctx.setBuf(&s.time_hidden, 0, 0);
        ctx.setBuf(&s.time_input, 0, 1);
        ctx.dispatchThreadgroups(e.kernels.silu, .{ 1, 1, 1 }, threads);
        try e.linear(e.skinny, 1, hidden, hidden, &s.time_input, e.time_second.weight, .whole(&s.time_hidden), 0, e.time_second.bias);
        ctx.setBuf(&s.state, 0, 0);
        ctx.setBuf(&s.positions, 0, 1);
        ctx.setBuf(&s.time_hidden, 0, 2);
        ctx.dispatchThreadgroups(e.kernels.condition, .{ rows, 1, 1 }, threads);

        const projected = Qkv.view(&s.projected, rows);
        const rotated = Qkv.view(&s.rotated, rows);
        for (e.layers, 0..) |layer, index| {
            e.norm(s, rows, layer.input_norm, &s.packed_input);
            try e.projectQkv(&s.packed_input, projected, layer, rows);
            e.attention(projected, rotated, &s.packed_input, self.ar_kv, layer, index, p);
            try e.linear(kernel, rows, hidden, hidden, &s.packed_input, layer.o, .whole(&s.state), gemm.residual, null);
            e.norm(s, rows, layer.mlp_norm, &s.projected);
            ctx.setBuf(&s.projected, 0, 0);
            layer.gate.setOn(ctx, 1);
            layer.up.setOn(ctx, 2);
            ctx.setBuf(&s.packed_input, 0, 3);
            ctx.setBytes(std.mem.asBytes(&rows), 4);
            if (rows < 4) {
                ctx.dispatchThreadgroups(e.swiglu_skinny, .{ ff_width / 4, 1, 1 }, threads);
            } else {
                ctx.dispatchThreadgroups(e.swiglu, .{ ff_width / 64, (rows + 63) / 64, 1 }, threads);
            }
            try e.linear(kernel, rows, hidden, ff_width, &s.packed_input, layer.down, .whole(&s.state), gemm.residual, null);
        }

        e.norm(s, rows, e.norm_weight, &s.packed_input);
        try e.linear(kernel, rows, latent, hidden, &s.packed_input, e.to_latent.weight, .whole(&s.output), 0, e.to_latent.bias);
        self.last_gpu_ms = try ctx.commitWait();
        return s.output.asSlice(f32)[latent..][0..x.len];
    }

    /// After the final step this is a no-op. An evaluation failure leaves
    /// the current state and step index available for retry.
    pub fn advance(self: *FlowSession) !void {
        if (self.done()) return;
        const count = self.frames * latent;
        const x = self.work[0..count];
        const dt = 1 / @as(f32, @floatFromInt(self.steps));
        const t = 1 - @as(f32, @floatFromInt(self.completed_steps)) * dt;
        const first = try self.velocity(x, rawTime(t));
        const last = self.completed_steps + 1 == self.steps;
        switch (self.solver) {
            .euler => for (x, first) |*value, v| {
                value.* -= dt * v;
            },
            .multistep => {
                const prev = self.work[count..][0..count];
                if (self.completed_steps == 0) {
                    for (x, first) |*value, v| value.* -= dt * v;
                    @memcpy(prev, first);
                } else {
                    for (x, first, prev) |*value, v, *old| {
                        value.* -= dt * (1.5 * v - 0.5 * old.*);
                        old.* = v;
                    }
                }
            },
            .midpoint => {
                const mid = self.work[count..][0..count];
                const half_dt = dt * 0.5;
                for (mid, x, first) |*dst, value, v| dst.* = value - half_dt * v;
                const second = try self.velocity(mid, rawTime(t - half_dt));
                for (x, second) |*value, v| value.* -= dt * v;
            },
            .heun => {
                const predicted = self.work[count..][0..count];
                if (last) {
                    for (x, first) |*value, v| value.* -= dt * v;
                } else {
                    const saved = self.work[2 * count ..];
                    @memcpy(saved, first);
                    for (predicted, x, saved) |*dst, value, v| dst.* = value - dt * v;
                    const second = try self.velocity(predicted, rawTime(t - dt));
                    for (x, saved, second) |*value, v1, v2| value.* -= 0.5 * (v1 + v2) * dt;
                }
            },
        }
        self.completed_steps += 1;
    }
};
