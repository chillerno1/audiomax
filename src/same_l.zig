//! FP32 SAME-L codec. Recording APIs borrow GPU buffers through completion.
const std = @import("std");
const abi = @import("kernel_abi");
const metal = @import("metal.zig");
const gemm = @import("gemm.zig");
const weights = @import("model_weights.zig");

pub const LATENT_DIM: comptime_int = abi.AM_SAME_L_LATENT_DIM;
pub const OUT_CHANNELS: comptime_int = abi.AM_SAME_L_OUT_CHANNELS;
pub const DIM: comptime_int = abi.AM_SAME_L_DIM;
pub const NUM_HEADS: comptime_int = abi.AM_SAME_L_NUM_HEADS;
pub const HEAD_DIM: comptime_int = abi.AM_SAME_L_HEAD_DIM;
pub const ROPE_DIMS: comptime_int = abi.AM_SAME_L_ROPE_DIMS;
pub const NUM_BLOCKS: comptime_int = abi.AM_SAME_L_NUM_BLOCKS;
pub const FF_INNER: comptime_int = abi.AM_SAME_L_FF_INNER;
pub const STRIDE: comptime_int = abi.AM_SAME_L_STRIDE;
pub const SUB_CHUNK_SIZE: comptime_int = abi.AM_SAME_L_SUB_CHUNK_SIZE;
pub const SIN_START_BLOCK: comptime_int = abi.AM_SAME_L_SIN_START_BLOCK;

pub const chunk_size = 128;
pub const overlap = 8;
pub const kernel_size = chunk_size + 2 * overlap;

const Ctx = metal.MetalCtx;
const Slice = metal.BufferSlice;
const Layout = abi.AMSameLLayout;
const Direction = enum(u32) { decode, encode };

/// Strict FP32 is the codec default. The supplied fixtures use FP32 tensors
/// and MLX's relaxed GPU matrix products. Select that arithmetic for replay.
pub const Precision = enum { fp32, mlx_gpu_fixture };

pub const Region = struct {
    offset: usize,
    len: usize,

    pub fn slice(self: Region, bundle: *weights.WeightBundle) Slice {
        return .{ .buf = &bundle.arena.buffer, .offset = self.offset, .byte_len = self.len };
    }
};

pub fn tensor(bundle: *const weights.WeightBundle, prefix: []const u8, key: []const u8, shape: []const usize) !Region {
    var name_bytes: [96]u8 = undefined;
    const name = try std.fmt.bufPrint(&name_bytes, "{s}{s}", .{ prefix, key });
    const entry = bundle.archive.getEntry(name) orelse return error.MissingWeight;
    // A singleton spatial axis can be squeezed without moving any bytes.
    var conv_shape: [3]usize = undefined;
    const expected = if (std.mem.eql(u8, key, "mapping.weight") and shape.len == 2 and entry.ndim == 3) blk: {
        conv_shape = if (entry.dimensions()[2] == 1)
            .{ shape[0], shape[1], 1 }
        else
            .{ shape[0], 1, shape[1] };
        break :blk &conv_shape;
    } else shape;
    try weights.validateTensors(bundle, &.{.{ .name = name, .shape = expected, .dtype = .f32 }});
    const view = bundle.arena.get(name) orelse return error.MissingWeight;
    return .{ .offset = view.offset, .len = view.byte_len };
}

pub const Linear = struct {
    weight: Region,
    bias: ?Region,

    pub fn load(bundle: *const weights.WeightBundle, prefix: []const u8, comptime key: []const u8, out: usize, in: usize, has_bias: bool) !Linear {
        return .{
            .weight = try tensor(bundle, prefix, key ++ ".weight", &.{ out, in }),
            .bias = if (has_bias) try tensor(bundle, prefix, key ++ ".bias", &.{out}) else null,
        };
    }
};

pub const DyT = struct {
    alpha: Region,
    gamma: Region,
    beta: Region,

    fn load(bundle: *const weights.WeightBundle, prefix: []const u8, comptime key: []const u8, width: usize) !DyT {
        return .{
            .alpha = try tensor(bundle, prefix, key ++ ".alpha", &.{1}),
            .gamma = try tensor(bundle, prefix, key ++ ".gamma", &.{width}),
            .beta = try tensor(bundle, prefix, key ++ ".beta", &.{width}),
        };
    }
};

pub const Block = struct {
    pre_norm: DyT,
    ff_norm: DyT,
    q_norm: DyT,
    k_norm: DyT,
    qkv: Linear,
    attn_out: Linear,
    glu: Linear,
    ff_out: Linear,

    pub fn load(bundle: *const weights.WeightBundle, index: usize, comptime dim: usize, comptime inner: usize) !Block {
        var name: [24]u8 = undefined;
        const prefix = try std.fmt.bufPrint(&name, "blocks.{d}.", .{index});
        return .{
            .pre_norm = try .load(bundle, prefix, "pre_norm", dim),
            .ff_norm = try .load(bundle, prefix, "ff_norm", dim),
            .q_norm = try .load(bundle, prefix, "attn.q_norm", HEAD_DIM),
            .k_norm = try .load(bundle, prefix, "attn.k_norm", HEAD_DIM),
            .qkv = try .load(bundle, prefix, "attn.to_qkv", 5 * dim, dim, false),
            .attn_out = try .load(bundle, prefix, "attn.to_out", dim, dim, false),
            .glu = try .load(bundle, prefix, "ff.glu_proj", 2 * inner, dim, true),
            .ff_out = try .load(bundle, prefix, "ff.proj_out", dim, inner, true),
        };
    }
};

const Kernels = struct {
    gemm: gemm.Kernel,
    input: metal.KernelId,
    encoder_input: metal.KernelId,
    interleave: metal.KernelId,
    select: metal.KernelId,
    output: metal.KernelId,
    encoder_output: metal.KernelId,
    dyt: metal.KernelId,
    rope_table: metal.KernelId,
    qk: metal.KernelId,
    swa: metal.KernelId,
    glu_proj: metal.KernelId,

    fn load(ctx: Ctx, precision: Precision) !Kernels {
        var kernels: Kernels = undefined;
        kernels.gemm = switch (precision) {
            .fp32 => try .load(ctx, .am_gemm_f32),
            .mlx_gpu_fixture => .{ .id = try ctx.getKernel("am_same_l_gemm_mlx"), .variant = .am_gemm_f32 },
        };
        inline for (@typeInfo(Kernels).@"struct".field_names) |name| {
            if (@TypeOf(@field(kernels, name)) == metal.KernelId) {
                const kernel_name = if (comptime std.mem.eql(u8, name, "swa"))
                    switch (precision) {
                        .fp32 => "am_same_l_swa",
                        .mlx_gpu_fixture => "am_same_l_swa_mlx",
                    }
                else if (comptime std.mem.eql(u8, name, "glu_proj"))
                    switch (precision) {
                        .fp32 => "am_same_l_glu_proj_fp32",
                        .mlx_gpu_fixture => "am_same_l_glu_proj_fast",
                    }
                else
                    "am_same_l_" ++ name;
                @field(kernels, name) = try ctx.getKernel(kernel_name);
            }
        }
        return kernels;
    }
};

pub const Scratch = struct {
    const Buffer = enum { state, work, wide, glu, io_rows, rope };

    capacity: u32,
    buffers: [@typeInfo(Buffer).@"enum".field_names.len]metal.MetalBuf,

    pub fn init(ctx: Ctx) !Scratch {
        return initSized(ctx, kernel_size);
    }

    /// Reserve a larger workspace for full-sequence encoding before recording.
    pub fn initSized(ctx: Ctx, latents: u32) !Scratch {
        if (latents == 0 or latents > std.math.maxInt(u32) / (SUB_CHUNK_SIZE * 2 * FF_INNER))
            return error.InvalidSameLLength;
        const tokens = latents * SUB_CHUNK_SIZE;
        const sizes = [_]usize{
            tokens * DIM,
            tokens * DIM,
            tokens * (5 * DIM),
            tokens * FF_INNER,
            latents * (STRIDE * OUT_CHANNELS),
            tokens * ROPE_DIMS,
        };
        var scratch: Scratch = .{ .capacity = latents, .buffers = undefined };
        var allocated: usize = 0;
        errdefer for (scratch.buffers[0..allocated]) |buf| buf.deinit();
        for (&scratch.buffers, sizes) |*buf, size| {
            buf.* = try ctx.allocShared(size * @sizeOf(f32));
            allocated += 1;
        }
        return scratch;
    }

    pub fn reserve(self: *Scratch, ctx: Ctx, latents: u32) !void {
        if (latents <= self.capacity) return;
        const larger = try initSized(ctx, latents);
        self.deinit();
        self.* = larger;
    }

    pub fn deinit(self: *Scratch) void {
        for (self.buffers) |buf| buf.deinit();
        self.* = undefined;
    }

    fn slice(self: *Scratch, buffer: Buffer) Slice {
        return .whole(&self.buffers[@backingInt(buffer)]);
    }
};

fn bind(ctx: Ctx, args: anytype) void {
    inline for (args, 0..) |arg, slot| {
        if (@TypeOf(arg) == Slice) {
            arg.setOn(ctx, slot);
        } else {
            ctx.setBytes(std.mem.asBytes(&arg), slot);
        }
    }
}

fn dispatch(ctx: Ctx, id: metal.KernelId, count: u32, args: anytype) void {
    const threads = 256;
    bind(ctx, args);
    ctx.dispatchThreadgroups(id, .{ (count - 1) / threads + 1, 1, 1 }, .{ threads, 1, 1 });
    ctx.barrier();
}

fn checkBuffer(slice: Slice, elements: usize) !void {
    if (!slice.inBounds() or slice.offset % @sizeOf(f32) != 0 or slice.byte_len < elements * @sizeOf(f32))
        return error.InvalidSameLBuffer;
}

const Model = struct {
    bundle: weights.WeightBundle,
    kernels: Kernels,
    precision: Precision,
    blocks: [NUM_BLOCKS]Block,
    in_proj: Linear,
    out_proj: Linear,
    new_token: Region,
    running_std: Region,
    softnorm: ?struct { scale: Region, bias: Region },

    fn load(allocator: std.mem.Allocator, io: std.Io, ctx: Ctx, dir: []const u8, comptime direction: Direction, precision: Precision) !Model {
        const encoding = direction == .encode;
        const filename = if (encoding) "same_l_encoder_f32.npz" else "same_l_decoder_f32.npz";
        var metrics: weights.Metrics = undefined;
        var bundle = try weights.open(allocator, io, ctx, dir, filename, &metrics);
        errdefer bundle.deinit();
        var blocks: [NUM_BLOCKS]Block = undefined;
        for (&blocks, 0..) |*block, i| block.* = try .load(&bundle, i, DIM, FF_INNER);
        return .{
            .bundle = bundle,
            .kernels = try .load(ctx, precision),
            .precision = precision,
            .blocks = blocks,
            .in_proj = if (encoding)
                try .load(&bundle, "", "mapping", DIM, OUT_CHANNELS, true)
            else
                try .load(&bundle, "", "project_in", DIM, LATENT_DIM, true),
            .out_proj = if (encoding)
                try .load(&bundle, "", "project_out", LATENT_DIM, DIM, true)
            else
                try .load(&bundle, "", "mapping", OUT_CHANNELS, DIM, true),
            .new_token = try tensor(&bundle, "", "new_tokens", &.{ 1, 1, DIM }),
            .running_std = try tensor(&bundle, "", "running_std", &.{1}),
            .softnorm = if (encoding) .{
                .scale = try tensor(&bundle, "", "scaling_factor", &.{ 1, LATENT_DIM, 1 }),
                .bias = try tensor(&bundle, "", "bias", &.{ 1, LATENT_DIM, 1 }),
            } else null,
        };
    }

    fn w(self: *Model, region: Region) Slice {
        return region.slice(&self.bundle);
    }

    fn linear(self: *Model, ctx: Ctx, projection: Linear, rows: u32, out: u32, in: u32, x: Slice, y: Slice, residual: bool) !void {
        try gemm.dispatch(ctx, self.kernels.gemm, .{
            .M = rows,
            .N = out,
            .K = in,
            .flags = if (residual) gemm.residual else 0,
        }, x, self.w(projection.weight), y, if (projection.bias) |bias| self.w(bias) else null);
        ctx.barrier();
    }

    fn dyt(self: *Model, ctx: Ctx, norm: DyT, tokens: u32, x: Slice, y: Slice) void {
        dispatch(ctx, self.kernels.dyt, tokens * DIM, .{
            x, y, self.w(norm.alpha), self.w(norm.gamma), self.w(norm.beta), tokens,
        });
    }

    fn runBlocks(self: *Model, ctx: Ctx, scratch: *Scratch, latents: u32, comptime direction: Direction) !void {
        const tokens = latents * SUB_CHUNK_SIZE;
        const state = scratch.slice(.state);
        const work = scratch.slice(.work);
        const wide = scratch.slice(.wide);
        const glu = scratch.slice(.glu);
        const rope = scratch.slice(.rope);
        const k = self.kernels;

        dispatch(ctx, k.rope_table, tokens * (ROPE_DIMS / 2), .{ rope, tokens });
        for (&self.blocks, 0..) |*block, index| {
            self.dyt(ctx, block.pre_norm, tokens, state, work);
            try self.linear(ctx, block.qkv, tokens, 5 * DIM, DIM, work, wide, false);
            const q = block.q_norm;
            const key = block.k_norm;
            dispatch(ctx, k.qk, tokens * (2 * DIM), .{
                wide,              rope,              self.w(q.alpha),  self.w(q.gamma), self.w(q.beta),
                self.w(key.alpha), self.w(key.gamma), self.w(key.beta), tokens,
            });
            bind(ctx, .{ wide, work, tokens });
            const attention_threads: u32 = if (self.precision == .fp32) SUB_CHUNK_SIZE * (HEAD_DIM / 2) else 128;
            ctx.dispatchThreadgroups(k.swa, .{ latents, NUM_HEADS, 1 }, .{ attention_threads, 1, 1 });
            ctx.barrier();
            try self.linear(ctx, block.attn_out, tokens, DIM, DIM, work, state, true);

            self.dyt(ctx, block.ff_norm, tokens, state, work);
            const sinusoidal: u32 = @intFromBool(direction == .decode and index >= SIN_START_BLOCK);
            bind(ctx, .{ work, self.w(block.glu.weight), glu, self.w(block.glu.bias.?), tokens, sinusoidal });
            ctx.dispatchThreadgroups(k.glu_proj, .{ FF_INNER / 64, (tokens + 63) / 64, 1 }, .{ 128, 1, 1 });
            ctx.barrier();
            try self.linear(ctx, block.ff_out, tokens, DIM, FF_INNER, glu, state, true);
        }
    }

    fn record(self: *Model, ctx: Ctx, scratch: *Scratch, input: Slice, output: Slice, latents: u32, window: Window, comptime direction: Direction) !void {
        if (window.len > scratch.capacity) return error.SameLWorkspaceTooSmall;
        const encoding = direction == .encode;
        const select_mode: u32 = @backingInt(direction);
        const tokens = window.len * SUB_CHUNK_SIZE;
        const patches = window.len * STRIDE;
        const rows = scratch.slice(.io_rows);
        const work = scratch.slice(.work);
        const state = scratch.slice(.state);
        const k = self.kernels;
        const in_layout: Layout = if (encoding)
            .{ .rows = patches, .channels = OUT_CHANNELS, .channel_stride = patches, .start = 0, .keep_from = 0, .keep_rows = patches }
        else
            .{ .rows = window.len, .channels = LATENT_DIM, .channel_stride = latents, .start = window.start, .keep_from = 0, .keep_rows = window.len };
        if (encoding) {
            dispatch(ctx, k.encoder_input, patches * OUT_CHANNELS, .{ input, rows, in_layout });
        } else {
            dispatch(ctx, k.input, window.len * LATENT_DIM, .{ input, rows, self.w(self.running_std), in_layout });
        }
        try self.linear(ctx, self.in_proj, in_layout.rows, DIM, in_layout.channels, rows, work, false);
        dispatch(ctx, k.interleave, tokens * DIM, .{ work, self.w(self.new_token), state, tokens, select_mode });

        try self.runBlocks(ctx, scratch, window.len, direction);

        const out_layout: Layout = if (encoding)
            .{ .rows = window.len, .channels = LATENT_DIM, .channel_stride = window.len, .start = 0, .keep_from = 0, .keep_rows = window.len }
        else
            .{ .rows = patches, .channels = OUT_CHANNELS, .channel_stride = latents * STRIDE, .start = window.dest * STRIDE, .keep_from = window.keep_from * STRIDE, .keep_rows = window.keep_len * STRIDE };
        dispatch(ctx, k.select, out_layout.rows * DIM, .{ state, work, out_layout.rows, select_mode });
        try self.linear(ctx, self.out_proj, out_layout.rows, out_layout.channels, DIM, work, rows, false);
        if (encoding) {
            const norm = self.softnorm.?;
            dispatch(ctx, k.encoder_output, window.len * LATENT_DIM, .{
                rows, output, self.w(norm.scale), self.w(norm.bias), self.w(self.running_std), out_layout,
            });
        } else {
            dispatch(ctx, k.output, out_layout.keep_rows * OUT_CHANNELS, .{ rows, output, out_layout });
        }
    }
};

fn validateIO(input: Slice, output: Slice, latents: u32, direction: Direction) !void {
    if (latents == 0 or latents > std.math.maxInt(u32) / (OUT_CHANNELS * STRIDE))
        return error.InvalidSameLLength;
    const latent_elements = latents * LATENT_DIM;
    const patch_elements = latents * (OUT_CHANNELS * STRIDE);
    try checkBuffer(input, if (direction == .encode) patch_elements else latent_elements);
    try checkBuffer(output, if (direction == .encode) latent_elements else patch_elements);
}

pub const Window = struct {
    start: u32 = 0,
    len: u32,
    dest: u32 = 0,
    keep_from: u32 = 0,
    keep_len: u32,

    pub fn full(latents: u32) Window {
        return .{ .len = latents, .keep_len = latents };
    }

    pub fn next(latents: u32, written: u32, chunk: u32, ovl: u32) Window {
        const kernel = chunk + 2 * ovl;
        const first = chunk + ovl;
        if (latents <= kernel) return full(latents);
        if (written == 0) return .{ .len = kernel, .keep_len = first };
        const remaining = latents - written;
        if (remaining >= first) return .{
            .start = written - ovl,
            .len = kernel,
            .dest = written,
            .keep_from = ovl,
            .keep_len = chunk,
        };
        return .{
            .start = latents - kernel,
            .len = kernel,
            .dest = written,
            .keep_from = kernel - remaining,
            .keep_len = remaining,
        };
    }
};

/// Decodes channels-first [1, 256, latents] into [1, 512, latents * 16].
pub const Decoder = struct {
    model: Model,

    pub fn load(allocator: std.mem.Allocator, io: std.Io, ctx: Ctx, dir: []const u8) !Decoder {
        return loadWithPrecision(allocator, io, ctx, dir, .fp32);
    }

    pub fn loadWithPrecision(allocator: std.mem.Allocator, io: std.Io, ctx: Ctx, dir: []const u8, precision: Precision) !Decoder {
        return .{ .model = try .load(allocator, io, ctx, dir, .decode, precision) };
    }

    pub fn deinit(self: *Decoder) void {
        self.model.bundle.deinit();
    }

    /// Records one unchunked window into the caller's active command buffer.
    pub fn recordWindow(self: *Decoder, ctx: Ctx, scratch: *Scratch, input: Slice, output: Slice, latents: u32) !void {
        try validateIO(input, output, latents, .decode);
        try self.model.record(ctx, scratch, input, output, latents, .full(latents), .decode);
    }

    pub fn decodeChunked(self: *Decoder, ctx: Ctx, scratch: *Scratch, input: Slice, output: Slice, latents: u32) !f64 {
        var session = try DecodeSession.init(self, scratch, input, output, latents);
        var ms: f64 = 0;
        while (try session.nextChunk(ctx)) |chunk| ms += chunk.gpu_ms;
        return ms;
    }
};

/// A resumable decode borrowing the model, workspace and GPU buffers. Each
/// successful tick writes a disjoint range of the final channels-first output.
pub const DecodeSession = struct {
    decoder: *Decoder,
    scratch: *Scratch,
    input: Slice,
    output: Slice,
    latents: u32,
    written: u32 = 0,

    pub const Progress = struct {
        latents_completed: u32,
        gpu_ms: f64,
    };

    pub fn init(decoder: *Decoder, scratch: *Scratch, input: Slice, output: Slice, latents: u32) !DecodeSession {
        try validateIO(input, output, latents, .decode);
        if (scratch.capacity < @min(latents, kernel_size)) return error.SameLWorkspaceTooSmall;
        if (latents > kernel_size and input.buf.handle == output.buf.handle and
            input.offset < output.offset + output.byte_len and output.offset < input.offset + input.byte_len)
            return error.OverlappingSameLBuffers;
        return .{ .decoder = decoder, .scratch = scratch, .input = input, .output = output, .latents = latents };
    }

    /// Commits exactly one window. Returns null once all patches are ready.
    pub fn nextChunk(self: *DecodeSession, ctx: Ctx) !?Progress {
        if (self.written == self.latents) return null;
        const window = Window.next(self.latents, self.written, chunk_size, overlap);
        try ctx.begin(false);
        errdefer ctx.discard();
        try self.decoder.model.record(ctx, self.scratch, self.input, self.output, self.latents, window, .decode);
        const ms = try ctx.commitWait();
        self.written += window.keep_len;
        return .{ .latents_completed = self.written, .gpu_ms = ms };
    }
};

/// Encodes channels-first [1, 512, latents * 16] into [1, 256, latents].
pub const Encoder = struct {
    model: Model,

    pub fn load(allocator: std.mem.Allocator, io: std.Io, ctx: Ctx, dir: []const u8) !Encoder {
        return loadWithPrecision(allocator, io, ctx, dir, .fp32);
    }

    pub fn loadWithPrecision(allocator: std.mem.Allocator, io: std.Io, ctx: Ctx, dir: []const u8, precision: Precision) !Encoder {
        return .{ .model = try .load(allocator, io, ctx, dir, .encode, precision) };
    }

    pub fn deinit(self: *Encoder) void {
        self.model.bundle.deinit();
    }

    /// Records full-sequence encoding into the caller's active command buffer.
    pub fn recordWindow(self: *Encoder, ctx: Ctx, scratch: *Scratch, input: Slice, output: Slice, latents: u32) !void {
        try validateIO(input, output, latents, .encode);
        try self.model.record(ctx, scratch, input, output, latents, .full(latents), .encode);
    }

    pub fn encode(self: *Encoder, ctx: Ctx, scratch: *Scratch, input: Slice, output: Slice, latents: u32) !f64 {
        try validateIO(input, output, latents, .encode);
        try scratch.reserve(ctx, latents);
        try ctx.begin(false);
        errdefer ctx.discard();
        try self.recordWindow(ctx, scratch, input, output, latents);
        return ctx.commitWait();
    }
};
