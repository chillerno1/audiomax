//! FP32 SAME-S decoder and resumable real-latent windowing.
const std = @import("std");
const abi = @import("kernel_abi");
const metal = @import("metal.zig");
const gemm = @import("gemm.zig");
const weights = @import("model_weights.zig");
const same_l = @import("same_l.zig");
const Ctx = metal.MetalCtx;
const Slice = metal.BufferSlice;
const Layout = abi.AMSameLLayout;
const Window = same_l.Window;
const Region = same_l.Region;
const Linear = same_l.Linear;

pub const Precision = same_l.Precision;
pub const LATENT_DIM = same_l.LATENT_DIM;
pub const OUT_CHANNELS = same_l.OUT_CHANNELS;
pub const STRIDE = same_l.STRIDE;
pub const SUB_CHUNK_SIZE = same_l.SUB_CHUNK_SIZE;
pub const ROPE_DIMS = same_l.ROPE_DIMS;
pub const DIM: comptime_int = abi.AM_SAME_S_DIM;
pub const NUM_HEADS: comptime_int = abi.AM_SAME_S_NUM_HEADS;
pub const NUM_BLOCKS: comptime_int = abi.AM_SAME_S_NUM_BLOCKS;
pub const FF_INNER: comptime_int = abi.AM_SAME_S_FF_INNER;
const effective_chunk: comptime_int = abi.AM_SAME_S_EFFECTIVE_CHUNK;
const shift: comptime_int = abi.AM_SAME_S_SHIFT;
const mapping_width: comptime_int = DIM * 3;
pub const packed_mapping_bytes = OUT_CHANNELS * mapping_width * @sizeOf(f32);

pub const filename = "same_s_decoder_f32.npz";
pub const key_count = 114;
pub const chunk_size = 8;
pub const overlap = 2;
pub const kernel_size = chunk_size + 2 * overlap;

const Plan = struct {
    chunk: u32 = chunk_size,

    fn forLength(length: u32) Plan {
        return .{ .chunk = if (length <= kernel_size and length % 2 != 0) 2 else chunk_size };
    }

    fn window(self: Plan, length: u32, written: u32) Window {
        var w = Window.next(length, written, self.chunk, overlap);
        // The MLX CLI repeats the last real latent only when no even window fits.
        w.len += w.len % 2;
        return w;
    }
};

pub fn chunkCount(length: u32) u32 {
    const plan = Plan.forLength(length);
    if (length <= plan.chunk + 2 * overlap) return 1;
    return 2 + (length - (2 * overlap + plan.chunk)) / plan.chunk;
}

pub const Scratch = struct {
    const Buffer = enum { state, work, wide, glu, io_rows, rope };
    buffers: [@typeInfo(Buffer).@"enum".field_names.len]metal.MetalBuf,

    pub fn init(ctx: Ctx) !Scratch {
        const tokens = (kernel_size + 2) * SUB_CHUNK_SIZE;
        const sizes = [_]usize{
            tokens * DIM,
            tokens * DIM,
            tokens * 5 * DIM,
            tokens * FF_INNER,
            kernel_size * STRIDE * OUT_CHANNELS,
            effective_chunk * ROPE_DIMS,
        };
        var self: Scratch = undefined;
        var allocated: usize = 0;
        errdefer for (self.buffers[0..allocated]) |buf| buf.deinit();
        for (&self.buffers, sizes) |*buf, size| {
            buf.* = try ctx.allocShared(size * @sizeOf(f32));
            allocated += 1;
        }
        return self;
    }

    pub fn deinit(self: *Scratch) void {
        for (self.buffers) |buf| buf.deinit();
        self.* = undefined;
    }

    fn get(self: *Scratch, buffer: Buffer) Slice {
        return .whole(&self.buffers[@backingInt(buffer)]);
    }
};

const Kernels = struct {
    linear: gemm.Kernel,
    input: metal.KernelId,
    output: metal.KernelId,
    interleave: metal.KernelId,
    shift: metal.KernelId,
    dyt: metal.KernelId,
    rope_table: metal.KernelId,
    qk: metal.KernelId,
    attention: metal.KernelId,
    glu: metal.KernelId,
    mapping_rows: metal.KernelId,

    fn load(ctx: Ctx, precision: Precision) !Kernels {
        return .{
            .linear = switch (precision) {
                .fp32 => try .load(ctx, .am_gemm_f32),
                .mlx_gpu_fixture => .{ .id = try ctx.getKernel("am_same_l_gemm_mlx"), .variant = .am_gemm_f32 },
            },
            .input = try ctx.getKernel("am_same_s_input"),
            .output = try ctx.getKernel("am_same_l_output"),
            .interleave = try ctx.getKernel("am_same_s_interleave"),
            .shift = try ctx.getKernel("am_same_s_shift"),
            .dyt = try ctx.getKernel("am_same_s_dyt"),
            .rope_table = try ctx.getKernel("am_same_l_rope_table"),
            .qk = try ctx.getKernel("am_same_s_qk"),
            .attention = try ctx.getKernel(if (precision == .fp32) "am_same_s_attention" else "am_same_s_attention_fast"),
            .glu = try ctx.getKernel(if (precision == .fp32) "am_same_s_glu_fp32" else "am_same_s_glu_fast"),
            .mapping_rows = try ctx.getKernel("am_same_s_mapping_rows"),
        };
    }
};

pub const Decoder = struct {
    bundle: weights.WeightBundle,
    mapping_weight: metal.MetalBuf,
    mapping_bias: Region,
    kernels: Kernels,
    precision: Precision,
    blocks: [NUM_BLOCKS]same_l.Block,
    project_in: Linear,
    new_token: Region,
    running_std: Region,

    pub fn load(allocator: std.mem.Allocator, io: std.Io, ctx: Ctx, dir: []const u8) !Decoder {
        return loadWithPrecision(allocator, io, ctx, dir, .fp32);
    }

    pub fn loadWithPrecision(allocator: std.mem.Allocator, io: std.Io, ctx: Ctx, dir: []const u8, precision: Precision) !Decoder {
        var metrics: weights.Metrics = undefined;
        var bundle = try weights.open(allocator, io, ctx, dir, filename, &metrics);
        errdefer bundle.deinit();
        if (bundle.archive.count() != key_count) return error.InvalidWeightCount;
        var blocks: [NUM_BLOCKS]same_l.Block = undefined;
        for (&blocks, 0..) |*block, i| block.* = try .load(&bundle, i, DIM, FF_INNER);

        const mapping = try same_l.tensor(&bundle, "", "mapping.weight", &.{ OUT_CHANNELS, DIM, 3 });
        const mapping_weight = try ctx.allocShared(packed_mapping_bytes);
        errdefer mapping_weight.deinit();
        const src = bundle.arena.buffer.asSlice(f32)[mapping.offset / 4 ..][0 .. mapping.len / 4];
        const dst = mapping_weight.asSlice(f32);
        for (0..OUT_CHANNELS) |out| {
            for (0..3) |tap| {
                for (0..DIM) |channel| {
                    dst[(out * 3 + tap) * DIM + channel] = src[(out * DIM + channel) * 3 + tap];
                }
            }
        }
        return .{
            .bundle = bundle,
            .mapping_weight = mapping_weight,
            .mapping_bias = try same_l.tensor(&bundle, "", "mapping.bias", &.{OUT_CHANNELS}),
            .kernels = try .load(ctx, precision),
            .precision = precision,
            .blocks = blocks,
            .project_in = try .load(&bundle, "", "project_in", DIM, LATENT_DIM, true),
            .new_token = try same_l.tensor(&bundle, "", "new_tokens", &.{ 1, 1, DIM }),
            .running_std = try same_l.tensor(&bundle, "", "running_std", &.{1}),
        };
    }

    pub fn deinit(self: *Decoder) void {
        self.mapping_weight.deinit();
        self.bundle.deinit();
        self.* = undefined;
    }

    pub fn residentBytes(self: *const Decoder) u64 {
        return self.bundle.arena.byte_len + self.mapping_weight.len();
    }

    fn w(self: *Decoder, region: Region) Slice {
        return region.slice(&self.bundle);
    }

    fn linear(self: *Decoder, ctx: Ctx, projection: Linear, rows: u32, out: u32, in: u32, x: Slice, y: Slice, residual: bool) !void {
        try gemm.dispatch(ctx, self.kernels.linear, .{
            .M = rows,
            .N = out,
            .K = in,
            .flags = if (residual) gemm.residual else 0,
        }, x, self.w(projection.weight), y, if (projection.bias) |bias| self.w(bias) else null);
        ctx.barrier();
    }

    fn dyt(self: *Decoder, ctx: Ctx, norm: same_l.DyT, tokens: u32, x: Slice, y: Slice) void {
        dispatch(ctx, self.kernels.dyt, tokens * DIM, .{
            x, y, self.w(norm.alpha), self.w(norm.gamma), self.w(norm.beta), tokens,
        });
    }

    fn runBlock(self: *Decoder, ctx: Ctx, block: same_l.Block, scratch: *Scratch, tokens: u32, state: Slice, work: Slice) !void {
        const wide = scratch.get(.wide);
        const glu = scratch.get(.glu);
        const k = self.kernels;
        self.dyt(ctx, block.pre_norm, tokens, state, work);
        try self.linear(ctx, block.qkv, tokens, 5 * DIM, DIM, work, wide, false);
        const q = block.q_norm;
        const key = block.k_norm;
        dispatch(ctx, k.qk, tokens * 2 * DIM, .{
            wide,              scratch.get(.rope), self.w(q.alpha),  self.w(q.gamma), self.w(q.beta),
            self.w(key.alpha), self.w(key.gamma),  self.w(key.beta), tokens,
        });
        bind(ctx, .{ wide, work });
        const fast = self.precision == .mlx_gpu_fixture;
        ctx.dispatchThreadgroups(k.attention, .{ tokens / effective_chunk, NUM_HEADS, if (fast) 1 else (effective_chunk + 7) / 8 }, .{ if (fast) 192 else 256, 1, 1 });
        ctx.barrier();
        try self.linear(ctx, block.attn_out, tokens, DIM, DIM, work, state, true);

        self.dyt(ctx, block.ff_norm, tokens, state, work);
        bind(ctx, .{ work, self.w(block.glu.weight), glu, self.w(block.glu.bias.?), tokens });
        ctx.dispatchThreadgroups(k.glu, .{ FF_INNER / 64, (tokens + 63) / 64, 1 }, .{ 128, 1, 1 });
        ctx.barrier();
        try self.linear(ctx, block.ff_out, tokens, DIM, FF_INNER, glu, state, true);
    }

    fn record(self: *Decoder, ctx: Ctx, scratch: *Scratch, input: Slice, output: Slice, latents: u32, window: Window) !void {
        const tokens = window.len * SUB_CHUNK_SIZE;
        const patches = window.len * STRIDE;
        var state = scratch.get(.state);
        var work = scratch.get(.work);
        const rows = scratch.get(.io_rows);
        const wide = scratch.get(.wide);
        const k = self.kernels;
        const in_layout: Layout = .{ .rows = window.len, .channels = LATENT_DIM, .channel_stride = latents, .start = window.start, .keep_from = 0, .keep_rows = window.len };
        dispatch(ctx, k.input, window.len * LATENT_DIM, .{ input, rows, self.w(self.running_std), in_layout });
        try self.linear(ctx, self.project_in, window.len, DIM, LATENT_DIM, rows, work, false);
        dispatch(ctx, k.interleave, tokens * DIM, .{ work, self.w(self.new_token), state, tokens });
        dispatch(ctx, k.rope_table, effective_chunk * (ROPE_DIMS / 2), .{ scratch.get(.rope), @as(u32, effective_chunk) });
        for (self.blocks[0 .. NUM_BLOCKS / 2]) |block| try self.runBlock(ctx, block, scratch, tokens, state, work);
        const shifted_tokens = tokens + 2 * shift;
        dispatch(ctx, k.shift, shifted_tokens * DIM, .{ state, work, tokens });
        std.mem.swap(Slice, &state, &work);
        for (self.blocks[NUM_BLOCKS / 2 ..]) |block| try self.runBlock(ctx, block, scratch, shifted_tokens, state, work);

        dispatch(ctx, k.mapping_rows, patches * mapping_width, .{ state, wide, patches });
        try gemm.dispatch(ctx, k.linear, .{ .M = patches, .N = OUT_CHANNELS, .K = mapping_width, .flags = 0 }, wide, .whole(&self.mapping_weight), rows, self.w(self.mapping_bias));
        ctx.barrier();
        const out_layout: Layout = .{ .rows = patches, .channels = OUT_CHANNELS, .channel_stride = latents * STRIDE, .start = window.dest * STRIDE, .keep_from = window.keep_from * STRIDE, .keep_rows = window.keep_len * STRIDE };
        dispatch(ctx, k.output, out_layout.keep_rows * OUT_CHANNELS, .{ rows, output, out_layout });
    }

    pub fn decodeChunked(self: *Decoder, ctx: Ctx, scratch: *Scratch, input: Slice, output: Slice, latents: u32) !f64 {
        var session = try DecodeSession.init(self, scratch, input, output, latents);
        var ms: f64 = 0;
        while (try session.nextChunk(ctx)) |chunk| ms += chunk.gpu_ms;
        return ms;
    }
};

pub const DecodeSession = struct {
    decoder: *Decoder,
    scratch: *Scratch,
    input: Slice,
    output: Slice,
    latents: u32,
    written: u32 = 0,

    pub const Progress = struct { latents_completed: u32, gpu_ms: f64 };

    pub fn init(decoder: *Decoder, scratch: *Scratch, input: Slice, output: Slice, latents: u32) !DecodeSession {
        if (latents == 0 or latents > std.math.maxInt(u32) / (OUT_CHANNELS * STRIDE)) return error.InvalidSameSLength;
        try checkBuffer(input, latents * LATENT_DIM);
        try checkBuffer(output, latents * OUT_CHANNELS * STRIDE);
        if (chunkCount(latents) > 1 and input.buf.handle == output.buf.handle and
            input.offset < output.offset + output.byte_len and output.offset < input.offset + input.byte_len)
            return error.OverlappingSameSBuffers;
        return .{ .decoder = decoder, .scratch = scratch, .input = input, .output = output, .latents = latents };
    }

    pub fn nextChunk(self: *DecodeSession, ctx: Ctx) !?Progress {
        if (self.written == self.latents) return null;
        const window = Plan.forLength(self.latents).window(self.latents, self.written);
        try ctx.begin(false);
        errdefer ctx.discard();
        try self.decoder.record(ctx, self.scratch, self.input, self.output, self.latents, window);
        const ms = try ctx.commitWait();
        self.written += window.keep_len;
        return .{ .latents_completed = self.written, .gpu_ms = ms };
    }
};

fn checkBuffer(slice: Slice, elements: usize) !void {
    if (!slice.inBounds() or slice.offset % @sizeOf(f32) != 0 or slice.byte_len < elements * @sizeOf(f32))
        return error.InvalidSameSBuffer;
}

fn bind(ctx: Ctx, args: anytype) void {
    inline for (args, 0..) |arg, slot| {
        if (@TypeOf(arg) == Slice) arg.setOn(ctx, slot) else ctx.setBytes(std.mem.asBytes(&arg), slot);
    }
}

fn dispatch(ctx: Ctx, id: metal.KernelId, count: u32, args: anytype) void {
    bind(ctx, args);
    ctx.dispatchThreadgroups(id, .{ (count + 255) / 256, 1, 1 }, .{ 256, 1, 1 });
    ctx.barrier();
}
