//! YuE2 RS x3 decoder. Latents are time-major and output PCM is planar stereo.
const std = @import("std");
const abi = @import("kernel_abi");
const common = @import("common.zig");
const gguf = @import("../gguf.zig");
const gemm = @import("../gemm.zig");
const metal = @import("../metal.zig");

pub const Precision = @import("../same_l.zig").Precision;

pub const default_core = 512;
pub const channels = 2;
pub const sample_rate = 48000;
const hop = common.vae_hop_samples;
const latent = common.latent_channels;
const stem_width = 2048;
const block_widths = [_]u32{ 1024, 512, 256, 128, 64, 64 };
const dilations = [_]u32{ 1, 3, 9 };
const max_padding_rows = 6 * std.mem.max(u32, &dilations);
const column_budget = 64 << 20;

pub fn audioFrames(frames: usize) !usize {
    if (frames == 0) return error.InvalidVaeShape;
    return try std.math.mul(usize, frames, hop) - common.vae_end_crop;
}

const Weights = struct {
    offset: usize,
    byte_len: usize,

    fn slice(self: Weights, arena: *metal.MetalBuf) metal.BufferSlice {
        return .{ .buf = arena, .offset = self.offset, .byte_len = self.byte_len };
    }
};

const Snake = struct { alpha: Weights, beta_inv: Weights };

const Conv = struct {
    weights: Weights,
    bias: ?Weights,
    input: u32,
    output: u32,
};

const Residual = struct {
    snake1: Snake,
    conv1: Conv,
    snake2: Snake,
    conv2: Conv,
    dilation: u32,
};

const Block = struct {
    snake: Snake,
    conv: Conv,
    units: [6]Residual,
    stride: u32,
};

// Residual filters have square channel dimensions and either seven taps or one.
// The stem, transpose convolutions and stereo output stay in FP32.
fn halfFilter(precision: Precision, input: usize, output: usize, kernel: usize) bool {
    return precision != .fp32 and input == output and (kernel == 1 or kernel == 7);
}

const Loader = struct {
    precision: Precision,
    file: *const gguf.GgufFile,
    arena: metal.MetalBuf,
    end: usize = 0,

    fn tensor(self: Loader, prefix: []const u8, suffix: []const u8) ![]align(1) const f32 {
        var buf: [128]u8 = undefined;
        const key = try std.fmt.bufPrint(&buf, "{s}.{s}", .{ prefix, suffix });
        return std.mem.bytesAsSlice(f32, self.file.getBytes(key) orelse return error.MissingVaeTensor);
    }

    fn reserve(self: *Loader, comptime T: type, count: usize) Weights {
        const weights: Weights = .{ .offset = self.end, .byte_len = count * @sizeOf(T) };
        self.end += std.mem.alignForward(usize, weights.byte_len, 64);
        return weights;
    }

    fn data(self: Loader, comptime T: type, weights: Weights) []T {
        return self.arena.asSlice(T)[weights.offset / @sizeOf(T) ..][0 .. weights.byte_len / @sizeOf(T)];
    }

    fn snake(self: *Loader, prefix: []const u8) !Snake {
        const alpha = try self.tensor(prefix, "alpha");
        const beta = try self.tensor(prefix, "beta");
        const a = self.reserve(f32, alpha.len);
        const b = self.reserve(f32, beta.len);
        for (self.data(f32, a), alpha) |*dst, raw| dst.* = @exp(raw);
        for (self.data(f32, b), beta) |*dst, raw| dst.* = 1.0 / @exp(raw);
        return .{ .alpha = a, .beta_inv = b };
    }

    fn conv(self: *Loader, prefix: []const u8, input: u32, output: u32, kernel: u32, transposed: bool, has_bias: bool) !Conv {
        @setFloatMode(.strict);
        const v = try self.tensor(prefix, "weight_v");
        const g = try self.tensor(prefix, "weight_g");
        const fan = v.len / g.len;
        var scales: [stem_width]f32 = undefined;
        // Independent weight rows keep the strict reduction order within each filter.
        var first_row: usize = 0;
        while (first_row + 8 <= g.len) : (first_row += 8) {
            var sums: [8]f32 = @splat(0);
            for (0..fan) |j| {
                inline for (0..8) |lane| {
                    const value = v[(first_row + lane) * fan + j];
                    sums[lane] += value * value;
                }
            }
            inline for (0..8) |lane| scales[first_row + lane] = g[first_row + lane] / (@sqrt(sums[lane]) + 1e-12);
        }
        for (first_row..g.len) |i| {
            var sum: f32 = 0;
            for (v[i * fan ..][0..fan]) |value| sum += value * value;
            scales[i] = g[i] / (@sqrt(sum) + 1e-12);
        }
        const weights = if (halfFilter(self.precision, input, output, kernel))
            self.pack(f16, v, scales[0..g.len], input, output, kernel, transposed)
        else
            self.pack(f32, v, scales[0..g.len], input, output, kernel, transposed);
        const bias = if (has_bias) bias: {
            const raw = try self.tensor(prefix, "bias");
            const weights_bias = self.reserve(f32, raw.len);
            @memcpy(self.data(f32, weights_bias), raw);
            break :bias weights_bias;
        } else null;
        return .{ .weights = weights, .bias = bias, .input = input, .output = output };
    }

    fn pack(self: *Loader, comptime T: type, v: []align(1) const f32, scales: []const f32, input: u32, output: u32, kernel: u32, transposed: bool) Weights {
        @setFloatMode(.strict);
        const weights = self.reserve(T, v.len);
        const dst = self.data(T, weights);
        const fan = v.len / scales.len;
        if (transposed) {
            // Write GEMM rows [tap, output, input]. Block the input axis
            // to keep source and destination cache lines live during packing.
            var first: usize = 0;
            while (first < input) : (first += 32) {
                for (0..kernel) |tap| {
                    for (0..output) |o| {
                        const row = dst[(tap * output + o) * input ..][0..input];
                        for (first..@min(first + 32, input)) |i|
                            row[i] = @floatCast(v[i * fan + o * kernel + tap] * scales[i]);
                    }
                }
            }
        } else {
            // Write GEMM rows [output, tap, input].
            for (scales, 0..) |scale, o| {
                const row = dst[o * fan ..][0..fan];
                const raw = v[o * fan ..][0..fan];
                if (kernel == 1) {
                    for (row, raw) |*dest, value| dest.* = @floatCast(value * scale);
                } else {
                    std.debug.assert(kernel == 7);
                    for (0..input) |i| {
                        inline for (0..7) |tap| row[tap * input + i] = @floatCast(raw[i * 7 + tap] * scale);
                    }
                }
            }
        }
        return weights;
    }

    fn unit(self: *Loader, prefix: []const u8, width: u32, dilation: u32) !Residual {
        var name: [128]u8 = undefined;
        return .{
            .snake1 = try self.snake(try std.fmt.bufPrint(&name, "{s}.snake1", .{prefix})),
            .conv1 = try self.conv(try std.fmt.bufPrint(&name, "{s}.conv1", .{prefix}), width, width, 7, false, true),
            .snake2 = try self.snake(try std.fmt.bufPrint(&name, "{s}.snake2", .{prefix})),
            .conv2 = try self.conv(try std.fmt.bufPrint(&name, "{s}.conv2", .{prefix}), width, width, 1, false, true),
            .dilation = dilation,
        };
    }
};

pub const Engine = struct {
    allocator: std.mem.Allocator,
    ctx: metal.MetalCtx,
    config: common.VaeConfig,
    arena: metal.MetalBuf,
    gemm_kernel: gemm.Kernel,
    snake_kernel: metal.KernelId,
    residual_snake: metal.KernelId,
    residual_gemm: gemm.Kernel,
    conv7_kernel: metal.KernelId,
    unfold_kernel: metal.KernelId,
    overlap_kernel: metal.KernelId,
    stereo_kernel: metal.KernelId,
    stem: Conv,
    pre: [3]Residual,
    blocks: [6]Block,
    final_snake: Snake,
    final_conv: Conv,

    pub fn init(allocator: std.mem.Allocator, ctx: metal.MetalCtx, path: []const u8, precision: Precision) !Engine {
        var file = try gguf.GgufFile.open(allocator, path);
        defer file.deinit();
        const config = try common.VaeConfig.parse(&file);
        try common.validateVae(&file, config);

        var bytes: usize = 0;
        for (file.tensors.keys(), file.tensors.values()) |name, tensor| {
            if (std.mem.endsWith(u8, name, ".weight_g")) continue;
            const half = tensor.ndim == 3 and halfFilter(precision, tensor.shape[0], tensor.shape[1], tensor.shape[2]);
            bytes += std.mem.alignForward(usize, if (half) tensor.byte_len / 2 else tensor.byte_len, 64);
        }
        const arena = try ctx.allocShared(bytes);
        errdefer arena.deinit();
        var load: Loader = .{ .precision = precision, .file = &file, .arena = arena };
        var self: Engine = .{
            .allocator = allocator,
            .ctx = ctx,
            .config = config,
            .arena = arena,
            .gemm_kernel = try .load(ctx, .am_gemm_f32),
            .snake_kernel = try ctx.getKernel("am_vae_snake"),
            .residual_snake = try ctx.getKernel(if (precision == .fp32) "am_vae_snake" else "am_vae_snake_half"),
            .residual_gemm = try .load(ctx, if (precision == .fp32) .am_gemm_f32 else .am_gemm_f16_f32_nax),
            .conv7_kernel = try ctx.getKernel(if (precision == .fp32) "am_vae_conv7" else "am_vae_conv7_half"),
            .unfold_kernel = try ctx.getKernel("am_vae_unfold"),
            .overlap_kernel = try ctx.getKernel("am_vae_overlap"),
            .stereo_kernel = try ctx.getKernel("am_vae_stereo"),
            .stem = try load.conv("decoder.conv1", latent, stem_width, 7, false, true),
            .pre = undefined,
            .blocks = undefined,
            .final_snake = undefined,
            .final_conv = undefined,
        };
        var name: [128]u8 = undefined;
        for (&self.pre, dilations, 0..) |*unit, dilation, i|
            unit.* = try load.unit(try std.fmt.bufPrint(&name, "decoder.pre.{d}", .{i}), stem_width, dilation);

        var width: u32 = stem_width;
        for (&self.blocks, config.upsampling_ratios, block_widths, 0..) |*block, stride, next, i| {
            block.* = .{
                .snake = try load.snake(try std.fmt.bufPrint(&name, "decoder.block.{d}.snake1", .{i})),
                .conv = try load.conv(try std.fmt.bufPrint(&name, "decoder.block.{d}.conv_t1", .{i}), width, next, 2 * stride, true, true),
                .units = undefined,
                .stride = stride,
            };
            for (&block.units, 0..) |*unit, j|
                unit.* = try load.unit(try std.fmt.bufPrint(&name, "decoder.block.{d}.res_unit{d}", .{ i, j + 1 }), next, dilations[j % dilations.len]);
            width = next;
        }
        self.final_snake = try load.snake("decoder.snake1");
        self.final_conv = try load.conv("decoder.conv2", width, channels, 7, false, false);
        std.debug.assert(load.end == arena.len());
        return self;
    }

    pub fn deinit(self: *const Engine) void {
        self.arena.deinit();
    }

    pub fn residentBytes(self: *const Engine) usize {
        return self.arena.len();
    }
};

const Scratch = struct {
    activation: [2]metal.MetalBuf,
    columns: metal.MetalBuf,

    fn init(engine: *const Engine, frames: usize) !Scratch {
        var rows = frames;
        var elements = try std.math.mul(usize, rows + max_padding_rows, stem_width);
        for (engine.blocks) |block| {
            rows = try std.math.mul(usize, rows, block.stride);
            rows -= block.stride % 2;
            elements = @max(elements, try std.math.mul(usize, rows + max_padding_rows, block.conv.output));
        }
        // The shaders index each activation with 32-bit element offsets.
        if (elements > std.math.maxInt(i32)) return error.InvalidVaeShape;
        const activation_bytes = elements * @sizeOf(f32);
        const columns = @min(column_budget, 7 * activation_bytes);
        const ctx = engine.ctx;
        const first = try ctx.allocShared(activation_bytes);
        errdefer first.deinit();
        const second = try ctx.allocShared(activation_bytes);
        errdefer second.deinit();
        return .{
            .activation = .{ first, second },
            .columns = try ctx.allocShared(columns),
        };
    }

    fn deinit(self: Scratch) void {
        for (self.activation) |buf| buf.deinit();
        self.columns.deinit();
    }

    fn bytes(self: Scratch) usize {
        return self.activation[0].len() + self.activation[1].len() + self.columns.len();
    }
};

// Checkpoint widths are powers of two, so X groups cover channel packs exactly.
fn dispatchGrid(ctx: metal.MetalCtx, kernel: metal.KernelId, width: u32, rows: u32, phases: u32) void {
    const packs = width / 4;
    const x: u32 = @min(32, packs);
    const y = 128 / x;
    ctx.dispatchThreadgroups(kernel, .{ packs / x, (rows + y - 1) / y, phases }, .{ x, y, 1 });
}

fn rowsSlice(buf: *metal.MetalBuf, start: u32, rows: u32, width: u32) !metal.BufferSlice {
    const row_bytes = @as(usize, width) * @sizeOf(f32);
    return metal.BufferSlice.whole(buf).subslice(start * row_bytes, rows * row_bytes);
}

const Decode = struct {
    engine: *const Engine,
    scratch: *Scratch,

    fn snake(self: Decode, kernel: metal.KernelId, weights: Snake, input: metal.BufferSlice, output: metal.BufferSlice, rows: u32, width: u32, padding: u32) void {
        const ctx = self.engine.ctx;
        const p: abi.AMVaeRows = .{ .rows = rows, .width = width, .padding = padding };
        input.setOn(ctx, 0);
        output.setOn(ctx, 1);
        weights.alpha.slice(@constCast(&self.engine.arena)).setOn(ctx, 2);
        weights.beta_inv.slice(@constCast(&self.engine.arena)).setOn(ctx, 3);
        ctx.setBytes(std.mem.asBytes(&p), 4);
        dispatchGrid(ctx, kernel, width, rows + 2 * padding, 1);
    }

    fn matrix(self: Decode, kernel: gemm.Kernel, conv: Conv, input: metal.BufferSlice, output: metal.BufferSlice, rows: u32, cols: u32, inner: u32, flags: u32) !void {
        const arena = @constCast(&self.engine.arena);
        try gemm.dispatch(self.engine.ctx, kernel, .{
            .M = rows,
            .N = cols,
            .K = inner,
            .flags = flags,
        }, input, conv.weights.slice(arena), output, if (conv.bias) |bias| bias.slice(arena) else null);
    }

    fn chunkRows(self: Decode, width: u32) u32 {
        const rows: u32 = @intCast(self.scratch.columns.len() / (@sizeOf(f32) * width));
        // Keep GEMM rows tile-aligned, even when a transpose chunk borrows
        // two input rows across its boundaries.
        return if (rows >= 64) rows / 64 * 64 else rows;
    }

    fn conv7(self: Decode, conv: Conv, input: *metal.MetalBuf, output: metal.BufferSlice, start: u32, count: u32, rows: u32, dilation: u32) !void {
        const ctx = self.engine.ctx;
        const columns = metal.BufferSlice.whole(&self.scratch.columns);
        const p: abi.AMVaeUnfold = .{ .input_rows = rows, .width = conv.input, .start = start, .rows = count, .dilation = dilation };
        ctx.setBuf(input, 0, 0);
        columns.setOn(ctx, 1);
        ctx.setBytes(std.mem.asBytes(&p), 2);
        dispatchGrid(ctx, self.engine.unfold_kernel, conv.input, count, 7);
        try self.matrix(self.engine.gemm_kernel, conv, columns, output, count, conv.output, 7 * conv.input, 0);
    }

    fn residual(self: Decode, unit: Residual, input: *metal.MetalBuf, other: *metal.MetalBuf, rows: u32) !void {
        const width = unit.conv1.input;
        // Preserve the activation of the whole window before GEMM starts
        // adding residuals into the skip buffer one chunk at a time.
        self.snake(self.engine.residual_snake, unit.snake1, .whole(input), .whole(other), rows, width, 3 * unit.dilation);
        const limit = self.chunkRows(width);
        const ctx = self.engine.ctx;
        const arena = @constCast(&self.engine.arena);
        var start: u32 = 0;
        while (start < rows) {
            const count = @min(limit, rows - start);
            const hidden = try rowsSlice(&self.scratch.columns, 0, count, width);
            const p: abi.AMVaeUnfold = .{ .input_rows = rows, .width = width, .start = start, .rows = count, .dilation = unit.dilation };
            ctx.setBuf(other, 0, 0);
            unit.conv1.weights.slice(arena).setOn(ctx, 1);
            hidden.setOn(ctx, 2);
            unit.conv1.bias.?.slice(arena).setOn(ctx, 3);
            unit.snake2.alpha.slice(arena).setOn(ctx, 4);
            unit.snake2.beta_inv.slice(arena).setOn(ctx, 5);
            ctx.setBytes(std.mem.asBytes(&p), 6);
            ctx.dispatchThreadgroups(self.engine.conv7_kernel, .{ width / 64, (count + 63) / 64, 1 }, .{ 128, 1, 1 });
            try self.matrix(self.engine.residual_gemm, unit.conv2, hidden, try rowsSlice(input, start, count, width), count, width, width, gemm.residual | gemm.bias_f32);
            start += count;
        }
    }

    fn upsample(self: Decode, block: *const Block, input: *metal.MetalBuf, output: *metal.MetalBuf, rows: u32) !u32 {
        const ctx = self.engine.ctx;
        var conv = block.conv;
        const bias = conv.bias.?;
        conv.bias = null;
        const stride = block.stride;
        const padding = (stride + 1) / 2;
        // K = 2 * stride and padding = ceil(stride/2), so the odd
        // stride removes one row. Later stages expand that into the tail crop.
        const total = rows * stride - stride % 2;
        const fan = conv.output * 2 * stride;
        const limit = self.chunkRows(fan) - 2;
        const columns = metal.BufferSlice.whole(&self.scratch.columns);
        self.snake(self.engine.snake_kernel, block.snake, .whole(input), .whole(input), rows, conv.input, 0);
        var start: u32 = 0;
        while (start < rows) {
            const end = @min(start + limit, rows);
            const first = start -| 1;
            const col_rows = @min(end + 1, rows) - first;
            try self.matrix(self.engine.gemm_kernel, conv, try rowsSlice(input, first, col_rows, conv.input), columns, col_rows, fan, conv.input, 0);
            const p: abi.AMVaeOverlap = .{
                .first_offset = start - first,
                .col_rows = col_rows,
                .output_start = start * stride,
                .output_rows = @min(end * stride, total) - start * stride,
                .width = conv.output,
                .stride = stride,
                .padding = padding,
            };
            columns.setOn(ctx, 0);
            ctx.setBuf(output, 0, 1);
            bias.slice(@constCast(&self.engine.arena)).setOn(ctx, 2);
            ctx.setBytes(std.mem.asBytes(&p), 3);
            dispatchGrid(ctx, self.engine.overlap_kernel, p.width, end - start, stride);
            start = end;
        }
        return total;
    }

    fn tile(self: Decode, source: []align(1) const f32) !struct { pcm: []const f32, gpu_ms: f64 } {
        const engine = self.engine;
        const ctx = engine.ctx;
        var rows: u32 = @intCast(source.len / latent);
        var current = &self.scratch.activation[0];
        var other = &self.scratch.activation[1];
        @memcpy(other.asSlice(f32)[0..source.len], source);

        try ctx.begin(false);
        errdefer ctx.discard();
        const limit = self.chunkRows(7 * latent);
        var start: u32 = 0;
        while (start < rows) {
            const count = @min(limit, rows - start);
            try self.conv7(engine.stem, other, try rowsSlice(current, start, count, stem_width), start, count, rows, 1);
            start += count;
        }
        for (engine.pre) |unit| try self.residual(unit, current, other, rows);
        for (&engine.blocks) |*block| {
            rows = try self.upsample(block, current, other, rows);
            std.mem.swap(*metal.MetalBuf, &current, &other);
            for (block.units) |unit| try self.residual(unit, current, other, rows);
        }
        self.snake(engine.snake_kernel, engine.final_snake, .whole(current), .whole(current), rows, engine.final_conv.input, 0);
        ctx.setBuf(current, 0, 0);
        engine.final_conv.weights.slice(@constCast(&engine.arena)).setOn(ctx, 1);
        ctx.setBuf(other, 0, 2);
        ctx.setBytes(std.mem.asBytes(&rows), 3);
        ctx.dispatchThreadgroups(engine.stereo_kernel, .{ (rows + 3) / 4, 1, 1 }, .{ 128, 1, 1 });
        return .{ .gpu_ms = try ctx.commitWait(), .pcm = other.asSlice(f32)[0 .. channels * rows] };
    }
};

pub const Options = struct {
    core: usize = default_core,
};

/// Borrows the engine and immutable Flow latents until deinit. Each successful
/// advance decodes one tile, crops its halo, and returns with Metal idle.
pub const VaeSession = struct {
    engine: *const Engine,
    latents: []align(1) const f32,
    output: []f32,
    scratch: Scratch,
    core: usize,
    completed_frames: usize = 0,
    last_gpu_ms: f64 = 0,

    pub fn init(engine: *const Engine, latents: []align(1) const f32, options: Options) !VaeSession {
        if (latents.len % latent != 0 or options.core == 0) return error.InvalidVaeShape;
        const frames = latents.len / latent;
        const samples = try std.math.mul(usize, channels, try audioFrames(frames));
        const core = @min(frames, options.core);
        const halo = engine.config.halo_frames;
        const output = try engine.allocator.alloc(f32, samples);
        errdefer engine.allocator.free(output);
        return .{
            .engine = engine,
            .latents = latents,
            .output = output,
            .scratch = try .init(engine, @min(frames, core + 2 * @as(usize, halo))),
            .core = core,
        };
    }

    pub fn deinit(self: *VaeSession) void {
        self.scratch.deinit();
        self.engine.allocator.free(self.output);
        self.* = undefined;
    }

    /// Peak Metal working buffers for a single tile.
    pub fn scratchBytes(self: *const VaeSession) usize {
        return self.scratch.bytes();
    }

    /// Includes the shared model arena and planar clip. The caller owns the latents.
    pub fn residentBytes(self: *const VaeSession) usize {
        return self.engine.residentBytes() + self.scratchBytes() + self.output.len * @sizeOf(f32);
    }

    pub fn done(self: *const VaeSession) bool {
        return self.completed_frames == self.latents.len / latent;
    }

    pub fn pcm(self: *const VaeSession) ?[]const f32 {
        return if (self.done()) self.output else null;
    }

    pub fn advance(self: *VaeSession) !void {
        if (self.done()) return;
        const frames = self.latents.len / latent;
        const halo = self.engine.config.halo_frames;
        const a = self.completed_frames;
        const b = @min(a + self.core, frames);
        const l = a -| halo;
        const r = @min(b + halo, frames);
        const decoder: Decode = .{ .engine = self.engine, .scratch = &self.scratch };
        const tile = try decoder.tile(self.latents[l * latent .. r * latent]);
        const tile_frames = tile.pcm.len / channels;
        const total = self.output.len / channels;
        const dest = hop * a;
        const crop = hop * (a - l);
        const count = @min(hop * b, total) - dest;
        for (0..channels) |channel| {
            @memcpy(self.output[channel * total + dest ..][0..count], tile.pcm[channel * tile_frames + crop ..][0..count]);
        }
        self.completed_frames = b;
        self.last_gpu_ms = tile.gpu_ms;
    }
};
