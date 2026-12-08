const std = @import("std");
const metal = @import("metal.zig");
const abi = @import("kernel_abi");

pub const Params = abi.AMGemmParams;
pub const bias = abi.AM_GEMM_BIAS;
pub const bias_f32 = abi.AM_GEMM_BIAS_F32;
pub const residual = abi.AM_GEMM_RESIDUAL;

pub const Variant = enum {
    am_gemm_f16_nax,
    am_gemm_f16_nax_short,
    am_gemm_f16_nax_step128,
    am_gemm_f16_nax_residual,
    am_gemm_f16_f32_nax,
    am_gemm_f32,
    am_gemm_bf16_nax,
    am_gemm_bf16_f32_nax,
    am_gemm_bf16_f32_nax_wide,
    am_gemm_bf16_decode,
    am_gemm_bf16_f32_decode,

    pub fn isBf16(self: Variant) bool {
        return switch (self) {
            .am_gemm_bf16_nax, .am_gemm_bf16_f32_nax_wide, .am_gemm_bf16_f32_nax, .am_gemm_bf16_decode, .am_gemm_bf16_f32_decode => true,
            else => false,
        };
    }

    pub fn isDecode(self: Variant) bool {
        return self == .am_gemm_bf16_decode or self == .am_gemm_bf16_f32_decode;
    }

    fn inputSize(self: Variant) usize {
        return if (self == .am_gemm_f32) @sizeOf(f32) else @sizeOf(f16);
    }

    fn outputSize(self: Variant) usize {
        return switch (self) {
            .am_gemm_f16_f32_nax, .am_gemm_bf16_f32_nax_wide, .am_gemm_bf16_f32_nax, .am_gemm_bf16_f32_decode => @sizeOf(f32),
            else => self.inputSize(),
        };
    }
};

pub const Kernel = struct {
    id: metal.KernelId,
    variant: Variant,

    pub fn load(ctx: metal.MetalCtx, variant: Variant) !Kernel {
        return .{ .id = try ctx.getKernel(@tagName(variant)), .variant = variant };
    }
};

fn span(rows: u32, cols: u32, elem_size: usize) !usize {
    const elements = try std.math.mul(usize, rows, cols);
    return std.math.mul(usize, elements, elem_size);
}

fn validate(slice: metal.BufferSlice, required: usize, alignment: usize) !void {
    if (slice.offset % alignment != 0) return error.MisalignedGemmSlice;
    if (!slice.inBounds() or required > slice.byte_len or slice.offset == slice.buf.len())
        return error.GemmSliceOutOfBounds;
}

/// Encodes a GEMM into the caller's active command buffer.
pub fn dispatch(ctx: metal.MetalCtx, kernel: Kernel, p: Params, a: metal.BufferSlice, b: metal.BufferSlice, c: metal.BufferSlice, bias_buf: ?metal.BufferSlice) !void {
    if (p.flags & ~(bias | bias_f32 | residual) != 0) return error.InvalidGemmFlags;
    if (bias_buf == null and p.flags & (bias | bias_f32) != 0) return error.MissingGemmBias;

    // The shader uses signed 32-bit tensor extents.
    const max_extent = std.math.maxInt(i32);
    if (p.M > max_extent or p.N > max_extent or p.K > max_extent) return error.InvalidGemmShape;

    const is_decode = kernel.variant.isDecode();
    if (is_decode and p.M > 4) return error.InvalidGemmShape;
    const min_alignment: usize = if (kernel.variant.isBf16()) 2 else 4;
    const input_size = kernel.variant.inputSize();
    const output_size = kernel.variant.outputSize();
    try validate(a, try span(p.M, p.K, input_size), @max(min_alignment, input_size));
    try validate(b, try span(p.N, p.K, input_size), @max(min_alignment, input_size));
    try validate(c, try span(p.M, p.N, output_size), @max(min_alignment, output_size));
    var params = p;
    if (bias_buf) |slice| {
        const bias_size = if (p.flags & bias_f32 != 0) @sizeOf(f32) else input_size;
        try validate(slice, try span(1, p.N, bias_size), @max(min_alignment, bias_size));
        params.flags |= bias;
    }
    if (p.M == 0 or p.N == 0) return;

    a.setOn(ctx, 0);
    b.setOn(ctx, 1);
    c.setOn(ctx, 2);
    // Metal requires a valid buffer here even when the shader skips bias.
    (bias_buf orelse a).setOn(ctx, 3);
    ctx.setBytes(std.mem.asBytes(&params), 4);
    if (is_decode) {
        const cols = abi.AM_GEMM_DECODE_COLS;
        ctx.dispatchThreadgroups(kernel.id, .{ std.math.divCeil(u32, p.N, cols) catch unreachable, 1, 1 }, .{ cols * 32, 1, 1 });
        return;
    }
    const tile_n: u32 = if (kernel.variant == .am_gemm_bf16_f32_nax_wide) 128 else 64;
    const tile_m: u32 = if (kernel.variant == .am_gemm_f16_nax_short) 32 else 64;
    ctx.dispatchThreadgroups(kernel.id, .{ std.math.divCeil(u32, p.N, tile_n) catch unreachable, std.math.divCeil(u32, p.M, tile_m) catch unreachable, 1 }, .{ 128, 1, 1 });
}

pub fn tflops(p: Params, gpu_ms: f64) f64 {
    return 2.0 * @as(f64, @floatFromInt(p.M)) * @as(f64, @floatFromInt(p.N)) *
        @as(f64, @floatFromInt(p.K)) / (gpu_ms * 1e9);
}

/// Round to nearest BF16, breaking ties toward an even low bit.
pub fn bf16Bits(value: f32) u16 {
    const bits: u32 = @bitCast(value);
    if (bits & 0x7fffffff > 0x7f800000) return @as(u16, @truncate(bits >> 16)) | 0x0040;
    return @truncate((bits + 0x7fff + ((bits >> 16) & 1)) >> 16);
}

pub fn bf16Float(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

pub fn benchmark(comptime variant: Variant, ctx: metal.MetalCtx, p: Params) !f64 {
    return tflops(p, try benchmarkMilliseconds(variant, ctx, p));
}

/// Mean GPU milliseconds per dispatch after a warmup.
pub fn benchmarkMilliseconds(comptime variant: Variant, ctx: metal.MetalCtx, p: Params) !f64 {
    const kernel = try Kernel.load(ctx, variant);
    const In = if (comptime variant.isBf16()) u16 else if (comptime variant.inputSize() == @sizeOf(f16)) f16 else f32;
    var a = try ctx.allocShared(@max(4, try span(p.M, p.K, @sizeOf(In))));
    defer a.deinit();
    var b = try ctx.allocShared(@max(4, try span(p.N, p.K, @sizeOf(In))));
    defer b.deinit();
    var c = try ctx.allocShared(@max(4, try span(p.M, p.N, variant.outputSize())));
    defer c.deinit();

    var prng = std.Random.DefaultPrng.init(42);
    const rng = prng.random();
    for (a.asSlice(In)) |*x| x.* = if (comptime variant.isBf16()) bf16Bits(rng.float(f32) - 0.5) else @floatCast(rng.float(f32) - 0.5);
    for (b.asSlice(In)) |*x| x.* = if (comptime variant.isBf16()) bf16Bits(rng.float(f32) - 0.5) else @floatCast(rng.float(f32) - 0.5);

    try ctx.begin(false);
    errdefer ctx.discard();
    try dispatch(ctx, kernel, p, metal.BufferSlice.whole(&a), metal.BufferSlice.whole(&b), metal.BufferSlice.whole(&c), null);
    _ = try ctx.commitWait();

    const repeats = 8;
    try ctx.begin(false);
    for (0..repeats) |_| try dispatch(ctx, kernel, p, metal.BufferSlice.whole(&a), metal.BufferSlice.whole(&b), metal.BufferSlice.whole(&c), null);
    const ms = try ctx.commitWait();
    if (ms <= 0) return error.MetalTimingUnavailable;
    return ms / repeats;
}

/// YuE2 AR projections with one contiguous int8 plane followed by FP16 block
/// scales. Large prompts reuse a single projection-sized FP16 NAX workspace.
pub const Q8Projections = struct {
    pub const direct_rows = 32;
    linear: metal.KernelId,
    prompt: metal.KernelId,
    prompt_bf16: metal.KernelId,
    prepare: metal.KernelId,
    prefill: metal.KernelId,
    prefill_bf16: metal.KernelId,
    temp: ?metal.MetalBuf = null,

    pub fn load(ctx: metal.MetalCtx) !Q8Projections {
        return .{
            .linear = try ctx.getKernel("am_yue2_ar_q8_linear"),
            .prompt = try ctx.getKernel("am_q8_prompt"),
            .prompt_bf16 = try ctx.getKernel("am_q8_prompt_bf16"),
            .prepare = try ctx.getKernel("am_q8_prepare"),
            .prefill = try ctx.getKernel("am_gemm_f16_f32_nax"),
            .prefill_bf16 = try ctx.getKernel("am_q8_prefill_bf16"),
        };
    }

    pub fn dispatch(kernels: Q8Projections, ctx: metal.MetalCtx, m: u32, n: u32, k: u32, input: *metal.MetalBuf, weight: metal.BufferSlice, out: *metal.MetalBuf, flags: u32, first: usize, bf16_out: bool) !void {
        const quants = weight.byte_len / 34 * 32;
        if (m == 0 or n == 0 or (k != 2048 and k != 6144) or
            first > quants / k or n > quants / k - first or weight.byte_len % 34 != 0 or
            (m <= 3 and bf16_out) or (m > 3 and n % 64 != 0)) return error.InvalidGemmShape;
        if (flags & ~residual != 0) return error.InvalidGemmFlags;
        try validate(.whole(input), try span(m, k, 2), 8);
        try validate(weight, weight.byte_len, 16);
        try validate(.whole(out), try span(m, n, if (bf16_out) 2 else 4), 4);
        const params: Params = .{ .M = m, .N = n, .K = k, .flags = flags };
        const offset = first * k;
        ctx.setBuf(input, 0, 0);
        ctx.setBuf(weight.buf, weight.offset + offset, 1);
        ctx.setBuf(out, 0, 2);
        ctx.setBuf(weight.buf, weight.offset + quants + offset / 16, 3);
        ctx.setBytes(std.mem.asBytes(&params), 4);
        if (m <= 3) {
            ctx.dispatchThreadgroups(kernels.linear, .{ (n + 3) / 4, 1, 1 }, .{ 128, 1, 1 });
        } else if (m <= direct_rows) {
            ctx.dispatchThreadgroups(if (bf16_out) kernels.prompt_bf16 else kernels.prompt, .{ n / 4, (m + 3) / 4, 1 }, .{ 128, 1, 1 });
        } else {
            const temp = kernels.temp orelse return error.GemmSliceOutOfBounds;
            if (temp.len() < (@as(usize, n) + m) * k * 2) return error.GemmSliceOutOfBounds;
            ctx.setBuf(&temp, 0, 2);
            ctx.dispatchThreadgroups(kernels.prepare, .{ n + m, 1, 1 }, .{ 128, 1, 1 });
            ctx.setBuf(&temp, @as(usize, n) * k * 2, 0);
            ctx.setBuf(&temp, 0, 1);
            ctx.setBuf(out, 0, 2);
            ctx.dispatchThreadgroups(if (bf16_out) kernels.prefill_bf16 else kernels.prefill, .{ n / 64, (m + 63) / 64, 1 }, .{ 128, 1, 1 });
        }
    }
};
